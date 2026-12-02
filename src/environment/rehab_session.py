"""
Rehab session: the three roles of Push-and-Balance on the W6 virtual patients (medical application).

Machine Learning - Final Project (Team 5: Multi-Agent Game Playing)

The brief's medical application for Team 5 is "medical team coordination ... or treatment
decision-making under uncertainty". Our domain since W6 is perturbation-based balance training
(PBT) with an ankle exoskeleton. A PBT session *is* a small care team:

| Game role | Rehab-session agent | Acts on | Learns |
|-----------|---------------------|---------|--------|
| Balancer  | **Exoskeleton controller** (5 torque levels, W6 DQN-5 head) | ankle torque | keep the patient up with little torque |
| Guardian  | **Safety monitor** (W6 fine-tuned LSTM risk + W4 latent) | switches the W6 damping assist on (the tuned PD, k = 0, d = 0.3 mgh s) | warn and help only when needed |
| Pusher    | **Therapist** (perturbation dosing) | platform translations from the GAN vocabulary (zero net velocity): shape x direction x intensity, at least 2.5 s apart | challenge the patient without making them fall |

The patient's own neural controller is part of the environment (the W6 delayed-PD human model),
so every patient of the cohort is a different "opponent" for the care team.

Two payoff structures share the same dynamics:

* ``clinical`` (mixed motive): the therapist is rewarded for **near-falls** (margin of
  stability below ``mos_challenge`` while still standing: the "challenge point" of motor
  learning, Guadagnoli and Lee, 2004) and strongly penalised for falls. Team and therapist both
  want no falls, but disagree on how close to the limit the patient should be taken.
* ``stress`` (zero-sum): the therapist is an adversary (worst-case testing, as in W6).

Episodes are synchronous: N patients start a trial together (W6 ``VecBalanceSim``) and a patient
who falls is frozen (caught by the harness) until the trial ends.
"""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from environment.perception import WINDOW, W4Encoder, w1_features  # noqa: E402
from environment.physics import OBS_SCALE  # noqa: E402
from w1.dataset import ROOT_DIR  # noqa: E402
from w6.balance_env import CTRL_DT, DT, EXO_MAX, VecBalanceSim  # noqa: E402
from w6.medical_preprocessing import CALIB_STEPS, OnlinePreprocessor, exo_to_action  # noqa: E402

W6_PRED = ROOT_DIR / "checkpoints" / "workshop6" / "pred_lstm_finetune_s42.pt"
EXO_LEVELS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])          # x EXO_MAX (W6 DQN-5 action set)
OBS_CLIP = np.array([4.0, 10.0, 0.4, 3.0], dtype=np.float32)  # W6 observation clipping
PD_D = 0.3                                                    # W6 tuned damping gain (x mgh s)


@dataclass
class RehabConfig:
    """Parameters of a balance-training session (documented in the report).

    Attributes:
        trial_s (float): Trial length (s).
        first_pert_s (float): No perturbation before this time (calibration + settling).
        budget (int): Perturbations per trial.
        wait_s (float): Length of the therapist's "wait" option (s).
        recovery_s (float): Minimum time between perturbation onsets (W6 protocol: 2.5-4 s).
        intensities (tuple): Peak platform accelerations the therapist can choose (m/s^2).
        mode (str): ``clinical`` or ``stress``.
        mos_challenge (float): Margin of stability below which a standing patient is "challenged".
        challenge_reward (float): Therapist reward per challenged step (clinical mode).
        fall_penalty (float): Therapist penalty per fall (clinical mode).
        c_tau (float): Team cost of exoskeleton torque, (tau / EXO_MAX)^2 per step (W6 value).
        assist_cost (float): Team cost per step of monitor-triggered assist.
    """
    trial_s: float = 15.0
    first_pert_s: float = 2.0
    budget: int = 5
    wait_s: float = 0.1
    recovery_s: float = 2.5
    intensities: tuple = (1.0, 2.0)
    mode: str = "clinical"
    mos_challenge: float = 0.3
    challenge_reward: float = 0.1
    fall_penalty: float = 20.0
    c_tau: float = 0.1
    assist_cost: float = 0.3

    def to_dict(self) -> dict:
        """Plain dictionary (JSON logs)."""
        return asdict(self)


class W6Encoder:
    """Frozen W6 fine-tuned LSTM (the W2 architecture adapted to patients): hidden state + risk."""

    def __init__(self, path: Path = W6_PRED) -> None:
        from w2.model import build_model
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.model = build_model(ck["model_cfg"])
        self.model.load_state_dict(ck["model_state"])
        self.model.eval()
        self.mean = np.asarray(ck["scaler_mean"], dtype=np.float32)
        self.scale = np.asarray(ck["scaler_scale"], dtype=np.float32)

    @torch.no_grad()
    def __call__(self, W: np.ndarray):
        """Encode ``(n, 16, 5)`` windows (CartPole units + exoskeleton action channel).

        Returns:
            tuple: hidden ``(n, 64)``, risk ``(n,)``.
        """
        Z = torch.as_tensor(np.clip((W - self.mean) / self.scale, -8, 8).astype(np.float32))
        _, (h_n, _) = self.model.rnn(Z)
        h = h_n[-1]
        return h.numpy(), torch.sigmoid(self.model.head(h).squeeze(-1)).numpy()


class RehabSession:
    """N patients in one synchronous balance-training trial with three roles.

    Args:
        cohort (pd.DataFrame): Patient pool (one split).
        n (int): Patients per trial.
        cfg (RehabConfig): Session parameters.
        waves (np.ndarray): Perturbation shapes ``(K, 16)`` at 25 Hz, peak 1 (GAN vocabulary).
        seed (int): Seed.
        fixed_patients (bool): Use the first ``n`` patients of the pool in order (evaluation)
            instead of drawing them at random (training).
    """

    def __init__(self, cohort: pd.DataFrame, n: int, cfg: RehabConfig, waves: np.ndarray, seed: int = 0,
                 fixed_patients: bool = False) -> None:
        self.pool, self.n, self.cfg = cohort.reset_index(drop=True), n, cfg
        # platform translations must end at rest (zero net velocity change, as in W6): zero-mean
        # shapes re-normalised to a peak of 1
        w = np.asarray(waves, dtype=np.float32)
        w = w - w.mean(axis=1, keepdims=True)
        self.waves = w / np.abs(w).max(axis=1, keepdims=True)
        self.K = len(self.waves)
        self.n_int = len(cfg.intensities)
        self.n_actions_pusher = 1 + 2 * self.K * self.n_int
        self.rng = np.random.RandomState(seed)
        self.fixed = fixed_patients
        self.offset = 0
        self.T = int(round(cfg.trial_s / CTRL_DT))
        self.n_raw = int(round(cfg.trial_s / DT))
        self.lstm = W6Encoder()
        self.vae = W4Encoder()
        self.budget0 = cfg.budget

    # ------------------------------------------------------------------ #
    def reset(self) -> Dict[str, np.ndarray]:
        """Start a new trial (new patients unless fixed) and run the 1.5 s calibration.

        Returns:
            Dict[str, np.ndarray]: Perception of the first decision step.
        """
        if self.fixed:
            idx = (self.offset + np.arange(self.n)) % len(self.pool)
            self.offset += self.n
        else:
            idx = self.rng.choice(len(self.pool), self.n, replace=False)
        self.patients = self.pool.iloc[idx].reset_index(drop=True)
        self.accel = np.zeros((self.n, self.n_raw))
        self.sim = VecBalanceSim(self.patients, seed=int(self.rng.randint(1 << 30)), pert_accel=self.accel,
                                 trial_s=self.cfg.trial_s)
        self.sim.accel = self.accel                    # the therapist writes into this array
        self.prep = OnlinePreprocessor(self.patients)
        self.mgh, self.h = self.patients["mgh"].to_numpy(), self.patients["h"].to_numpy()
        self.W = np.zeros((self.n, WINDOW, 5), dtype=np.float32)
        self.cmd_prev = np.zeros(self.n)
        for _ in range(CALIB_STEPS):
            self.obs = self.prep.update(self.sim.step(np.zeros(self.n)))
            self._push_window()
        self.t = CALIB_STEPS
        self.budget = np.full(self.n, self.budget0)
        self.busy = np.zeros(self.n, dtype=int)
        self.assist_prev = np.zeros(self.n, dtype=int)
        self.launch_log = []
        return self.perceive()

    def _push_window(self) -> None:
        row = np.concatenate([np.clip(self.obs["cp_full"], -OBS_CLIP, OBS_CLIP),
                              exo_to_action(self.cmd_prev)[:, None]], axis=1).astype(np.float32)
        self.W[:, :-1] = self.W[:, 1:]
        self.W[:, -1] = row

    def perceive(self) -> Dict[str, np.ndarray]:
        """Perception of all patients (same keys as the CartPole game).

        Returns:
            Dict[str, np.ndarray]: ``obs`` (CartPole units), ``w1``, ``w2_h``, ``risk``, ``z``, ``mos``.
        """
        P = {"obs": self.W[:, -1, :4].copy(), "w1": w1_features(self.W)}
        P["w2_h"], P["risk"] = self.lstm(self.W)
        P["z"] = self.vae(P["w1"])
        P["mos"] = np.asarray(self.obs["mos"], dtype=float)
        return P

    def pusher_decides(self) -> np.ndarray:
        """Therapist decision mask ``(n, 1)``: idle, budget left, after the settling time, standing."""
        ok = (self.busy == 0) & (self.budget > 0) & (self.t * CTRL_DT >= self.cfg.first_pert_s) & self.sim.alive
        return ok[:, None]

    def pusher_features(self, j: int = 0) -> np.ndarray:
        """Budget fraction, time fraction and assist flag (same layout as the CartPole pusher)."""
        return np.stack([self.budget / self.budget0, np.full(self.n, self.t / self.T), self.assist_prev.astype(float)],
                        axis=1).astype(np.float32)

    def decode(self, a: np.ndarray):
        """Therapist action -> (shape, direction, intensity index); action 0 = wait.

        Args:
            a (np.ndarray): Actions ``(b,)`` (> 0).

        Returns:
            tuple: shape, direction (+1 forward platform acceleration, -1 backward), intensity index.
        """
        b = a - 1
        k = b // (2 * self.n_int)
        rest = b % (2 * self.n_int)
        return k, np.where(rest % 2 == 0, 1.0, -1.0), rest // 2

    def step(self, a_exo: np.ndarray, a_mon: np.ndarray, a_ther: np.ndarray) -> Dict[str, np.ndarray]:
        """One 20 ms control period.

        Args:
            a_exo (np.ndarray): Exoskeleton level indices (0..4).
            a_mon (np.ndarray): Monitor actions (1 = assist on).
            a_ther (np.ndarray): Therapist actions ``(n, 1)`` (read where it decides).

        Returns:
            Dict[str, np.ndarray]: rewards (``r_team``, ``r_push`` (n, 1)), ``fell`` (new falls),
            ``alive``, ``tau`` (total torque), ``challenge`` (near-fall step), ``launched``.
        """
        cfg = self.cfg
        decide = self.pusher_decides()[:, 0]
        a_ther = np.asarray(a_ther).reshape(-1)
        launch = decide & (a_ther > 0)
        wait = decide & (a_ther == 0)
        if launch.any():
            idx = np.nonzero(launch)[0]
            k, sgn, ii = self.decode(a_ther[idx])
            peak = np.asarray(cfg.intensities)[ii]
            start = self.sim.k
            t_w = np.arange(17) / 25.0
            t_raw = np.arange(int(round(0.64 / DT)) + 1) * DT
            for r, i in enumerate(idx):
                w = np.interp(t_raw, t_w, np.r_[self.waves[k[r]], 0.0]) * sgn[r] * peak[r]
                end = min(self.n_raw, start + len(w))
                self.accel[i, start:end] += w[: end - start]
                self.launch_log.append(dict(patient=int(self.patients.patient_id.iloc[i]) if "patient_id" in self.patients
                                            else int(i), slot=int(i), t=self.t * CTRL_DT, shape=int(k[r]),
                                            direction=int(sgn[r]), intensity=float(peak[r]),
                                            risk=np.nan, mos=float(self.obs["mos"][i])))
            self.busy[idx] = int(round(cfg.recovery_s / CTRL_DT))
            self.budget[idx] -= 1
        self.busy = np.where(wait, int(round(cfg.wait_s / CTRL_DT)), self.busy)
        # ---- torques: exoskeleton level + monitor-triggered damping assist (W6 tuned PD) -----------
        u = EXO_LEVELS[np.asarray(a_exo)]
        assist = np.asarray(a_mon).astype(int)
        v_com = np.asarray(self.obs["v_com"]) if "v_com" in self.obs else np.zeros(self.n)
        tau_assist = PD_D * self.mgh * v_com / self.h * assist
        tau = np.clip(u * EXO_MAX + tau_assist, -EXO_MAX, EXO_MAX)
        alive_before = self.sim.alive.copy()
        out = self.sim.step(tau)
        self.obs = self.prep.update(out)
        self.cmd_prev = tau
        self._push_window()
        self.t += 1
        self.busy = np.maximum(self.busy - 1, 0)
        alive = out["alive"]
        fell = out["new_fall"]
        mos = np.asarray(self.obs["mos"], dtype=float)
        challenge = alive & (mos < cfg.mos_challenge)
        r_team = (alive.astype(float) - cfg.c_tau * (tau / EXO_MAX) ** 2 - cfg.assist_cost * assist) * alive_before
        if cfg.mode == "stress":
            r_push = -alive.astype(float) * alive_before
        else:
            r_push = cfg.challenge_reward * challenge - cfg.fall_penalty * fell
        self.assist_prev = assist
        return {"r_team": r_team.astype(np.float32), "r_push": r_push[:, None].astype(np.float32), "fell": fell,
                "alive": alive, "alive_before": alive_before, "tau": tau, "challenge": challenge,
                "launched": launch[:, None], "assist": assist}

    @property
    def done(self) -> bool:
        """Trial over (time limit or every patient fell)."""
        return self.t >= self.T or not self.sim.alive.any()


def exo_obs(P: Dict[str, np.ndarray], env, idx: np.ndarray, perception: bool = True) -> np.ndarray:
    """Exoskeleton observation: the W6 4-D CartPole-unit observation (input of the W6 DQN-5)."""
    return P["obs"][idx]
