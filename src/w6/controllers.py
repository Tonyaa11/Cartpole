"""
controllers.py - Balance-assist controllers for the ankle exoskeleton (W3 transfer + baselines).

Machine Learning - Workshop 6 (Medical Robotics Control Adaptation, Team 5)

Controllers compared
--------------------
Published / clinical baselines
    * ``NoAssist``: transparent exoskeleton (the patient balances alone).
    * Gravity compensation (Raz et al., 2024): ``tau = m g (x_com - x_ref)``
      cancels the toppling torque of a lean.
    * PD "virtual stiffness" assist (Emmens et al., 2018), gains tuned on the
      TRAINING cohort by grid search (``tune_pd``).

Transferred reinforcement learning (W3 -> W6)
    * DQN zero-shot: the W3 CartPole agent used unchanged; push left / right
      becomes -50 / +50 N m (bang-bang assistance).
    * DQN fine-tuned, 2 actions: W3 weights, trained in the patient simulator.
    * DQN fine-tuned, 5 actions (architecture modification): W3 hidden layers,
      new output head for {-50, -25, 0, +25, +50} N m. The "0" action makes
      assist-as-needed possible.
    * DQN from scratch (2 and 5 actions): same networks, random initialisation.

Policy gradient / actor-critic (Team 5 angle for W3)
    * PPO (Schulman et al., 2017) with a Gaussian policy on a continuous torque
      and a separate value network, trained from scratch.

Hybrid (W2 + PD)
    * Risk-gated PD: the PD assist switches on only while the fine-tuned W2
      fall predictor reports a risk above its validation threshold.

Reward (clinically shaped, per 20 ms step while the patient is standing)
    r = 1 - 0.1 * (tau / 50)^2 - 0.1 * ((tau - tau_prev) / 50)^2
The +1 "still standing" term is the CartPole reward. The two penalties express
assist-as-needed (keep the patient active, which is the aim of balance
training) and comfort (no torque chattering). A fall ends the episode.

Usage
-----
    python src/w6/controllers.py --tune-pd          # PD gains (train) + gating threshold (val)
    python src/w6/controllers.py --train dqn5_finetune_s42
    python src/w6/controllers.py --train-all        # every RL run (~40 min CPU)
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from w1.dataset import ROOT_DIR  # noqa: E402
from w3.agent import QNetwork  # noqa: E402
from w6.balance_env import CTRL_DT, DIFFICULTY, EXO_MAX, VecBalanceSim, sample_cohort  # noqa: E402
from w6.medical_preprocessing import (CALIB_STEPS, NoAssist, OnlinePreprocessor, PDAssist,  # noqa: E402
                                      exo_to_action, load_cohort, run_trials)

CKPT_DIR = ROOT_DIR / "checkpoints" / "workshop6"
LOG_DIR = ROOT_DIR / "runs" / "workshop6" / "logs"
W3_CKPT = ROOT_DIR / "checkpoints" / "workshop3" / "agent_best.pt"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)

TRAIN_TRIAL_S = 8.0            # shorter trials for RL training (2 perturbations)
N_ENVS = 16                    # patients simulated in parallel
C_TAU, C_RATE = 0.1, 0.1       # reward penalties
ACTIONS = {2: np.array([-1.0, 1.0]), 5: np.array([-1.0, -0.5, 0.0, 0.5, 1.0])}
OBS_CLIP = np.array([4.0, 10.0, 0.4, 3.0])   # observation clipping (CartPole units)


def gravity_comp(cohort: pd.DataFrame) -> PDAssist:
    """Gravity compensation of the lean: tau = m g (x_com - x_ref).

    Args:
        cohort (pd.DataFrame): Patients.

    Returns:
        PDAssist: PD with stiffness = mgh (K = 1) and no damping.
    """
    return PDAssist(cohort, k=1.0, d=0.0)


def obs_vector(obs: Dict[str, np.ndarray]) -> np.ndarray:
    """4-D CartPole-coordinate observation given to the RL agents.

    Args:
        obs (Dict[str, np.ndarray]): Output of ``OnlinePreprocessor.update``.

    Returns:
        np.ndarray: ``(N, 4)`` float32, clipped.
    """
    return np.clip(obs["cp_full"], -OBS_CLIP, OBS_CLIP).astype(np.float32)


# --------------------------------------------------------------------------- #
# Vectorised training environment
# --------------------------------------------------------------------------- #
class VecControlEnv:
    """N patients of the training cohort per episode (domain randomisation).

    Args:
        cohort (pd.DataFrame): Pool of patients (training split only).
        seed (int): Seed for patient sampling and simulator noise.
        n_envs (int): Patients per episode.
        trial_s (float): Episode duration (s).
    """

    def __init__(self, cohort: pd.DataFrame, seed: int, n_envs: int = N_ENVS,
                 trial_s: float = TRAIN_TRIAL_S) -> None:
        self.pool, self.rng, self.n, self.trial_s = cohort.reset_index(drop=True), np.random.RandomState(seed), n_envs, trial_s
        self.episode = 0

    def reset(self) -> np.ndarray:
        """Draw new patients and difficulties and run the calibration second.

        Returns:
            np.ndarray: First observation ``(N, 4)``.
        """
        idx = self.rng.choice(len(self.pool), self.n, replace=False)
        self.cohort = self.pool.iloc[idx].reset_index(drop=True)
        diff = self.rng.choice(list(DIFFICULTY), size=self.n)
        self.sim = VecBalanceSim(self.cohort, seed=int(self.rng.randint(1 << 30)), difficulty=diff,
                                 trial_s=self.trial_s)
        self.prep = OnlinePreprocessor(self.cohort)
        self.prev = np.zeros(self.n)
        for _ in range(CALIB_STEPS):                  # quiet-standing calibration (no assist)
            self.obs = self.prep.update(self.sim.step(np.zeros(self.n)))
        self.t = CALIB_STEPS
        self.T = int(round(self.trial_s / CTRL_DT))
        self.episode += 1
        return obs_vector(self.obs)

    def step(self, tau: np.ndarray):
        """Apply a torque command to every patient.

        Args:
            tau (np.ndarray): Torque (N m) per patient.

        Returns:
            tuple: (next_obs, reward, terminated, truncated, alive_before).
        """
        alive = self.sim.alive.copy()
        out = self.sim.step(tau)
        self.obs = self.prep.update(out)
        self.t += 1
        u, du = tau / EXO_MAX, (tau - self.prev) / EXO_MAX
        reward = (1.0 - C_TAU * u ** 2 - C_RATE * du ** 2) * out["alive"]
        self.prev = tau
        terminated = out["new_fall"]
        truncated = np.full(self.n, self.t >= self.T) & ~terminated
        return obs_vector(self.obs), reward.astype(np.float32), terminated, truncated, alive


# --------------------------------------------------------------------------- #
# DQN (W3 Q-network)
# --------------------------------------------------------------------------- #
def make_qnet(n_actions: int, init: str, freeze_first: bool = False) -> QNetwork:
    """Q-network of W3 with optional weight transfer.

    Args:
        n_actions (int): 2 (CartPole layout) or 5 (new output head).
        init (str): ``"w3"`` or ``"scratch"``.
        freeze_first (bool): Freeze the first hidden layer (feature reuse).

    Returns:
        QNetwork: The network.
    """
    q = QNetwork(obs_dim=4, n_actions=n_actions, hidden_sizes=[128, 128])
    if init == "w3":
        sd = torch.load(W3_CKPT, map_location="cpu", weights_only=False)["state_dict"]
        own = q.state_dict()
        for k, v in sd.items():
            if k in own and own[k].shape == v.shape:     # the 5-action head is re-initialised
                own[k] = v
        q.load_state_dict(own)
    if freeze_first:
        for p in q.net[0].parameters():
            p.requires_grad = False
    return q


class DQNController:
    """Greedy controller from a Q-network (evaluation).

    Args:
        q (QNetwork): Trained Q-network.
        n_actions (int): Size of the action set.
    """

    def __init__(self, q: QNetwork, n_actions: int) -> None:
        self.q, self.levels = q.eval(), ACTIONS[n_actions] * EXO_MAX

    def reset(self, n: int) -> None:
        """No internal state."""

    @torch.no_grad()
    def act(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        """Greedy torque."""
        a = self.q(torch.as_tensor(obs_vector(obs))).argmax(1).numpy()
        return self.levels[a]


def train_dqn(name: str, n_actions: int, init: str, seed: int, episodes: int = 50,
              freeze_first: bool = False, updates_per_step: int = 2) -> dict:
    """Train a DQN assist controller in the patient simulator.

    Hyperparameters follow the selected W3 configuration (Adam 1e-3,
    gamma 0.99, Huber loss, target update every 500 gradient steps, batch 64,
    gradient clip 10). Exploration decays from 0.3 for transfer and 1.0 for
    scratch, so the transferred agent starts from its CartPole behaviour.

    Args:
        name (str): Run name.
        n_actions (int): 2 or 5.
        init (str): ``"w3"`` or ``"scratch"``.
        seed (int): Seed.
        episodes (int): Training episodes (each with N_ENVS patients).
        freeze_first (bool): Freeze the first layer.
        updates_per_step (int): Gradient steps per vector step.

    Returns:
        dict: Training summary.
    """
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    cohort = load_cohort()
    train, val = cohort[cohort.split == "train"], cohort[cohort.split == "val"]
    env = VecControlEnv(train, seed)
    q = make_qnet(n_actions, init, freeze_first)
    q_t = copy.deepcopy(q).eval()
    opt = torch.optim.Adam([p for p in q.parameters() if p.requires_grad], lr=1e-3)
    levels = ACTIONS[n_actions] * EXO_MAX
    cap = 200_000
    B = dict(o=np.zeros((cap, 4), np.float32), a=np.zeros(cap, np.int64), r=np.zeros(cap, np.float32),
             o2=np.zeros((cap, 4), np.float32), d=np.zeros(cap, np.float32))
    size, ptr, grad_steps = 0, 0, 0
    eps0 = 0.3 if init == "w3" else 1.0
    best, best_state, log = -1e9, None, []
    t0 = time.time()
    for ep in range(episodes):
        eps = max(0.02, eps0 * (1 - ep / (0.6 * episodes)))
        o = env.reset()
        done = np.zeros(env.n, bool)
        ret = np.zeros(env.n)
        while not done.all():
            with torch.no_grad():
                greedy = q(torch.as_tensor(o)).argmax(1).numpy()
            a = np.where(rng.rand(env.n) < eps, rng.randint(n_actions, size=env.n), greedy)
            o2, r, term, trunc, alive = env.step(levels[a])
            m = alive & ~done
            k = int(m.sum())
            if k:
                ids = (ptr + np.arange(k)) % cap
                B["o"][ids], B["a"][ids], B["r"][ids] = o[m], a[m], r[m]
                B["o2"][ids], B["d"][ids] = o2[m], term[m].astype(np.float32)
                ptr, size = (ptr + k) % cap, min(size + k, cap)
            ret += r * m
            done |= term | trunc | ~env.sim.alive
            o = o2
            if size >= 2000:
                for _ in range(updates_per_step):
                    b = rng.randint(0, size, 64)
                    ob, ab, rb = (torch.as_tensor(B["o"][b]), torch.as_tensor(B["a"][b]),
                                  torch.as_tensor(B["r"][b]))
                    o2b, db = torch.as_tensor(B["o2"][b]), torch.as_tensor(B["d"][b])
                    qsa = q(ob).gather(1, ab[:, None]).squeeze(1)
                    with torch.no_grad():
                        target = rb + 0.99 * (1 - db) * q_t(o2b).max(1).values
                    loss = F.smooth_l1_loss(qsa, target)
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(q.parameters(), 10.0)
                    opt.step()
                    grad_steps += 1
                    if grad_steps % 500 == 0:
                        q_t.load_state_dict(q.state_dict())
        row = dict(episode=ep + 1, eps=eps, train_return=float(ret.mean()),
                   train_falls=float(env.sim.fell.mean()), time_s=time.time() - t0)
        if (ep + 1) % 5 == 0 or ep == episodes - 1:
            v = validate(DQNController(copy.deepcopy(q), n_actions), val)
            row.update(v)
            if v["val_score"] > best:
                best, best_state = v["val_score"], copy.deepcopy(q.state_dict())
            print(f"  [{name}] ep {ep + 1:3d} eps {eps:.2f} train_ret {ret.mean():6.1f} "
                  f"val falls {v['val_fall_rate']:.3f} |tau| {v['val_abs_tau']:.1f} "
                  f"score {v['val_score']:.2f} ({time.time() - t0:.0f}s)", flush=True)
        log.append(row)
    q.load_state_dict(best_state)
    pd.DataFrame(log).to_csv(LOG_DIR / f"{name}.csv", index=False)
    meta = dict(name=name, kind="dqn", n_actions=n_actions, init=init, seed=seed,
                freeze_first=freeze_first, best_val_score=best, train_time_s=time.time() - t0,
                grad_steps=grad_steps, transitions=int(size if size < cap else cap))
    torch.save({"state_dict": q.state_dict(), "meta": meta}, CKPT_DIR / f"ctrl_{name}.pt")
    return meta


# --------------------------------------------------------------------------- #
# PPO actor-critic (continuous torque)
# --------------------------------------------------------------------------- #
class ActorCritic(nn.Module):
    """Gaussian policy and value function (separate 64-64 tanh networks).

    The observation is divided by the same fixed physical scales as the W3
    Q-network, so both agents see identical inputs.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("obs_scale", torch.tensor([2.4, 3.0, 0.2094, 3.5]))
        self.pi = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
        self.v = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
        self.log_std = nn.Parameter(torch.tensor([-0.5]))
        nn.init.zeros_(self.pi[-1].bias)
        self.pi[-1].weight.data.mul_(0.01)

    def dist(self, o: torch.Tensor) -> torch.distributions.Normal:
        """Action distribution (in units of EXO_MAX, before clipping)."""
        return torch.distributions.Normal(self.pi(o / self.obs_scale).squeeze(-1), self.log_std.exp())

    def value(self, o: torch.Tensor) -> torch.Tensor:
        """State value."""
        return self.v(o / self.obs_scale).squeeze(-1)


class PPOController:
    """Deterministic (mean-action) PPO controller for evaluation."""

    def __init__(self, ac: ActorCritic) -> None:
        self.ac = ac.eval()

    def reset(self, n: int) -> None:
        """No internal state."""

    @torch.no_grad()
    def act(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        """Mean torque, clipped to the actuator limit."""
        mu = self.ac.pi(torch.as_tensor(obs_vector(obs)) / self.ac.obs_scale).squeeze(-1).numpy()
        return np.clip(mu, -1, 1) * EXO_MAX


def train_ppo(name: str, seed: int, updates: int = 60) -> dict:
    """Train the PPO actor-critic assist controller (clipped surrogate, GAE).

    Args:
        name (str): Run name.
        seed (int): Seed.
        updates (int): Policy updates (one 16-patient episode each).

    Returns:
        dict: Training summary.
    """
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    cohort = load_cohort()
    train, val = cohort[cohort.split == "train"], cohort[cohort.split == "val"]
    env = VecControlEnv(train, seed)
    ac = ActorCritic()
    opt = torch.optim.Adam(ac.parameters(), lr=3e-4)
    gamma, lam, clip = 0.99, 0.95, 0.2
    best, best_state, log = -1e9, None, []
    t0 = time.time()
    for it in range(updates):
        o = env.reset()
        O, A, R, LP, V, M, D, BOOT = [], [], [], [], [], [], [], []
        done = np.zeros(env.n, bool)
        while not done.all():
            ot = torch.as_tensor(o)
            with torch.no_grad():
                dist = ac.dist(ot)
                a = dist.sample()
                lp, v = dist.log_prob(a), ac.value(ot)
            tau = np.clip(a.numpy(), -1, 1) * EXO_MAX
            o2, r, term, trunc, alive = env.step(tau)
            m = alive & ~done
            with torch.no_grad():
                v2 = ac.value(torch.as_tensor(o2)).numpy()
            O.append(o), A.append(a.numpy()), R.append(r), LP.append(lp.numpy()), V.append(v.numpy())
            M.append(m), D.append(term.astype(np.float32)), BOOT.append(np.where(trunc, v2, 0.0))
            done |= term | trunc | ~env.sim.alive
            o = o2
        # ---- generalised advantage estimation (per patient) -------------------
        T = len(R)
        R, V, M, D, BOOT = map(np.array, (R, V, M, D, BOOT))
        adv = np.zeros_like(R)
        last = np.zeros(env.n)
        for t in reversed(range(T)):
            nxt_v = V[t + 1] if t + 1 < T else np.zeros(env.n)
            nxt_m = M[t + 1] if t + 1 < T else np.zeros(env.n, bool)
            # bootstrap from V(s') unless the step ended the episode
            v_next = np.where(nxt_m, nxt_v, BOOT[t])
            delta = R[t] + gamma * v_next * (1 - D[t]) - V[t]
            last = delta + gamma * lam * (1 - D[t]) * np.where(nxt_m, last, 0.0)
            adv[t] = last
        ret = adv + V
        mask = M.reshape(-1)
        Ob = torch.as_tensor(np.array(O).reshape(-1, 4)[mask])
        Ab = torch.as_tensor(np.array(A).reshape(-1)[mask])
        LPb = torch.as_tensor(np.array(LP).reshape(-1)[mask])
        ADV = torch.as_tensor(adv.reshape(-1)[mask], dtype=torch.float32)
        RET = torch.as_tensor(ret.reshape(-1)[mask], dtype=torch.float32)
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        for _ in range(10):
            perm = torch.randperm(len(Ob))
            for s in range(0, len(Ob), 512):
                b = perm[s:s + 512]
                dist = ac.dist(Ob[b])
                ratio = (dist.log_prob(Ab[b]) - LPb[b]).exp()
                pg = -torch.min(ratio * ADV[b], ratio.clamp(1 - clip, 1 + clip) * ADV[b]).mean()
                vl = F.mse_loss(ac.value(Ob[b]), RET[b])
                ent = dist.entropy().mean()
                loss = pg + 0.5 * vl - 0.001 * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                opt.step()
        row = dict(update=it + 1, train_return=float((R * M).sum(0).mean()),
                   train_falls=float(env.sim.fell.mean()), std=float(ac.log_std.exp().detach()), time_s=time.time() - t0)
        if (it + 1) % 5 == 0 or it == updates - 1:
            v = validate(PPOController(copy.deepcopy(ac)), val)
            row.update(v)
            if v["val_score"] > best:
                best, best_state = v["val_score"], copy.deepcopy(ac.state_dict())
            print(f"  [{name}] upd {it + 1:3d} train_ret {row['train_return']:6.1f} "
                  f"val falls {v['val_fall_rate']:.3f} |tau| {v['val_abs_tau']:.1f} "
                  f"score {v['val_score']:.2f} ({time.time() - t0:.0f}s)", flush=True)
        log.append(row)
    ac.load_state_dict(best_state)
    pd.DataFrame(log).to_csv(LOG_DIR / f"{name}.csv", index=False)
    meta = dict(name=name, kind="ppo", seed=seed, best_val_score=best, train_time_s=time.time() - t0,
                params=int(sum(p.numel() for p in ac.parameters())))
    torch.save({"state_dict": ac.state_dict(), "meta": meta}, CKPT_DIR / f"ctrl_{name}.pt")
    return meta


# --------------------------------------------------------------------------- #
# Validation (model selection on the VALIDATION cohort, never on test)
# --------------------------------------------------------------------------- #
def validate(ctrl, val: pd.DataFrame, trials: int = 2) -> Dict[str, float]:
    """Mean episode reward and fall rate on the validation cohort.

    Args:
        ctrl: Controller with ``reset`` / ``act``.
        val (pd.DataFrame): Validation patients.
        trials (int): Trials per patient (fixed seeds: same perturbations for
            every controller and every checkpoint).

    Returns:
        Dict[str, float]: val_fall_rate, val_abs_tau, val_rate and val_score
        (the shaped reward per second of standing, minus a fall penalty).
    """
    val = val.reset_index(drop=True)
    falls, tau, rate = [], [], []
    for tr in range(trials):
        diff = np.array(list(DIFFICULTY))[(np.arange(len(val)) + tr) % 3]
        res = run_trials(val, ctrl, seed=7000 + tr, difficulty=diff, record=False)
        falls.append(res["fell"]), tau.append(res["mean_abs_tau"]), rate.append(res["rms_jerk"])
    fr, at, rj = float(np.mean(falls)), float(np.mean(tau)), float(np.mean(rate))
    return dict(val_fall_rate=fr, val_abs_tau=at, val_rate=rj,
                val_score=-100 * fr - 0.5 * at - 0.005 * rj)


def tune_pd(ks=(0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0), ds=(0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6)) -> dict:
    """Grid-search the PD gains on the TRAINING cohort (same score as the RL agents).

    Args:
        ks: Stiffness gains (fraction of mgh).
        ds: Damping gains (fraction of mgh, s).

    Returns:
        dict: Best gains and the full grid.
    """
    cohort = load_cohort()
    tr = cohort[cohort.split == "train"].iloc[::2].reset_index(drop=True)
    grid = []
    for k in ks:
        for d in ds:
            v = validate(PDAssist(tr, k, d), tr)
            grid.append(dict(k=k, d=d, **v))
            print(f"  PD k={k:.2f} d={d:.2f} falls {v['val_fall_rate']:.3f} |tau| {v['val_abs_tau']:.1f} "
                  f"score {v['val_score']:.2f}", flush=True)
    best = max(grid, key=lambda r: r["val_score"])
    out = dict(best=best, grid=grid)
    (LOG_DIR / "pd_tuning.json").write_text(json.dumps(out, indent=2))
    return out


def tune_gate(thresholds=(0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8)) -> dict:
    """Choose the risk threshold of the risk-gated PD on the validation cohort.

    Args:
        thresholds: Candidate gating thresholds.

    Returns:
        dict: Best threshold and the grid (also stored in ``pd_tuning.json``).
    """
    cohort = load_cohort()
    val = cohort[cohort.split == "val"].reset_index(drop=True)
    f = LOG_DIR / "pd_tuning.json"
    t = json.loads(f.read_text())
    b = t["best"]
    grid = []
    for thr in thresholds:
        v = validate(RiskGatedPD(val, b["k"], b["d"], thr=thr), val)
        grid.append(dict(thr=thr, **v))
        print(f"  gate thr={thr:.2f} falls {v['val_fall_rate']:.3f} |tau| {v['val_abs_tau']:.1f} "
              f"score {v['val_score']:.2f}", flush=True)
    best = max(grid, key=lambda r: r["val_score"])
    t["gate"] = dict(thr=best["thr"], grid=grid)
    f.write_text(json.dumps(t, indent=2))
    return t["gate"]


# --------------------------------------------------------------------------- #
# Loading trained controllers
# --------------------------------------------------------------------------- #
RL_PLAN = {}
for _s in (42, 7, 99):
    RL_PLAN[f"dqn5_finetune_s{_s}"] = dict(kind="dqn", n_actions=5, init="w3", seed=_s)
    RL_PLAN[f"dqn5_scratch_s{_s}"] = dict(kind="dqn", n_actions=5, init="scratch", seed=_s)
    RL_PLAN[f"ppo_scratch_s{_s}"] = dict(kind="ppo", seed=_s)
RL_PLAN.update({
    "dqn2_finetune_s42": dict(kind="dqn", n_actions=2, init="w3", seed=42),
    "dqn2_scratch_s42": dict(kind="dqn", n_actions=2, init="scratch", seed=42),
    "dqn5_frozen1_s42": dict(kind="dqn", n_actions=5, init="w3", seed=42, freeze_first=True),
})


def load_controller(name: str, cohort: Optional[pd.DataFrame] = None):
    """Rebuild a controller by name.

    Args:
        name (str): ``none``, ``gravity``, ``pd``, ``dqn2_zeroshot``, a key of
            ``RL_PLAN`` or ``risk_gated_pd``.
        cohort (Optional[pd.DataFrame]): Patients (needed by model-based ones).

    Returns:
        object: Controller with ``reset`` / ``act``.
    """
    if name == "none":
        return NoAssist()
    if name == "gravity":
        return gravity_comp(cohort)
    if name == "pd":
        b = json.loads((LOG_DIR / "pd_tuning.json").read_text())["best"]
        return PDAssist(cohort, b["k"], b["d"])
    if name == "dqn2_zeroshot":
        return DQNController(make_qnet(2, "w3"), 2)
    if name == "risk_gated_pd":
        t = json.loads((LOG_DIR / "pd_tuning.json").read_text())
        b = t["best"]
        return RiskGatedPD(cohort, b["k"], b["d"], thr=t.get("gate", {}).get("thr"))
    cfg = RL_PLAN[name]
    ck = torch.load(CKPT_DIR / f"ctrl_{name}.pt", map_location="cpu", weights_only=False)
    if cfg["kind"] == "dqn":
        q = make_qnet(cfg["n_actions"], "scratch")
        q.load_state_dict(ck["state_dict"])
        return DQNController(q, cfg["n_actions"])
    ac = ActorCritic()
    ac.load_state_dict(ck["state_dict"])
    return PPOController(ac)


class RiskGatedPD:
    """PD assist enabled only while the W6 fall predictor raises an alarm.

    The fine-tuned W2 LSTM reads the last 16 observations (CartPole
    coordinates + the commanded torque as the action channel), as in the
    fall-warning experiments. While the risk is above the gating threshold,
    the PD assist is on, and it stays on for 0.5 s after the last alarm
    (hysteresis). The gating threshold is tuned on the VALIDATION cohort
    (``tune_gate``). The alarm threshold (F1 optimum) would switch the assist
    on too late, because an alarm only has to come 0.5 s before the fall.

    Args:
        cohort (pd.DataFrame): Patients.
        k, d (float): PD gains (the tuned ones).
        model_name (str): Predictor checkpoint (``pred_<name>.pt``).
    """

    def __init__(self, cohort: pd.DataFrame, k: float, d: float,
                 model_name: str = "lstm_finetune_s42", thr: Optional[float] = None) -> None:
        from w2.model import build_model
        self.pd = PDAssist(cohort, k, d)
        ck = torch.load(CKPT_DIR / f"pred_{model_name}.pt", map_location="cpu", weights_only=False)
        self.model = build_model(ck["model_cfg"])
        self.model.load_state_dict(ck["model_state"])
        self.model.eval()
        self.mean, self.scale = ck["scaler_mean"], ck["scaler_scale"]
        self.thr = ck["meta"]["thr_f1"] if thr is None else float(thr)

    def reset(self, n: int) -> None:
        """Clear the observation history."""
        self.hist = np.zeros((n, 16, 5), np.float32)
        self.hold = np.zeros(n)
        self.risk = np.zeros(n)

    @torch.no_grad()
    def act(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        """Gated PD torque."""
        row = np.concatenate([obs["cp_full"], exo_to_action(obs["cmd_prev"])[:, None]], axis=1)
        self.hist = np.roll(self.hist, -1, axis=1)
        self.hist[:, -1] = row
        x = np.clip((self.hist - self.mean) / self.scale, -8, 8).astype(np.float32)
        xb = torch.as_tensor(x)
        self.risk = torch.sigmoid(self.model(xb, torch.full((len(xb),), 16, dtype=torch.long))).numpy()
        self.hold = np.where(self.risk >= self.thr, 25, np.maximum(self.hold - 1, 0))
        return self.pd.act(obs) * (self.hold > 0)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def train_named(name: str) -> dict:
    """Train one run of ``RL_PLAN``."""
    cfg = RL_PLAN[name]
    if cfg["kind"] == "dqn":
        return train_dqn(name, cfg["n_actions"], cfg["init"], cfg["seed"],
                         freeze_first=cfg.get("freeze_first", False))
    return train_ppo(name, cfg["seed"])


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description="Workshop 6 balance-assist controllers")
    ap.add_argument("--tune-pd", action="store_true")
    ap.add_argument("--tune-gate", action="store_true")
    ap.add_argument("--train", type=str, default=None)
    ap.add_argument("--train-all", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()
    if args.tune_pd:
        print(tune_pd()["best"])
        print(tune_gate())
    if args.tune_gate:
        print(tune_gate())
    if args.train:
        print(train_named(args.train))
    if args.train_all:
        for name in RL_PLAN:
            if args.skip_existing and (CKPT_DIR / f"ctrl_{name}.pt").exists():
                continue
            print(train_named(name))


if __name__ == "__main__":
    main()
