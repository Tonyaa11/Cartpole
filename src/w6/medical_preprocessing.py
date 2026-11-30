"""
medical_preprocessing.py - Medical-specific data handling for the balance-assist exoskeleton.

Machine Learning - Workshop 6 (Medical Robotics Control Adaptation, Team 5)

The "modality" of this medical task is wearable robot sensing: the ankle-joint
encoder of the exoskeleton (sway angle relative to the foot), a gyroscope on
the shank cuff and pressure insoles that give the centre of pressure (COP).
Raw signals arrive at 200 Hz with the typical problems of real devices. This
module turns them into the 50 Hz, CartPole-shaped observations that the
transferred W1-W5 models expect.

Raw-signal problems and how each is handled (all steps are CAUSAL)
------------------------------------------------------------------
1. Encoder zero offset: the exoskeleton's zero is not the gravity vertical
   (strap position, shank shape; ~1.5 deg SD) -> static calibration during the
   first 1.5 s of quiet standing. In static equilibrium the COM projection
   equals the mean COP, so the offset is chosen to make h sin(theta) equal to
   the mean COP (second half of the window).
2. Gyroscope bias -> mean rate during the same calibration window.
3. Insole dropouts (zeros) -> detection plus last-valid-value hold.
4. Sensor noise, quantisation and aliasing when going from 200 Hz to 50 Hz ->
   2nd-order Butterworth low-pass (12 Hz) before decimation. The filter is
   CAUSAL (``sosfilt`` with state), never ``filtfilt``: a zero-phase filter
   would use future samples, which a real-time fall predictor cannot do. That
   would be information leakage, the same mistake W1 avoided by splitting by
   episode.
5. Patient heterogeneity (height, foot length, preferred lean) -> patient-
   specific normalisation by the limits of stability. Positions are expressed
   as the fraction of the distance from the quiet-stance point to the heel or
   to the toes (+-1 = edge of the foot). Velocities are rescaled by the body's
   natural frequency (Hof et al., 2005, extrapolated COM). This maps every
   patient onto the dimensionless CartPole state space: theta = +-0.2095 rad
   is the edge of the foot, x = +-2.4 the COP at the heel or toes.

The "raw" mode skips steps 1-5 (uncalibrated encoder, raw gyro, insole COP
with zeros, naive decimation, global z-score). It is the "without
medical-specific preprocessing" ablation of the brief.

Dataset
-------
``build_dataset`` runs closed-loop trials for the train / val / test cohorts
(patient-level split, like the episode-level split of W1). Each trial uses a
data-collection controller (no assistance or a weak PD assist), and every 50 Hz
step is stored. The label is 1 when the patient falls within the next 0.5 s
(25 steps), the clinical warning horizon.

Usage
-----
    python src/w6/medical_preprocessing.py            # build data/robotics/
    python src/w6/medical_preprocessing.py --summary  # print dataset summary
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt, sosfilt_zi

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from w1.dataset import ROOT_DIR  # noqa: E402
from w1.features import THETA_LIMIT, X_LIMIT  # noqa: E402
from w6.balance_env import (CALIB_S, CTRL_DT, DIFFICULTY, DT, EXO_MAX, SUBSTEPS,  # noqa: E402
                            VecBalanceSim, cartpole_omega0, patient_omega0, sample_cohort)

# --------------------------------------------------------------------------- #
# Paths and constants
# --------------------------------------------------------------------------- #
DATA_DIR = ROOT_DIR / "data" / "robotics"
CACHE_DIR = DATA_DIR / "cache"          # large generated arrays (git-ignored)
SPLITS = {"train": (160, 1000), "val": (40, 2000), "test": (100, 3000)}  # (patients, seed)
TRIALS_PER_PATIENT = 6
HORIZON = 25                            # 0.5 s warning horizon (steps at 50 Hz)
WINDOW = 16                             # 0.32 s past-only window (as in W2)
CALIB_STEPS = int(round(CALIB_S / CTRL_DT))   # first usable control step (50)
CP_COLS = ["x", "x_dot", "theta", "theta_dot", "action"]          # W2 layout
RAW_COLS = ["enc_raw", "gyro_raw", "cop_raw", "dcop_raw", "exo_cmd"]  # ablation
OMEGA_CP = cartpole_omega0()


def side_norm(v: np.ndarray, ref: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Normalise a position by the limits of stability (asymmetric foot).

    Args:
        v (np.ndarray): Position (m), relative to the ankle.
        ref (np.ndarray): Quiet-stance position (m).
        lo (np.ndarray): Heel edge (m, negative).
        hi (np.ndarray): Toe edge (m, positive).

    Returns:
        np.ndarray: 0 at quiet stance, +1 at the toes, -1 at the heel.
    """
    d = v - ref
    return np.where(d >= 0, d / (hi - ref), d / (ref - lo))


def side_scale(v: np.ndarray, ref: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Normalise a velocity by the margin in the direction of motion (1/s).

    Args:
        v (np.ndarray): Velocity (m/s).
        ref, lo, hi (np.ndarray): As in ``side_norm``.

    Returns:
        np.ndarray: Velocity divided by the distance to the edge it moves towards.
    """
    return np.where(v >= 0, v / (hi - ref), v / (ref - lo))


# --------------------------------------------------------------------------- #
# Online (causal) preprocessing pipeline
# --------------------------------------------------------------------------- #
class OnlinePreprocessor:
    """Causal sensor pipeline run once per 20 ms control period.

    Args:
        patients (pd.DataFrame): Cohort rows of the simulated patients (only
            intake measurements are used: height-derived ``h``, foot edges).
        mode (str): ``"full"`` (medical-specific preprocessing) or ``"raw"``.
    """

    def __init__(self, patients: pd.DataFrame, mode: str = "full") -> None:
        self.mode = mode
        self.h = patients["h"].to_numpy()
        self.heel = patients["x_heel"].to_numpy()
        self.toe = patients["x_toe"].to_numpy()
        self.n = len(patients)
        self.w_ratio = OMEGA_CP / patient_omega0(self.h)   # time-scale conversion
        self.sos = butter(2, 12.0, fs=1.0 / DT, output="sos")
        self.cal_steps = int(round(CALIB_S / CTRL_DT))
        self.reset()

    def reset(self) -> None:
        """Clear filter states and calibration (call at every trial start).

        Returns:
            None
        """
        n = self.n
        self.k = 0
        self.zi = None
        self.last_cop = np.full(n, 0.03)
        self.cal_n = 0
        self.cal_gyro = np.zeros(n)
        self.cal_cop = np.zeros(n)
        self.cal_theta = np.zeros(n)
        self.bias = np.zeros(n)
        self.x_ref = np.full(n, 0.03)
        self.offset = np.zeros(n)
        self.prev_cop = None
        self.prev_raw_cop = None

    def update(self, raw: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Process the four raw 200 Hz samples of one control period.

        Args:
            raw (Dict[str, np.ndarray]): ``enc``, ``gyro``, ``cop``,
                ``cop_valid``; each of shape ``(N, 4)``.

        Returns:
            Dict[str, np.ndarray]: ``cp_full`` (N, 4) CartPole-coordinate
            observation ``[x, x_dot, theta, theta_dot]``, ``raw4`` (N, 4)
            raw-unit features, ``cp`` (the one selected by ``mode``) and the
            physical estimates ``x_com``, ``v_com``, ``cop``, ``x_ref``,
            ``xcom_n``, ``mos``, ``missing``.
        """
        enc, gyro, cop, valid = raw["enc"], raw["gyro"], raw["cop"], raw["cop_valid"]
        n = self.n
        calibrating = self.k < self.cal_steps
        # ---- (3) dropout handling: hold the last valid COP ------------------
        cop_ff = np.empty_like(cop)
        for j in range(SUBSTEPS):
            self.last_cop = np.where(valid[:, j], cop[:, j], self.last_cop)
            cop_ff[:, j] = self.last_cop
        # ---- (2) gyro bias estimate (static calibration window) -------------
        if calibrating:
            self.cal_gyro += gyro.mean(axis=1)
            self.bias = self.cal_gyro / (self.k + 1)
        # ---- (4) causal Butterworth low-pass, then decimation 200 -> 50 Hz --
        block = np.stack([enc, gyro - self.bias[:, None], cop_ff], axis=0)   # (3, N, 4)
        if self.zi is None:
            zi0 = sosfilt_zi(self.sos)                                     # (sections, 2)
            self.zi = zi0[:, None, None, :] * block[None, :, :, 0, None]   # (sec, 3, N, 2)
        filt, self.zi = sosfilt(self.sos, block, axis=-1, zi=self.zi)
        th_f, om_f, cop_f = filt[0, :, -1], filt[1, :, -1], filt[2, :, -1]
        # ---- (1) calibration of the reference posture and encoder offset -----
        if calibrating and self.k >= self.cal_steps // 2:      # second half of the window
            self.cal_n += 1
            self.cal_cop += cop_f
            self.cal_theta += th_f
            self.x_ref = self.cal_cop / self.cal_n
            self.offset = np.arcsin(np.clip(self.x_ref / self.h, -1, 1)) - self.cal_theta / self.cal_n
        theta = th_f + self.offset
        x_com = self.h * np.sin(theta)
        v_com = self.h * np.cos(theta) * om_f
        dcop = np.zeros(n) if self.prev_cop is None else (cop_f - self.prev_cop) / CTRL_DT
        self.prev_cop = cop_f
        # ---- (5) patient-specific normalisation to CartPole coordinates ------
        xr = self.x_ref
        cp = np.stack([
            X_LIMIT * side_norm(cop_f, xr, self.heel, self.toe),
            X_LIMIT * side_scale(dcop, xr, self.heel, self.toe) * self.w_ratio,
            THETA_LIMIT * side_norm(x_com, xr, self.heel, self.toe),
            THETA_LIMIT * side_scale(v_com, xr, self.heel, self.toe) * self.w_ratio,
        ], axis=1)
        xcom_n = side_norm(x_com + v_com / patient_omega0(self.h), xr, self.heel, self.toe)
        # ---- raw-unit features (ablation: no medical-specific preprocessing) --
        raw_cop = cop[:, -1]
        draw = np.zeros(n) if self.prev_raw_cop is None else (raw_cop - self.prev_raw_cop) / CTRL_DT
        self.prev_raw_cop = raw_cop
        raw4 = np.stack([enc[:, -1], gyro[:, -1], raw_cop, draw], axis=1)
        self.k += 1
        return {"cp": cp if self.mode == "full" else raw4, "cp_full": cp, "raw4": raw4,
                "x_com": x_com, "v_com": v_com, "cop": cop_f, "x_ref": xr.copy(),
                "xcom_n": xcom_n, "mos": 1.0 - np.abs(xcom_n),
                "missing": 1.0 - valid.mean(axis=1)}


def exo_to_action(tau: np.ndarray) -> np.ndarray:
    """Map an exoskeleton torque command to the W2 ``action`` channel in [0, 1].

    CartPole actions are 0 (push left) and 1 (push right); here 0 = full
    dorsiflexion assist (-50 N m), 0.5 = no assist, 1 = full plantarflexion
    assist (+50 N m).

    Args:
        tau (np.ndarray): Torque command (N m).

    Returns:
        np.ndarray: Action channel value.
    """
    return 0.5 + 0.5 * np.clip(tau, -EXO_MAX, EXO_MAX) / EXO_MAX


# --------------------------------------------------------------------------- #
# Closed-loop trial runner (shared by data generation and controller evaluation)
# --------------------------------------------------------------------------- #
def run_trials(cohort: pd.DataFrame, controller, seed: int, difficulty: np.ndarray,
               record: bool = True, mode: str = "full", pert_accel: Optional[np.ndarray] = None,
               risk_model=None) -> Dict[str, np.ndarray]:
    """Run one trial for every patient of ``cohort`` in parallel.

    Args:
        cohort (pd.DataFrame): Patients (one trial each).
        controller: Object with ``reset(n)`` and ``act(obs) -> torque (N,)``.
        seed (int): Seed of the simulator (noise and perturbations).
        difficulty (np.ndarray): Difficulty string per patient.
        record (bool): Store per-step arrays (needed for datasets).
        mode (str): Preprocessing mode given to the controller.
        pert_accel (Optional[np.ndarray]): External platform acceleration.
        risk_model: Optional callable that receives the recent observation
            history and returns a fall risk per patient (risk-gated assist).

    Returns:
        Dict[str, np.ndarray]: Per-step records (``(N, T, ...)``) when
        ``record`` is True, plus per-patient outcomes (fell, fall time,
        side) and control statistics.
    """
    sim = VecBalanceSim(cohort, seed=seed, difficulty=difficulty, pert_accel=pert_accel)
    prep = OnlinePreprocessor(cohort, mode=mode)
    n, T = len(cohort), int(round(sim.trial_s / CTRL_DT))
    controller.reset(n)
    rec = {k: np.zeros((n, T, 4), np.float32) for k in ("cp", "raw4")} if record else {}
    if record:
        for k in ("cmd", "theta", "omega", "x_cop", "tau_e", "accel", "xcom_n", "mos", "missing"):
            rec[k] = np.zeros((n, T), np.float32)
    alive_steps = np.zeros(n, int)
    abs_tau, jerk, sway2, cmd_prev = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    sat, assist_on = np.zeros(n), np.zeros(n)
    obs = None
    for t in range(T):
        cmd = np.zeros(n) if (obs is None or t < CALIB_STEPS) else controller.act(obs)
        cmd = np.clip(cmd, -EXO_MAX, EXO_MAX)
        alive = sim.alive.copy()
        out = sim.step(cmd)
        obs = prep.update(out)
        obs["t"] = t
        obs["cmd_prev"] = cmd
        if record:
            rec["cp"][:, t], rec["raw4"][:, t] = obs["cp_full"], obs["raw4"]
            rec["cmd"][:, t] = cmd
            for k in ("theta", "omega", "x_cop", "tau_e", "accel"):
                rec[k][:, t] = out[k]
            for k in ("xcom_n", "mos", "missing"):
                rec[k][:, t] = obs[k]
        if t >= CALIB_STEPS:
            a = alive.astype(float)
            alive_steps += alive
            abs_tau += a * np.abs(out["tau_e"])
            jerk += a * ((cmd - cmd_prev) / CTRL_DT) ** 2
            th_ref = np.arcsin(cohort["x_ref"].to_numpy() / cohort["h"].to_numpy())
            sway2 += a * np.degrees(out["theta"] - th_ref) ** 2
            sat += a * (np.abs(cmd) >= EXO_MAX - 1e-6)
            assist_on += a * (np.abs(cmd) > 5.0)
        cmd_prev = cmd
        if sim.done:
            break
    steps = np.maximum(alive_steps, 1)
    res = dict(fell=sim.fell.copy(), fall_time=sim.fall_time.copy(), fall_side=sim.fall_side.copy(),
               n_steps=np.where(sim.fell, np.floor(np.nan_to_num(sim.fall_time) / CTRL_DT).astype(int),
                                t + 1),
               mean_abs_tau=abs_tau / steps, rms_jerk=np.sqrt(jerk / steps),
               rms_sway_deg=np.sqrt(sway2 / steps), sat_frac=sat / steps, assist_frac=assist_on / steps,
               n_perts=np.array([len(s) for s in sim.schedules]))
    if record:
        res.update(rec)
    return res


class PDAssist:
    """Proportional-derivative "virtual stiffness" assist (Emmens et al., 2018).

    ``tau = K * mgh * (x_com - x_ref) / h + D * mgh * v_com / h`` with gains in
    units of the patient's own gravitational stiffness ``mgh``.

    Args:
        cohort (pd.DataFrame): Patients (for ``mgh`` and ``h``).
        k (float): Stiffness gain (fraction of mgh).
        d (float): Damping gain (fraction of mgh, seconds).
    """

    def __init__(self, cohort: pd.DataFrame, k: float, d: float) -> None:
        self.mgh, self.h = cohort["mgh"].to_numpy(), cohort["h"].to_numpy()
        self.k, self.d = k, d

    def reset(self, n: int) -> None:
        """No internal state."""

    def act(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        """Compute the assist torque.

        Args:
            obs (Dict[str, np.ndarray]): Output of ``OnlinePreprocessor.update``.

        Returns:
            np.ndarray: Torque command (N m).
        """
        return self.mgh * (self.k * (obs["x_com"] - obs["x_ref"]) + self.d * obs["v_com"]) / self.h


class NoAssist:
    """Zero torque (transparent exoskeleton)."""

    def reset(self, n: int) -> None:
        """No internal state."""

    def act(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        """Return zeros."""
        return np.zeros(len(obs["x_com"]))


# --------------------------------------------------------------------------- #
# Dataset generation (closed-loop data collection)
# --------------------------------------------------------------------------- #
COLLECTION_POLICIES = {0: ("none", 0.0, 0.0), 1: ("pd_weak", 0.15, 0.04), 2: ("pd_mild", 0.30, 0.08)}


class MixedCollector:
    """Data-collection controller: a fixed policy per patient for the trial.

    Args:
        cohort (pd.DataFrame): Patients.
        policy_ids (np.ndarray): Index into ``COLLECTION_POLICIES`` per patient.
    """

    def __init__(self, cohort: pd.DataFrame, policy_ids: np.ndarray) -> None:
        self.ctrls = [PDAssist(cohort, k, d) for _, k, d in COLLECTION_POLICIES.values()]
        self.ids = policy_ids

    def reset(self, n: int) -> None:
        """No internal state."""

    def act(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        """Torque of each patient's policy."""
        all_t = np.stack([c.act(obs) for c in self.ctrls])
        return all_t[self.ids, np.arange(all_t.shape[1])]


def build_split(name: str) -> Dict[str, np.ndarray]:
    """Simulate every trial of one cohort split and flatten to 50 Hz rows.

    Args:
        name (str): ``"train"``, ``"val"`` or ``"test"``.

    Returns:
        Dict[str, np.ndarray]: Row arrays (features, truth, labels, ids) and
        the trial table (one row per trial).
    """
    n_pat, seed = SPLITS[name]
    start = {"train": 0, "val": 10_000, "test": 20_000}[name]
    cohort = sample_cohort(n_pat, seed=seed, start_id=start)
    rng = np.random.RandomState(seed + 1)
    rows, trials = {k: [] for k in ("cp", "raw4", "cmd", "theta", "omega", "x_cop", "tau_e",
                                    "accel", "xcom_n", "mos", "missing", "label", "episode",
                                    "t_idx", "pid")}, []
    for tr in range(TRIALS_PER_PATIENT):
        diff = np.array(list(DIFFICULTY))[(np.arange(n_pat) + tr) % 3]
        pol = rng.randint(0, 3, size=n_pat)
        res = run_trials(cohort, MixedCollector(cohort, pol), seed=seed * 10 + tr, difficulty=diff)
        for i in range(n_pat):
            T = int(res["n_steps"][i])
            ep = int(cohort.pid[i]) * 100 + tr
            lab = np.zeros(T, np.int8)
            if res["fell"][i]:
                lab[max(0, T - HORIZON):] = 1
            sl = slice(0, T)
            for k in ("cp", "raw4", "cmd", "theta", "omega", "x_cop", "tau_e", "accel",
                      "xcom_n", "mos", "missing"):
                rows[k].append(res[k][i, sl])
            rows["label"].append(lab)
            rows["episode"].append(np.full(T, ep, np.int64))
            rows["t_idx"].append(np.arange(T, dtype=np.int32))
            rows["pid"].append(np.full(T, int(cohort.pid[i]), np.int32))
            trials.append(dict(episode=ep, pid=int(cohort.pid[i]), trial=tr, difficulty=diff[i],
                               policy=COLLECTION_POLICIES[pol[i]][0], fell=bool(res["fell"][i]),
                               fall_side=int(res["fall_side"][i]), n_steps=T,
                               fall_time=float(res["fall_time"][i])))
    out = {k: np.concatenate(v) for k, v in rows.items()}
    out["action"] = exo_to_action(out["cmd"]).astype(np.float32)
    return out, pd.DataFrame(trials), cohort


def build_dataset() -> None:
    """Generate and save the three splits (``data/robotics``).

    Saves ``cohort.csv`` and ``trials.csv`` (small, committed) and
    ``cache/<split>.npz`` (large, regenerated deterministically).

    Returns:
        None
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cohorts, trials = [], []
    for name in SPLITS:
        data, tri, coh = build_split(name)
        np.savez_compressed(CACHE_DIR / f"{name}.npz", **data)
        coh["split"], tri["split"] = name, name
        cohorts.append(coh)
        trials.append(tri)
        print(f"[{name}] patients={len(coh)} trials={len(tri)} rows={len(data['label']):,} "
              f"falls={tri.fell.mean():.3f} pos_rate={data['label'].mean():.4f}")
    pd.concat(cohorts).to_csv(DATA_DIR / "cohort.csv", index=False)
    pd.concat(trials).to_csv(DATA_DIR / "trials.csv", index=False)
    split_ids = {k: [int(p) for p in c.pid] for k, c in zip(SPLITS, cohorts)}
    (DATA_DIR / "splits.json").write_text(json.dumps(split_ids))


def load_split(name: str) -> Dict[str, np.ndarray]:
    """Load one split, generating the dataset first if needed.

    Args:
        name (str): Split name.

    Returns:
        Dict[str, np.ndarray]: Row arrays.
    """
    f = CACHE_DIR / f"{name}.npz"
    if not f.exists():
        build_dataset()
    d = np.load(f)
    return {k: d[k] for k in d.files}


def load_cohort() -> pd.DataFrame:
    """Read the cohort table (all splits)."""
    if not (DATA_DIR / "cohort.csv").exists():
        build_dataset()
    return pd.read_csv(DATA_DIR / "cohort.csv")


def load_trials() -> pd.DataFrame:
    """Read the trial table (all splits)."""
    if not (DATA_DIR / "trials.csv").exists():
        build_dataset()
    return pd.read_csv(DATA_DIR / "trials.csv")


# --------------------------------------------------------------------------- #
# Feature matrices and windows
# --------------------------------------------------------------------------- #
def feature_matrix(d: Dict[str, np.ndarray], mode: str = "full") -> np.ndarray:
    """Per-row 5-channel features in the W2 layout.

    Args:
        d (Dict[str, np.ndarray]): Split arrays.
        mode (str): ``"full"`` (CartPole coordinates) or ``"raw"`` (raw units).

    Returns:
        np.ndarray: ``(rows, 5)`` float32.
    """
    if mode == "full":
        return np.concatenate([d["cp"], d["action"][:, None]], axis=1).astype(np.float32)
    return np.concatenate([d["raw4"], d["cmd"][:, None]], axis=1).astype(np.float32)


def usable_rows(d: Dict[str, np.ndarray]) -> np.ndarray:
    """Rows with a full 16-step history after the calibration second.

    Args:
        d (Dict[str, np.ndarray]): Split arrays.

    Returns:
        np.ndarray: Row indices.
    """
    return np.where(d["t_idx"] >= CALIB_STEPS + WINDOW - 1)[0]


def make_windows(F: np.ndarray, rows: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """Past-only windows ending at ``rows`` (all rows have a full history).

    Args:
        F (np.ndarray): Per-row features ``(n_rows, C)``, rows sorted by
            episode and time.
        rows (np.ndarray): Last row of each window.
        window (int): Window length.

    Returns:
        np.ndarray: ``(len(rows), window, C)`` float32.
    """
    idx = rows[:, None] + np.arange(-window + 1, 1)[None, :]
    return F[idx]


def train_rows(d: Dict[str, np.ndarray], neg_stride: int = 4, seed: int = 0) -> np.ndarray:
    """Training rows: every positive row plus a strided subset of negatives.

    Consecutive windows overlap by 15/16 steps, so keeping every 4th negative
    loses little information and makes CPU training ~3x faster. The class
    ratio this creates is corrected by ``pos_weight`` / reweighting, never by
    discarding positives.

    Args:
        d (Dict[str, np.ndarray]): Split arrays.
        neg_stride (int): Keep one negative row out of ``neg_stride``.
        seed (int): Random phase of the stride.

    Returns:
        np.ndarray: Sorted row indices.
    """
    rows = usable_rows(d)
    rng = np.random.RandomState(seed)
    phase = rng.randint(neg_stride)
    keep = (d["label"][rows] == 1) | ((d["t_idx"][rows] + phase) % neg_stride == 0)
    return rows[keep]


class Standardizer:
    """Per-channel z-score fitted on training rows only (no leakage)."""

    def __init__(self, F: np.ndarray) -> None:
        self.mean = F.mean(axis=0)
        self.scale = F.std(axis=0) + 1e-8

    def __call__(self, X: np.ndarray) -> np.ndarray:
        """Apply the transform (works on rows or windows)."""
        return ((X - self.mean) / self.scale).astype(np.float32)


# --------------------------------------------------------------------------- #
# Class imbalance and medical-specific augmentation
# --------------------------------------------------------------------------- #
def pos_weight(y: np.ndarray) -> float:
    """Negative / positive ratio used by the weighted BCE loss.

    Args:
        y (np.ndarray): Binary labels.

    Returns:
        float: ``n_neg / n_pos``.
    """
    return float((y == 0).sum() / max((y == 1).sum(), 1))


def augment_physiological(X: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    """Physiologically meaningful augmentation of CartPole-coordinate windows.

    1. Anthropometric time-warp: the body pendulum's time constant scales
       with sqrt(h). A +-10 % change in height warps time by about +-5 %.
       The window is resampled with its LAST step fixed (past-only).
    2. Limits-of-stability measurement error: +-5 % amplitude scaling of the
       position and velocity channels (foot length measured at intake).
    3. Sensor noise at device level (consumer-grade IMU / insole).

    The sign of the window is NEVER flipped (see ``augment_generic``).

    Args:
        X (np.ndarray): Windows ``(n, T, 5)`` in CartPole coordinates.
        rng (np.random.RandomState): Random generator.

    Returns:
        np.ndarray: Augmented copy.
    """
    n, T, _ = X.shape
    out = X.copy()
    warp = rng.uniform(0.95, 1.05, size=n)
    src = (T - 1) - (T - 1 - np.arange(T))[None, :] * warp[:, None]   # last step fixed
    src = np.clip(src, 0, T - 1)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    w = (src - lo)[..., None]
    ii = np.arange(n)[:, None]
    out = X[ii, lo] * (1 - w) + X[ii, hi] * w
    out[..., :4] *= rng.uniform(0.95, 1.05, size=(n, 1, 1))
    out[..., :4] += rng.normal(0, 1, size=out[..., :4].shape) * np.array([0.03, 0.05, 0.003, 0.005])
    return out.astype(np.float32)


def augment_generic(X: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    """Generic augmentation that BREAKS medical meaning (negative control).

    Random sign flip (mirror forward / backward) plus large Gaussian noise. It
    was harmless for CartPole, which is left/right symmetric. A human foot is
    not symmetric (toes 3-4x farther from the ankle than the heel), and
    backward falls are more common, so flipping creates impossible windows
    with wrong labels.

    Args:
        X (np.ndarray): Windows ``(n, T, 5)``.
        rng (np.random.RandomState): Random generator.

    Returns:
        np.ndarray: Augmented copy.
    """
    out = X.copy()
    flip = rng.rand(len(X)) < 0.5
    out[flip, :, :4] *= -1
    out[flip, :, 4] = 1.0 - out[flip, :, 4]
    out[..., :4] += rng.normal(0, 1, size=out[..., :4].shape) * np.array([0.1, 0.2, 0.01, 0.02])
    return out.astype(np.float32)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def summary() -> pd.DataFrame:
    """Dataset summary per split (patients, trials, falls, positive rate).

    Returns:
        pd.DataFrame: One row per split.
    """
    tri, coh = load_trials(), load_cohort()
    rows = []
    for name in SPLITS:
        d = load_split(name)
        t = tri[tri.split == name]
        u = usable_rows(d)
        rows.append(dict(split=name, patients=int((coh.split == name).sum()), trials=len(t),
                         fall_rate=t.fell.mean(), backward_share=(t.fall_side[t.fell] == -1).mean(),
                         rows=len(u), pos_rate=d["label"][u].mean(),
                         minutes=len(u) * CTRL_DT / 60))
    return pd.DataFrame(rows)


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--summary", action="store_true", help="only print the summary")
    args = ap.parse_args()
    if not args.summary:
        build_dataset()
    print(summary().round(4).to_string(index=False))


if __name__ == "__main__":
    main()
