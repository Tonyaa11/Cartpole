"""
balance_env.py - Virtual-patient model of human standing balance with an ankle exoskeleton.

Machine Learning - Workshop 6 (Medical Robotics Control Adaptation, Team 5)

Why this model
--------------
CartPole is an inverted pendulum stabilised by a moving base. Human quiet
standing is also an inverted pendulum. The body pivots about the ankles, and
the centre of pressure (COP) under the feet moves under the centre of mass
(COM) to keep it balanced (the "ankle strategy"; Winter, 1995). The medical
counterpart of CartPole is therefore:

    CartPole                         Standing patient + ankle exoskeleton
    --------                         -------------------------------------
    pole angle theta                 body sway angle (COM over the ankle)
    cart position x                  centre of pressure (COP) under the feet
    push left / push right           dorsiflexion / plantarflexion assist torque
    |theta| > 12 deg -> failure      COM leaves the base of support -> fall
    |x| > 2.4 m -> failure           COP saturates at the heel or the toes

Physics (sagittal plane, single-link inverted pendulum about the ankle)
-----------------------------------------------------------------------
    J * theta_ddot = m g h sin(theta) - tau_ankle + tau_pert
    tau_ankle      = clip(tau_human + tau_exo, m g x_heel, m g x_toe)   (COP limit)
    x_cop          = tau_ankle / (m g)

* ``tau_human`` is a delayed PD neural controller plus intrinsic (non-delayed)
  ankle stiffness, with sensory and motor noise, muscle activation lag and
  plantarflexion / dorsiflexion strength limits. The parameter ranges come
  from the posture-control literature: total stiffness ~1.3-1.5 mgh (Peterka,
  2002), intrinsic stiffness below mgh (Loram & Lakie, 2002), and a feedback
  delay of ~150 ms (Mahboobin et al., 2007).
* ``tau_exo`` is the assistive torque of a bilateral powered ankle exoskeleton.
  It is saturated at 50 N m (2 x 25 N m, as in Raz et al., 2024) and follows a
  20 ms actuator lag. A WEARABLE exoskeleton cannot push the COP outside the
  feet, so the total ankle torque is still limited by the base of support.
* ``tau_pert`` is the inertial torque of a support-surface translation
  (perturbation-based balance training, PBT; Mansfield et al., 2015).
* A FALL is the COM projection leaving the foot (heel or toes). From then on no
  ankle torque can recover balance (Hof et al., 2005), so the trial ends and the
  patient is caught by the safety harness.

Virtual patients
----------------
``sample_cohort`` draws patients with sex, age group, anthropometrics (height,
mass, foot length), an impairment type (none, sensory loss, neural delay,
muscle weakness) and a severity, plus the sensor grade of their device (clinic
or consumer IMU). These attributes are the subgroups of the fairness analysis.

Simulation rates
----------------
Physics and raw sensors run at 200 Hz (``DT = 5 ms``). The exoskeleton
controller acts every 20 ms (50 Hz), which is exactly the CartPole decision
period (``TAU = 0.02 s`` in ``src/w3/env.py``).

Usage
-----
    python src/w6/balance_env.py            # calibration table of the cohort
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
G = 9.81                 # gravity (m/s^2)
DT = 0.005               # physics / raw-sensor step (s) -> 200 Hz
CTRL_DT = 0.02           # controller period (s) -> 50 Hz (same as CartPole TAU)
SUBSTEPS = int(round(CTRL_DT / DT))   # 4 physics steps per control step
TRIAL_S = 15.0           # duration of one balance-training trial (s)
CALIB_S = 1.5             # quiet-standing calibration at the start of a trial (s)
FIRST_PERT_S = 2.0       # no perturbation before this time (s)
EXO_MAX = 50.0           # exoskeleton torque limit (N m), 2 x 25 N m (Raz et al., 2024)
EXO_LAG = 0.02           # actuator time constant (s)
MUSCLE_LAG = 0.05        # muscle activation time constant (s)
MAX_DELAY_S = 0.40       # longest neural delay the ring buffer can hold (s)
J_FACTOR = 1.10          # J = J_FACTOR * m * h^2 (distributed-segment correction)

IMPAIRMENTS = ("none", "sensory", "delay", "weakness")
AGE_GROUPS = ("young", "middle", "older")
DIFFICULTY = {           # platform-acceleration ranges per trial difficulty (m/s^2)
    "low": (0.6, 1.4),
    "medium": (1.2, 2.2),
    "high": (1.8, 3.0),
}


# --------------------------------------------------------------------------- #
# Virtual-patient cohort
# --------------------------------------------------------------------------- #
def sample_cohort(n: int, seed: int, start_id: int = 0) -> pd.DataFrame:
    """Draw ``n`` virtual patients with physiologically plausible parameters.

    Sex and age group are balanced by construction, as in a stratified clinical
    recruitment. The impairment type cycles through the four categories so that
    every subgroup of the fairness analysis has enough patients.

    Args:
        n (int): Number of patients.
        seed (int): Random seed (the cohort is fully reproducible).
        start_id (int): First patient identifier (keeps ids unique across splits).

    Returns:
        pd.DataFrame: One row per patient with demographic, anthropometric,
        neuromuscular and device parameters (SI units).
    """
    rng = np.random.RandomState(seed)
    rows = []
    for i in range(n):
        sex = "F" if i % 2 == 0 else "M"
        age_group = AGE_GROUPS[(i // 2) % 3]
        impairment = IMPAIRMENTS[(i // 6) % 4] if n >= 24 else IMPAIRMENTS[rng.randint(4)]
        age = {"young": rng.uniform(20, 40), "middle": rng.uniform(40, 65),
               "older": rng.uniform(65, 85)}[age_group]
        severity = 0.0 if impairment == "none" else rng.uniform(0.2, 1.0)

        # ---- anthropometrics (stature and BMI distributions by sex) --------
        height = rng.normal(1.75, 0.07) if sex == "M" else rng.normal(1.62, 0.065)
        height -= 0.02 if age_group == "older" else 0.0
        height = float(np.clip(height, 1.45, 1.95))
        bmi = float(np.clip(rng.normal(26.0, 4.0), 18.5, 40.0))
        mass = bmi * height ** 2
        m = 0.971 * mass                     # body above the ankles (feet excluded)
        h = 0.536 * height                   # ankle-to-COM distance
        foot = 0.152 * height                # foot length (Winter's anthropometry)
        x_heel, x_toe = -0.22 * foot, 0.78 * foot   # foot edges relative to the ankle
        x_ref = float(np.clip(rng.normal(0.035, 0.010), 0.015, 0.06))  # quiet-stance lean
        mgh = m * G * h

        # ---- neuromuscular control ------------------------------------------
        delay = rng.uniform(0.12, 0.16) + max(0.0, age - 40) * 0.0008
        kp_total = rng.uniform(1.30, 1.55)   # total stiffness / mgh (Peterka, 2002)
        kd_total = rng.uniform(0.20, 0.28)   # total damping / mgh (s)
        noise_sens = rng.uniform(0.0015, 0.0025) * (1.0 + max(0.0, age - 40) / 60.0)
        strength = (1.0 if sex == "M" else 0.80) * {"young": 1.0, "middle": 0.90,
                                                    "older": 0.75}[age_group]
        if impairment == "sensory":          # e.g. peripheral neuropathy / vestibular loss
            noise_sens *= 1.0 + 3.0 * severity
            delay += 0.03 * severity
        elif impairment == "delay":          # e.g. central slowing (Parkinson's, MS)
            delay += 0.04 + 0.07 * severity
            kd_total += 0.03 * severity
        elif impairment == "weakness":       # e.g. sarcopenia, post-stroke weakness
            strength *= 1.0 - 0.55 * severity
            kp_total -= 0.10 * severity
        pf_max = 2.1 * mass * strength       # plantarflexion strength (N m)
        df_max = 0.25 * pf_max               # dorsiflexion strength (N m)

        rows.append(dict(
            pid=start_id + i, sex=sex, age=round(age, 1), age_group=age_group,
            impairment=impairment, severity=round(severity, 3),
            device="consumer" if rng.rand() < 0.5 else "clinic",
            height=height, mass=mass, bmi=bmi, m=m, h=h, J=J_FACTOR * m * h ** 2,
            foot=foot, x_heel=x_heel, x_toe=x_toe, x_ref=x_ref, mgh=mgh,
            delay=min(delay, MAX_DELAY_S - 0.02), kp_total=kp_total, kd_total=kd_total,
            k_int=0.70, b_int=0.03, noise_sens=noise_sens, noise_motor=0.004,
            pf_max=pf_max, df_max=df_max,
            enc_offset_sd=0.025,             # encoder zero vs gravity vertical (rad)
        ))
    return pd.DataFrame(rows)


def mass_tertile(df: pd.DataFrame, edges: Optional[Tuple[float, float]] = None) -> pd.Series:
    """Label patients by body-mass tertile (light / medium / heavy).

    Args:
        df (pd.DataFrame): Cohort table.
        edges (Optional[Tuple[float, float]]): Tertile edges (kg); computed from
            ``df`` when omitted.

    Returns:
        pd.Series: ``"light"``, ``"medium"`` or ``"heavy"`` per patient.
    """
    if edges is None:
        edges = tuple(np.quantile(df["mass"], [1 / 3, 2 / 3]))
    return pd.cut(df["mass"], [-np.inf, edges[0], edges[1], np.inf],
                  labels=["light", "medium", "heavy"]).astype(str)


# --------------------------------------------------------------------------- #
# Perturbation protocol (perturbation-based balance training)
# --------------------------------------------------------------------------- #
@dataclass
class Perturbation:
    """One support-surface translation.

    Attributes:
        onset (float): Start time (s).
        duration (float): Duration of the biphasic acceleration pulse (s).
        amplitude (float): Peak platform acceleration (m/s^2), signed.
            Positive = platform accelerates forward = body sways BACKWARD.
    """

    onset: float
    duration: float
    amplitude: float


def make_schedule(rng: np.random.RandomState, difficulty: str) -> list:
    """Draw the perturbations of one 15 s trial.

    Onsets are separated by 2.5-4.0 s (time to recover); direction is random;
    the amplitude range depends on the trial difficulty.

    Args:
        rng (np.random.RandomState): Random generator of the trial.
        difficulty (str): ``"low"``, ``"medium"`` or ``"high"``.

    Returns:
        list: ``Perturbation`` objects sorted by onset.
    """
    lo, hi = DIFFICULTY[difficulty]
    out, t = [], FIRST_PERT_S + rng.uniform(0.0, 1.0)
    while t < TRIAL_S - 1.5:
        # Body sways forward when the platform accelerates backward (amp < 0).
        # The forward stability margin (toes) is ~2x the backward one (heel), so
        # the protocol applies forward-sway pulses more often and 30 % larger,
        # making both directions challenging (intensity tailored as in PBT).
        forward = rng.rand() < 0.65
        amp = rng.uniform(lo, hi) * (-1.3 if forward else 1.0)
        out.append(Perturbation(onset=t, duration=rng.uniform(0.25, 0.50), amplitude=amp))
        t += rng.uniform(2.5, 4.0)
    return out


def platform_acceleration(schedule: list, n_steps: int) -> np.ndarray:
    """Sample the platform acceleration of a schedule at 200 Hz.

    Each pulse is one sine period (accelerate, then decelerate), so the platform
    ends at rest: a ``T``-long translation with zero net velocity change.

    Args:
        schedule (list): ``Perturbation`` objects.
        n_steps (int): Number of 200 Hz samples.

    Returns:
        np.ndarray: Acceleration (m/s^2), shape ``(n_steps,)``.
    """
    t = np.arange(n_steps) * DT
    a = np.zeros(n_steps)
    for p in schedule:
        mask = (t >= p.onset) & (t < p.onset + p.duration)
        a[mask] += p.amplitude * np.sin(2 * np.pi * (t[mask] - p.onset) / p.duration)
    return a


# --------------------------------------------------------------------------- #
# Vectorised simulator (N patients / trials in parallel)
# --------------------------------------------------------------------------- #
class VecBalanceSim:
    """Batch simulator of N standing patients wearing an ankle exoskeleton.

    All patients advance in lock-step (NumPy vector operations), which makes
    data generation and RL training fast on a CPU. A patient whose trial ended
    (fall or time limit) is frozen until ``reset`` is called again.

    Args:
        patients (pd.DataFrame): One row per simulated patient (``sample_cohort``).
        seed (int): Seed of the noise processes and perturbation schedules.
        difficulty (Optional[np.ndarray]): Difficulty per patient (strings);
            drawn uniformly when omitted.
        pert_accel (Optional[np.ndarray]): Externally supplied platform
            acceleration, shape ``(N, n_steps)`` (used by the adversarial agent).
        trial_s (float): Trial duration (s).
    """

    def __init__(self, patients: pd.DataFrame, seed: int = 0,
                 difficulty: Optional[np.ndarray] = None,
                 pert_accel: Optional[np.ndarray] = None, trial_s: float = TRIAL_S) -> None:
        self.p = {c: patients[c].to_numpy() for c in patients.columns}
        self.n = len(patients)
        self.rng = np.random.RandomState(seed)
        self.trial_s = trial_s
        self.n_raw = int(round(trial_s / DT))
        self.difficulty = difficulty
        self.external_accel = pert_accel
        self.buf_len = int(round(MAX_DELAY_S / DT)) + 2
        self.delay_steps = np.round(self.p["delay"] / DT).astype(int)
        self.reset()

    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        """Start a new trial for every patient (new noise and perturbations).

        Returns:
            None
        """
        n, rng, p = self.n, self.rng, self.p
        self.k = 0                                     # 200 Hz sample index
        # quiet stance at the patient's preferred lean (COM in front of the ankle)
        self.theta = np.arcsin(p["x_ref"] / p["h"]) + rng.normal(0, 0.002, n)
        self.omega = np.zeros(n)
        self.tau_m = p["m"] * G * p["x_ref"]           # muscle torque state (holds the lean)
        self.tau_e = np.zeros(n)                       # exoskeleton torque state
        self.buf_th = np.repeat(self.theta[:, None], self.buf_len, axis=1)
        self.buf_om = np.zeros((n, self.buf_len))
        self.sens_noise = np.zeros(n)                  # coloured sensory noise (OU)
        self.motor_noise = np.zeros(n)
        self.alive = np.ones(n, dtype=bool)
        self.fell = np.zeros(n, dtype=bool)
        self.fall_side = np.zeros(n, dtype=int)        # +1 forward, -1 backward
        self.fall_time = np.full(n, np.nan)
        self.x_cop = p["x_ref"].copy()
        self.alpha = np.zeros(n)
        # ---- exoskeleton IMU / insole sensor errors (per trial) -------------
        consumer = p["device"] == "consumer"
        self.gyro_sd = np.where(consumer, 0.03, 0.01)
        self.enc_sd = np.where(consumer, 0.003, 0.001)
        self.cop_sd = np.where(consumer, 0.008, 0.003)
        self.drop_rate = np.where(consumer, 0.30, 0.08)          # dropouts per second
        self.gyro_bias = rng.normal(0, 0.01, n)
        self.enc_offset = rng.normal(0, p["enc_offset_sd"])
        self.drop_left = np.zeros(n, dtype=int)
        # ---- perturbations ---------------------------------------------------
        if self.external_accel is not None:
            self.accel = np.asarray(self.external_accel, dtype=float)
            self.schedules = [[] for _ in range(n)]
        else:
            diffs = (self.difficulty if self.difficulty is not None
                     else rng.choice(list(DIFFICULTY), size=n))
            self.schedules = [make_schedule(rng, str(d)) for d in diffs]
            self.accel = np.stack([platform_acceleration(s, self.n_raw) for s in self.schedules])

    # ------------------------------------------------------------------ #
    def _substep(self, exo_cmd: np.ndarray) -> Dict[str, np.ndarray]:
        """Advance the physics by one 5 ms step and sample the raw sensors.

        Args:
            exo_cmd (np.ndarray): Exoskeleton torque command (N m), shape ``(N,)``.

        Returns:
            Dict[str, np.ndarray]: Raw sensor samples (ankle-joint encoder
            angle, shank gyroscope rate, insole COP and its validity flag).
        """
        p, rng, n = self.p, self.rng, self.n
        a = self.alive
        mgh, m, h = p["mgh"], p["m"], p["h"]
        th_ref = np.arcsin(p["x_ref"] / h)

        # ---- delayed, noisy sensory feedback (neural loop) -------------------
        self.sens_noise += DT / 0.1 * (-self.sens_noise) + p["noise_sens"] * np.sqrt(2 * DT / 0.1) * rng.normal(size=n)
        idx = self.k % self.buf_len
        self.buf_th[:, idx] = self.theta + self.sens_noise
        self.buf_om[:, idx] = self.omega
        d_idx = (self.k - self.delay_steps) % self.buf_len
        th_d = self.buf_th[np.arange(n), d_idx]
        om_d = self.buf_om[np.arange(n), d_idx]

        # ---- human ankle torque: delayed PD + intrinsic stiffness ------------
        kp_n = (p["kp_total"] - p["k_int"]) * mgh
        kd_n = (p["kd_total"] - p["b_int"]) * mgh
        self.motor_noise += DT / 0.05 * (-self.motor_noise) + p["noise_motor"] * mgh * np.sqrt(2 * DT / 0.05) * rng.normal(size=n)
        neural = m * G * p["x_ref"] + kp_n * (th_d - th_ref) + kd_n * om_d + self.motor_noise
        self.tau_m += DT / MUSCLE_LAG * (neural - self.tau_m)
        intrinsic = p["k_int"] * mgh * (self.theta - th_ref) + p["b_int"] * mgh * self.omega
        tau_h = np.clip(self.tau_m + intrinsic, -p["df_max"], p["pf_max"])

        # ---- exoskeleton torque (saturated, first-order actuator) ------------
        cmd = np.clip(exo_cmd, -EXO_MAX, EXO_MAX)
        self.tau_e += DT / EXO_LAG * (cmd - self.tau_e)

        # ---- COP constraint: total ankle torque limited by the feet ----------
        tau_a = np.clip(tau_h + self.tau_e, m * G * p["x_heel"], m * G * p["x_toe"])
        self.x_cop = tau_a / (m * G)

        # ---- pendulum dynamics (semi-implicit Euler) --------------------------
        acc = self.accel[:, min(self.k, self.accel.shape[1] - 1)]
        tau_pert = -m * h * acc * np.cos(self.theta)
        alpha = (mgh * np.sin(self.theta) - tau_a + tau_pert) / p["J"]
        self.omega = np.where(a, self.omega + alpha * DT, self.omega)
        self.theta = np.where(a, self.theta + self.omega * DT, self.theta)
        self.alpha = alpha

        # ---- fall detection: COM projection outside the foot -----------------
        x_com = h * np.sin(self.theta)
        fwd, bwd = x_com > p["x_toe"], x_com < p["x_heel"]
        new_fall = a & (fwd | bwd)
        self.fall_side = np.where(new_fall, np.where(fwd, 1, -1), self.fall_side)
        self.fall_time = np.where(new_fall, (self.k + 1) * DT, self.fall_time)
        self.fell |= new_fall
        self.alive = a & ~new_fall
        self.k += 1

        # ---- raw exoskeleton sensors ------------------------------------------
        self.gyro_bias += 0.0002 * np.sqrt(DT) * rng.normal(size=n)
        gyro = self.omega + self.gyro_bias + self.gyro_sd * rng.normal(size=n)
        # accelerometer tilt: true tilt + mounting offset + linear-acceleration artefact
        # ankle-joint encoder of the exoskeleton: sway angle relative to the foot
        # (feet flat on the platform) + unknown zero offset (strap / shank shape)
        # + quantisation + cuff compliance under the assist torque
        enc = (self.theta + self.enc_offset + self.tau_e / 8000.0
               + self.enc_sd * rng.normal(size=n))
        enc = np.round(enc / 0.0005) * 0.0005
        start = rng.rand(n) < self.drop_rate * DT
        self.drop_left = np.where((self.drop_left == 0) & start,
                                  rng.randint(20, 60, size=n), np.maximum(self.drop_left - 1, 0))
        valid = self.drop_left == 0
        cop = np.where(valid, self.x_cop + self.cop_sd * rng.normal(size=n), 0.0)
        return {"enc": enc, "gyro": gyro, "cop": cop, "cop_valid": valid}

    # ------------------------------------------------------------------ #
    def step(self, exo_cmd: np.ndarray) -> Dict[str, np.ndarray]:
        """Advance one 20 ms control period (4 physics steps).

        Args:
            exo_cmd (np.ndarray): Torque command held during the period (N m).

        Returns:
            Dict[str, np.ndarray]: Raw sensor samples stacked over the 4
            sub-steps (``(N, 4)`` each) plus the true state at the end of the
            period (``theta``, ``omega``, ``x_cop``, ``tau_e``) and the flags
            ``alive`` / ``new_fall``.
        """
        was_alive = self.alive.copy()
        cmd = np.where(was_alive, exo_cmd, 0.0)
        raw = [self._substep(cmd) for _ in range(SUBSTEPS)]
        out = {k: np.stack([r[k] for r in raw], axis=1) for k in raw[0]}
        out.update(theta=self.theta.copy(), omega=self.omega.copy(), x_cop=self.x_cop.copy(),
                   tau_e=self.tau_e.copy(), alive=self.alive.copy(),
                   new_fall=was_alive & ~self.alive, accel=self.accel[:, min(self.k, self.accel.shape[1] - 1)])
        return out

    @property
    def time(self) -> float:
        """Elapsed trial time (s)."""
        return self.k * DT

    @property
    def done(self) -> bool:
        """True when every patient fell or reached the end of the trial."""
        return (not self.alive.any()) or self.k >= self.n_raw


# --------------------------------------------------------------------------- #
# Helpers shared by controllers and preprocessing
# --------------------------------------------------------------------------- #
def cartpole_omega0() -> float:
    """Natural frequency of the linearised CartPole pole (rad/s).

    ``theta_ddot ~ g theta / (l (4/3 - m_p / M))`` with the constants of
    ``src/w3/env.py`` (l = 0.5 m, m_p = 0.1 kg, M = 1.1 kg) gives ~3.97 rad/s.

    Returns:
        float: Natural frequency.
    """
    from w3.env import GRAVITY, HALF_POLE_LENGTH, MASS_POLE, TOTAL_MASS
    return math.sqrt(GRAVITY / (HALF_POLE_LENGTH * (4.0 / 3.0 - MASS_POLE / TOTAL_MASS)))


def patient_omega0(h: np.ndarray) -> np.ndarray:
    """Natural frequency of the patient's body pendulum, sqrt(m g h / J) (rad/s).

    Args:
        h (np.ndarray): Ankle-to-COM distance (m).

    Returns:
        np.ndarray: Natural frequency per patient.
    """
    return np.sqrt(G / (J_FACTOR * h))


def calibration_table(n: int = 240, trials: int = 3, seed: int = 0) -> pd.DataFrame:
    """Fall rate of the unassisted cohort by impairment and difficulty.

    Used to check that the virtual patients behave plausibly: healthy patients
    rarely fall, impaired patients fall more, and harder trials cause more falls.

    Args:
        n (int): Patients simulated.
        trials (int): Trials per patient and difficulty.
        seed (int): Seed.

    Returns:
        pd.DataFrame: Fall rate per (impairment, difficulty).
    """
    cohort = sample_cohort(n, seed=seed)
    rows = []
    for diff in DIFFICULTY:
        for tr in range(trials):
            sim = VecBalanceSim(cohort, seed=seed * 100 + tr, difficulty=np.array([diff] * n))
            sway = []
            while not sim.done:
                o = sim.step(np.zeros(n))
                if sim.time < FIRST_PERT_S:
                    sway.append(np.degrees(o["theta"]))
            sw = np.std(np.array(sway), axis=0)
            for i in range(n):
                rows.append(dict(impairment=cohort.impairment[i], difficulty=diff,
                                 fell=bool(sim.fell[i]), side=int(sim.fall_side[i]), sway_deg=sw[i]))
    df = pd.DataFrame(rows)
    return df.groupby(["impairment", "difficulty"]).agg(
        fall_rate=("fell", "mean"), backward=("side", lambda s: np.mean(s == -1)),
        quiet_sway_deg=("sway_deg", "mean")).unstack()


if __name__ == "__main__":
    pd.set_option("display.width", 160)
    print(calibration_table())
