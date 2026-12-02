"""
Rule-based agents (Workshop 1 baselines) for the three roles.

Machine Learning - Final Project (Team 5: Multi-Agent Game Playing)

The brief asks for "W1 rule-based heuristic agents (minimax, greedy strategies)" as baselines.
Every heuristic reads only the *reported* (noisy) readings, like the learners.

Balancers
    * ``PDBalancer``      - Workshop 3's PD rule, push towards sign(theta + c theta_dot) plus a
                            weak cart-centring term.
    * ``MinimaxBalancer`` - depth-limited minimax look-ahead: for each own action, the worst
                            outcome over the pusher's strongest constant push (+/- peak) over
                            ``horizon`` steps under the model; choose the action whose worst
                            case is safest.
Pushers
    * ``RandomPusher``  - launches a random shape in a random direction with a fixed
                          probability per decision (spreads the budget over the episode).
    * ``GreedyPusher``  - energy injection: when the pole moves away from vertical fast, push in
                          the direction of its motion with the largest-impulse shape.
    * ``MinimaxPusher`` - one-ply look-ahead against a modelled opponent: simulate every
                          (shape, direction) for 0.64 s with the PD balancer as the model of the
                          team and launch the one that brings the pole closest to the limit when
                          it gets close enough, or when the pusher is behind its budget schedule
                          (budget pacing: without it a good team never offers an opening and the
                          budget is never used).
Guardians
    * ``FixedGuardian``     - never (0) or always (1) assist.
    * ``ThresholdGuardian`` - assist when the extrapolated angle |theta + theta_dot / omega_0|
                              (the XcoM idea of W6) exceeds a fraction of the limit.
    * ``RiskGuardian``      - assist when a supervised fall-risk model fires: the W1 logistic
                              regression (W1 features) or the W2 LSTM (16-step window).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from environment.physics import (GRAVITY, THETA_LIMIT, X_LIMIT, PoleParams,  # noqa: E402
                                 is_failure, step_dynamics)
from w1.dataset import ROOT_DIR  # noqa: E402

OMEGA0 = float(np.sqrt(GRAVITY / (0.5 * 4.0 / 3.0)))     # natural frequency of the pole (rad/s)
W1_RISK = ROOT_DIR / "checkpoints" / "final" / "w1_risk_logreg.joblib"


# --------------------------------------------------------------------------- #
# Balancers
# --------------------------------------------------------------------------- #
class PDBalancer:
    """PD rule of Workshop 3 with cart centring: right if theta + c theta_dot + kx x + kv x_dot > 0.

    Args:
        c (float): Angular-rate gain (W3: 0.5).
        kx (float): Cart-position gain.
        kv (float): Cart-velocity gain.
    """

    role = "balancer"

    def __init__(self, c: float = 0.5, kx: float = 0.01, kv: float = 0.05, name: str = "PD") -> None:
        self.c, self.kx, self.kv, self.name = c, kx, kv, name

    def act(self, P, env, idx, j: int = 0, eps: float = 0.0) -> np.ndarray:
        o = P["obs"][idx]
        u = o[:, 2] + self.c * o[:, 3] + self.kx * o[:, 0] + self.kv * o[:, 1]
        return (u > 0).astype(int)


class MinimaxBalancer:
    """Depth-limited minimax over a worst-case constant push (model-based look-ahead).

    Args:
        horizon (int): Look-ahead steps after the first action (PD rule afterwards).
        push_peak (float): Push the model assumes for the adversary (N).
    """

    role = "balancer"

    def __init__(self, horizon: int = 10, push_peak: float = 0.8, name: str = "Minimax") -> None:
        self.h, self.peak, self.name = horizon, push_peak, name
        self.pd = PDBalancer()

    def act(self, P, env, idx, j: int = 0, eps: float = 0.0) -> np.ndarray:
        S0 = P["obs"][idx].astype(np.float64)
        p = env.cfg.pole if env is not None else PoleParams()
        worst = np.zeros((len(idx), 2))
        for a in (0, 1):
            vals = []
            for push in (-self.peak, self.peak):                     # adversary's choices
                S = step_dynamics(S0, np.full(len(S0), (2 * a - 1) * p.force_mag), np.full(len(S0), push),
                                  np.zeros(len(S0)), p)
                risk = np.abs(S[:, 2]) / THETA_LIMIT
                for _ in range(self.h):
                    u = S[:, 2] + 0.5 * S[:, 3] + 0.01 * S[:, 0] + 0.05 * S[:, 1]
                    S = step_dynamics(S, np.where(u > 0, p.force_mag, -p.force_mag), np.full(len(S), push),
                                      np.zeros(len(S)), p)
                    risk = np.maximum(risk, np.abs(S[:, 2]) / THETA_LIMIT + 0.3 * np.abs(S[:, 0]) / X_LIMIT)
                vals.append(risk)
            worst[:, a] = np.maximum(*vals)                          # max over the adversary
        return worst.argmin(axis=1)                                  # min over own actions


# --------------------------------------------------------------------------- #
# Pushers
# --------------------------------------------------------------------------- #
class RandomPusher:
    """Random launches (probability ``p`` per decision), random shape and direction.

    Args:
        p (float): Launch probability per decision (each decision lasts >= 0.1 s).
        seed (int): Seed.
    """

    role = "pusher"

    def __init__(self, p: float = 0.06, seed: int = 0, name: str = "Random") -> None:
        self.p, self.rng, self.name = p, np.random.RandomState(seed), name

    def act(self, P, env, idx, j: int = 0, eps: float = 0.0) -> np.ndarray:
        n = len(idx)
        launch = self.rng.rand(n) < self.p
        return np.where(launch, 1 + self.rng.randint(0, env.n_actions_pusher - 1, n), 0)


class GreedyPusher:
    """Energy injection: push along theta_dot when the pole moves away from vertical fast.

    Args:
        rate (float): |theta_dot| threshold (rad/s).
    """

    role = "pusher"

    def __init__(self, rate: float = 0.15, name: str = "Greedy") -> None:
        self.rate, self.name = rate, name

    def act(self, P, env, idx, j: int = 0, eps: float = 0.0) -> np.ndarray:
        o = P["obs"][idx]
        k = int(np.argmax(np.abs(env.waves).sum(axis=1)))            # most energetic shape
        away = (np.sign(o[:, 2]) == np.sign(o[:, 3])) & (np.abs(o[:, 3]) > self.rate)
        right = o[:, 3] > 0
        return np.where(away, np.where(right, 1 + 2 * k, 2 + 2 * k), 0)


class MinimaxPusher:
    """Model-based look-ahead pusher against a PD model of the team, with budget pacing.

    Args:
        threshold (float): Launch at once if the predicted peak |theta| / limit exceeds it.
        pace (bool): Also launch the best candidate whenever the share of the budget already
            used lags the share of the episode already played (pushes spread over the game).
    """

    role = "pusher"

    def __init__(self, threshold: float = 0.6, pace: bool = True, name: str = "Minimax") -> None:
        self.thr, self.pace, self.name = threshold, pace, name

    def act(self, P, env, idx, j: int = 0, eps: float = 0.0) -> np.ndarray:
        n = len(idx)
        if n == 0:
            return np.zeros(0, dtype=int)
        S0 = P["obs"][idx].astype(np.float64)
        p, peak = env.cfg.pole, env.cfg.push_peak
        A = env.n_actions_pusher
        # all (game, candidate) pairs are simulated at once: row = game * (A - 1) + candidate
        cand = np.arange(1, A)
        k = (cand - 1) // 2
        sgn = np.where((cand - 1) % 2 == 0, 1.0, -1.0)
        S = np.repeat(S0, len(cand), axis=0)
        forces = np.tile(sgn[:, None] * peak * env.waves[k], (n, 1))      # (n * (A-1), L)
        risk = np.zeros(len(S))
        zeros = np.zeros(len(S))
        for t in range(env.L):
            u = S[:, 2] + 0.5 * S[:, 3] + 0.01 * S[:, 0] + 0.05 * S[:, 1]
            S = step_dynamics(S, np.where(u > 0, p.force_mag, -p.force_mag), forces[:, t], zeros, p)
            risk = np.maximum(risk, np.abs(S[:, 2]) / THETA_LIMIT + 0.5 * (np.abs(S[:, 0]) > 2.4))
        best = risk.reshape(n, len(cand))
        a_best = 1 + best.argmax(axis=1)
        launch = best.max(axis=1) > self.thr
        if self.pace:
            b0 = max(int(env.budget0[j]), 1)
            used = 1.0 - env.budget[idx, j] / b0
            played = env.t[idx] / max(env.cfg.max_steps - env.L, 1)
            launch |= used < played
        return np.where(launch, a_best, 0)


# --------------------------------------------------------------------------- #
# Guardians
# --------------------------------------------------------------------------- #
class FixedGuardian:
    """Never (0) or always (1) assist."""

    role = "guardian"

    def __init__(self, value: int, name: str = "") -> None:
        self.value, self.name = value, name or ("Always" if value else "Never")

    def act(self, P, env, idx, j: int = 0, eps: float = 0.0) -> np.ndarray:
        return np.full(len(idx), self.value, dtype=int)


class ThresholdGuardian:
    """Assist when |theta + theta_dot / omega_0| > thr * theta_limit (extrapolated-COM rule).

    Args:
        thr (float): Fraction of the angle limit.
    """

    role = "guardian"

    def __init__(self, thr: float = 0.5, name: str = "XcoM rule") -> None:
        self.thr, self.name = thr, name

    def act(self, P, env, idx, j: int = 0, eps: float = 0.0) -> np.ndarray:
        o = P["obs"][idx]
        return (np.abs(o[:, 2] + o[:, 3] / OMEGA0) > self.thr * THETA_LIMIT).astype(int)


def fit_w1_risk_model():
    """Fit (once) the Workshop 1 logistic regression on the W1 training episodes.

    Returns:
        tuple: (scaler, model), cached in ``checkpoints/final/w1_risk_logreg.joblib``.
    """
    import joblib
    if W1_RISK.exists():
        return joblib.load(W1_RISK)
    from w1.baselines import get_models
    from w1.dataset import TARGET_COL, fit_scaler, get_or_create_splits, load_raw, subset
    from w1.features import build_features
    df = load_raw()
    tr = subset(df, get_or_create_splits(df)["train"])
    X, y = build_features(tr), tr[TARGET_COL]
    scaler = fit_scaler(X)
    model = get_models()["Logistic Regression"].fit(scaler.transform(X), y)
    W1_RISK.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump((scaler, model), W1_RISK)
    return scaler, model


class RiskGuardian:
    """Assist when a supervised fall-risk model fires (W1 logistic regression or W2 LSTM).

    Args:
        source (str): ``w1`` or ``w2``.
        thr (float): Probability threshold.
    """

    role = "guardian"

    def __init__(self, source: str = "w2", thr: float = 0.5, name: str = "") -> None:
        self.source, self.thr = source, thr
        self.name = name or f"{source.upper()} risk"
        if source == "w1":
            self.scaler, self.model = fit_w1_risk_model()

    def act(self, P, env, idx, j: int = 0, eps: float = 0.0) -> np.ndarray:
        if self.source == "w2":
            p = P["risk"][idx]
        else:
            p = self.model.predict_proba(self.scaler.transform(P["w1"][idx].astype(np.float64)))[:, 1]
        return (p > self.thr).astype(int)


def heuristic_pool() -> Dict[str, Dict[str, object]]:
    """All baselines by role (names used in the tables).

    Returns:
        Dict[str, Dict[str, object]]: role -> name -> policy.
    """
    return {
        "balancer": {"PD": PDBalancer(), "Minimax": MinimaxBalancer()},
        "pusher": {"Random": RandomPusher(), "Greedy": GreedyPusher(), "Minimax": MinimaxPusher()},
        "guardian": {"Never": FixedGuardian(0), "Always": FixedGuardian(1), "XcoM rule": ThresholdGuardian(),
                     "W1 risk": RiskGuardian("w1"), "W2 risk": RiskGuardian("w2")},
    }
