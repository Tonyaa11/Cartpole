"""
Push-and-Balance: the 3-role multi-agent CartPole game of the final project.

Machine Learning - Final Project (Team 5: Multi-Agent Game Playing)

Roles (all learn with deep RL, see ``src/agents``)
--------------------------------------------------
* **Balancer** (team "care") - pushes the cart left or right every 20 ms (CartPole action
  space; initialised from the Workshop 3 DQN).
* **Guardian** (team "care") - watches the last 16 readings through the W2 LSTM and the W4 VAE
  and decides every step whether to switch on the **assist**: a saturated spring-damper torque
  on the pole, ``clip(-(k_p theta + k_d theta_dot), +/- q_max)``, like a spotter's hand or the
  assist torque of the W6 exoskeleton. Assisting costs ``assist_cost`` per step.
* **Pusher** (adversary) - when idle it either waits 0.1 s or launches one push from its
  vocabulary (``codebook``: K shapes x 2 directions, 0.64 s each, peak ``push_peak`` N at the
  pole centre). It has ``push_budget`` launches per episode, so *when* it pushes matters.
  Several pushers can share the budget (scalability experiments).

Payoffs
-------
The game is **constant-sum in survival** between the two sides: every step the pole stays up
gives the team +1 and the pusher -1. Inside the team the assist cost creates a trade-off
(cooperative game with a private cost). Both sides also receive the potential-based shaping
of Workshop 3, with opposite signs, which keeps the game zero-sum and leaves the optimal
policies unchanged (Ng et al., 1999).

The environment is vectorised (``n`` games in lock-step) and does not reset automatically:
the training loop calls ``reset(mask)`` after it has stored the terminal transitions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, Optional

import numpy as np

from environment.physics import OBS_SCALE, PoleParams, danger_potential, is_failure, step_dynamics


@dataclass
class GameConfig:
    """Hyperparameters of the game (all documented in the report).

    Attributes:
        max_steps (int): Episode length (CartPole-v1: 500 steps = 10 s).
        push_peak (float): Peak push force at the pole centre (N).
        push_budget (int): Pushes per episode (shared by all pushers).
        wait_steps (int): Length of the pusher's "wait" option (steps).
        assist_kp (float): Stiffness of the assist torque (N m / rad).
        assist_kd (float): Damping of the assist torque (N m s / rad).
        assist_max (float): Saturation of the assist torque (N m); a push of peak ``push_peak``
            produces a torque of ``push_peak * 0.5`` N m about the pivot.
        assist_cost (float): Team cost per assisted step (survival reward is 1 per step).
        noise_frac (float): Sensor noise std as a fraction of the W3 observation scales.
        shaping (float): Strength of the W3 danger-potential shaping.
        gamma (float): Discount used in the shaping term.
        init_range (float): Initial state ~ U(-init_range, init_range) (CartPole-v1).
        codebook (str): Push vocabulary (``gan``, ``library``, ``pulse``).
        n_pushers (int): Number of pusher agents sharing the budget.
        pole (PoleParams): Physical parameters (distribution-shift tests change them).
    """
    max_steps: int = 500
    push_peak: float = 0.8
    push_budget: int = 6
    wait_steps: int = 5
    assist_kp: float = 2.0
    assist_kd: float = 0.3
    assist_max: float = 0.3
    assist_cost: float = 0.3
    noise_frac: float = 0.005
    shaping: float = 1.0
    gamma: float = 0.99
    init_range: float = 0.05
    codebook: str = "gan"
    n_pushers: int = 1
    pole: PoleParams = field(default_factory=PoleParams)

    def to_dict(self) -> dict:
        """Plain dictionary (for JSON logs)."""
        return asdict(self)


class PushBalanceEnv:
    """N parallel Push-and-Balance games.

    Args:
        n (int): Number of parallel games.
        cfg (GameConfig): Game parameters.
        waves (np.ndarray): Push vocabulary ``(K, 32)`` (peak 1).
        seed (int): Seed of initial states and sensor noise.
    """

    def __init__(self, n: int, cfg: GameConfig, waves: np.ndarray, seed: int = 0) -> None:
        self.n, self.cfg, self.waves = n, cfg, np.asarray(waves, dtype=np.float32)
        self.K, self.L = self.waves.shape
        self.n_actions_pusher = 1 + 2 * self.K
        self.rng = np.random.RandomState(seed)
        P = cfg.n_pushers
        self.budget0 = np.full(P, cfg.push_budget // P)
        self.budget0[: cfg.push_budget % P] += 1
        self.S = np.zeros((n, 4))
        self.t = np.zeros(n, dtype=int)
        self.budget = np.zeros((n, P), dtype=int)
        self.busy = np.zeros((n, P), dtype=int)          # steps left in the current option
        self.wave = np.full((n, P), -1, dtype=int)       # active push shape (-1 = none)
        self.sign = np.zeros((n, P))
        self.pos = np.zeros((n, P), dtype=int)
        self.assist_prev = np.zeros(n, dtype=int)
        self.reset(np.ones(n, dtype=bool))

    # ------------------------------------------------------------------ #
    def observe(self) -> np.ndarray:
        """Noisy sensor readings of the current states.

        Returns:
            np.ndarray: ``(n, 4)`` reported (x, x_dot, theta, theta_dot).
        """
        noise = self.rng.normal(0.0, 1.0, self.S.shape) * (self.cfg.noise_frac * OBS_SCALE)
        return (self.S + noise).astype(np.float32)

    def reset(self, mask: np.ndarray) -> np.ndarray:
        """Start new episodes where ``mask`` is True.

        Args:
            mask (np.ndarray): Boolean ``(n,)``.

        Returns:
            np.ndarray: Indices of the reset games.
        """
        idx = np.nonzero(mask)[0]
        r = self.cfg.init_range
        self.S[idx] = self.rng.uniform(-r, r, (len(idx), 4))
        self.t[idx] = 0
        self.budget[idx] = self.budget0
        self.busy[idx] = 0
        self.wave[idx] = -1
        self.sign[idx] = 0.0
        self.pos[idx] = 0
        self.assist_prev[idx] = 0
        return idx

    # ------------------------------------------------------------------ #
    def pusher_decides(self) -> np.ndarray:
        """Which pushers take a decision now (idle and with budget left).

        Returns:
            np.ndarray: Boolean ``(n, P)``.
        """
        return (self.busy == 0) & (self.budget > 0)

    def pusher_features(self, j: int) -> np.ndarray:
        """Game-specific part of pusher ``j``'s observation.

        Args:
            j (int): Pusher index.

        Returns:
            np.ndarray: ``(n, 3)`` = remaining budget fraction, time fraction, assist flag.
        """
        return np.stack([self.budget[:, j] / max(self.budget0[j], 1),
                         self.t / self.cfg.max_steps,
                         self.assist_prev.astype(float)], axis=1).astype(np.float32)

    def step(self, a_bal: np.ndarray, a_guard: np.ndarray, a_push: np.ndarray) -> Dict[str, np.ndarray]:
        """Advance every game by one 20 ms step.

        Args:
            a_bal (np.ndarray): Balancer actions (0 = left, 1 = right), ``(n,)``.
            a_guard (np.ndarray): Guardian actions (0 = standby, 1 = assist), ``(n,)``.
            a_push (np.ndarray): Pusher actions ``(n, P)``; read only where
                :meth:`pusher_decides` is True. 0 = wait, ``1 + 2k`` = shape k to the right,
                ``2 + 2k`` = shape k to the left.

        Returns:
            Dict[str, np.ndarray]: ``r_team``, ``r_push`` (per pusher, ``(n, P)``), ``fell``,
            ``trunc``, ``f_push`` (push force applied), ``assist``, ``launched`` ``(n, P)``.
        """
        cfg, n = self.cfg, self.n
        P = cfg.n_pushers
        decide = self.pusher_decides()
        a_push = np.asarray(a_push).reshape(n, P)
        launched = decide & (a_push > 0)
        waits = decide & (a_push == 0)
        k = (a_push - 1) // 2
        self.wave = np.where(launched, k, self.wave)
        self.sign = np.where(launched, np.where((a_push - 1) % 2 == 0, 1.0, -1.0), self.sign)
        self.pos = np.where(launched, 0, self.pos)
        self.busy = np.where(launched, self.L, np.where(waits, cfg.wait_steps, self.busy))
        self.budget = self.budget - launched.astype(int)
        # a pusher without budget stays idle until the end of the episode
        # ---- forces -------------------------------------------------------
        active = self.wave >= 0
        w = np.where(active, self.waves[np.clip(self.wave, 0, None), np.clip(self.pos, 0, self.L - 1)], 0.0)
        f_push = (cfg.push_peak * self.sign * w).sum(axis=1)
        f_cart = np.where(np.asarray(a_bal) == 1, cfg.pole.force_mag, -cfg.pole.force_mag)
        assist = np.asarray(a_guard).astype(int)
        q_assist = np.clip(-(cfg.assist_kp * self.S[:, 2] + cfg.assist_kd * self.S[:, 3]),
                           -cfg.assist_max, cfg.assist_max) * assist
        # ---- physics ------------------------------------------------------
        phi0 = danger_potential(self.S, cfg.shaping)
        self.S = step_dynamics(self.S, f_cart, f_push, q_assist, cfg.pole)
        self.t += 1
        fell = is_failure(self.S)
        trunc = (self.t >= cfg.max_steps) & ~fell
        phi1 = np.where(fell, 0.0, danger_potential(self.S, cfg.shaping))
        shaped = cfg.gamma * phi1 - phi0
        alive = (~fell).astype(float)
        r_team = alive - cfg.assist_cost * assist + shaped
        r_push = np.repeat((-alive - shaped)[:, None], P, axis=1)
        # ---- advance the pushers' options ----------------------------------
        self.pos = np.where(active, self.pos + 1, self.pos)
        self.busy = np.maximum(self.busy - 1, 0)
        done_wave = active & (self.pos >= self.L)
        self.wave = np.where(done_wave, -1, self.wave)
        self.assist_prev = assist
        return {"r_team": r_team.astype(np.float32), "r_push": r_push.astype(np.float32),
                "fell": fell, "trunc": trunc, "f_push": f_push.astype(np.float32),
                "assist": assist, "launched": launched, "true_state": self.S.copy()}
