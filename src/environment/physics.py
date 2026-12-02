"""
Vectorised cart-pole physics with two extra inputs: a push on the pole and an assist torque.

Machine Learning - Final Project (Team 5: Multi-Agent Game Playing)

The cart-pole of Workshops 1-5 (Gymnasium CartPole-v1 constants, explicit Euler, 20 ms) is
extended with the two physical channels through which the new agents act:

* the **pusher** applies a horizontal force ``F_p`` at the centre of mass of the pole
  (a "shove" of a spotter or of the environment);
* the **guardian** can switch on an **assist torque** ``Q_a`` on the pole (a saturated
  spring-damper ``clip(-(k_p theta + k_d theta_dot), +/- q_max)``, see ``push_balance.py``; the
  W6 exoskeleton's tuned controller is the pure-damping special case).

Derivation (Lagrange, generalised coordinates ``x`` and ``theta``). A horizontal force
``F_p`` at the pole centre ``(x + l sin(theta), l cos(theta))`` does the virtual work
``F_p dx + F_p l cos(theta) dtheta``, so the generalised forces are

    Q_x     = F_cart + F_p
    Q_theta = F_p l cos(theta) + Q_a

and the Gymnasium equations become

    temp      = (Q_x + m l theta_dot^2 sin(theta)) / M
    theta_acc = (g sin(theta) - cos(theta) temp + Q_theta / (m l)) / (l (4/3 - m cos^2(theta) / M))
    x_acc     = temp - m l theta_acc cos(theta) / M

With ``F_p = Q_a = 0`` they reduce exactly to Workshop 3's ``cartpole_dynamics``
(checked in ``scripts/integration_test.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GRAVITY = 9.8
TAU = 0.02                      # control period (s), as in CartPole-v1
THETA_LIMIT = 12 * 2 * np.pi / 360
X_LIMIT = 2.4
OBS_SCALE = np.array([X_LIMIT, 3.0, THETA_LIMIT, 3.5], dtype=np.float32)   # W3 Q-network scales


@dataclass
class PoleParams:
    """Physical parameters (defaults = Gymnasium CartPole-v1).

    Attributes:
        mass_cart (float): Cart mass (kg).
        mass_pole (float): Pole mass (kg).
        half_length (float): Half pole length (m).
        force_mag (float): Magnitude of the balancer's cart force (N).
    """
    mass_cart: float = 1.0
    mass_pole: float = 0.1
    half_length: float = 0.5
    force_mag: float = 10.0


def step_dynamics(S: np.ndarray, f_cart: np.ndarray, f_push: np.ndarray, q_assist: np.ndarray,
                  p: PoleParams) -> np.ndarray:
    """One explicit-Euler step of N cart-poles.

    Args:
        S (np.ndarray): States ``(N, 4)`` = (x, x_dot, theta, theta_dot).
        f_cart (np.ndarray): Cart force of the balancer (N), ``(N,)``.
        f_push (np.ndarray): Horizontal push at the pole centre (N), ``(N,)``.
        q_assist (np.ndarray): Assist torque on the pole (N m), ``(N,)``.
        p (PoleParams): Physical parameters.

    Returns:
        np.ndarray: Next states ``(N, 4)``.
    """
    x, x_dot, th, th_dot = S[:, 0], S[:, 1], S[:, 2], S[:, 3]
    c, s = np.cos(th), np.sin(th)
    m, l = p.mass_pole, p.half_length
    M = p.mass_cart + m
    ml = m * l
    temp = (f_cart + f_push + ml * th_dot ** 2 * s) / M
    q_theta = f_push * l * c + q_assist
    th_acc = (GRAVITY * s - c * temp + q_theta / ml) / (l * (4.0 / 3.0 - m * c ** 2 / M))
    x_acc = temp - ml * th_acc * c / M
    out = np.empty_like(S)
    out[:, 0] = x + TAU * x_dot
    out[:, 1] = x_dot + TAU * x_acc
    out[:, 2] = th + TAU * th_dot
    out[:, 3] = th_dot + TAU * th_acc
    return out


def is_failure(S: np.ndarray) -> np.ndarray:
    """Failure test of CartPole-v1 (|x| > 2.4 m or |theta| > 12 deg).

    Args:
        S (np.ndarray): States ``(N, 4)``.

    Returns:
        np.ndarray: Boolean ``(N,)``.
    """
    return (np.abs(S[:, 0]) > X_LIMIT) | (np.abs(S[:, 2]) > THETA_LIMIT)


def danger_potential(S: np.ndarray, scale: float) -> np.ndarray:
    """Potential Phi(s) of Workshop 3's reward shaping (0 upright and centred, -scale at a limit).

    Args:
        S (np.ndarray): States ``(N, 4)``.
        scale (float): Shaping strength.

    Returns:
        np.ndarray: ``(N,)`` potentials.
    """
    return -scale * 0.5 * ((S[:, 0] / X_LIMIT) ** 2 + (S[:, 2] / THETA_LIMIT) ** 2)
