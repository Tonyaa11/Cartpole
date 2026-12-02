"""
Game-theoretic analysis of the empirical meta-game (cross-play matrices).

Machine Learning - Final Project (Team 5: Multi-Agent Game Playing)

The trained snapshots define an *empirical game* (Wellman, 2006): rows are teams, columns are
pushers, entry ``A[i, j]`` is the team's expected payoff (survival rate) when team ``i`` meets
pusher ``j``. Because the game is constant-sum in survival, its Nash equilibria are the
max-min mixtures of a matrix game, found with one linear program per side (von Neumann's
minimax theorem). From them:

* **Nash mixture** - which snapshots an equilibrium population would use;
* **value** - the survival rate the team can guarantee against the pusher population;
* **exploitability of a snapshot** - how much worse than the value it does against its own
  best responder in the population (0 = unexploitable within the population);
* **relative population performance** (Balduzzi et al., 2019) - value of the Nash game
  between two populations (e.g. two generations or two training variants).
"""

from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.optimize import linprog


def solve_zero_sum(A: np.ndarray) -> Dict[str, np.ndarray]:
    """Max-min mixed strategies of the matrix game ``A`` (row player maximises).

    Args:
        A (np.ndarray): Payoff to the row player, ``(m, n)``.

    Returns:
        Dict[str, np.ndarray]: ``row`` (m,) and ``col`` (n,) equilibrium mixtures, ``value``.
    """
    m, n = A.shape
    # row player: max v s.t. A^T x >= v, sum x = 1, x >= 0   ->   min -v
    c = np.r_[np.zeros(m), -1.0]
    A_ub = np.c_[-A.T, np.ones(n)]
    res = linprog(c, A_ub=A_ub, b_ub=np.zeros(n), A_eq=np.r_[np.ones(m), 0.0][None, :], b_eq=[1.0],
                  bounds=[(0, None)] * m + [(None, None)], method="highs")
    x, v = res.x[:m], res.x[m]
    # column player: min w s.t. A y <= w
    c2 = np.r_[np.zeros(n), 1.0]
    A_ub2 = np.c_[A, -np.ones(m)]
    res2 = linprog(c2, A_ub=A_ub2, b_ub=np.zeros(m), A_eq=np.r_[np.ones(n), 0.0][None, :], b_eq=[1.0],
                   bounds=[(0, None)] * n + [(None, None)], method="highs")
    y = res2.x[:n]
    x, y = np.clip(x, 0, None), np.clip(y, 0, None)
    return {"row": x / x.sum(), "col": y / y.sum(), "value": float(v)}


def exploitability(A: np.ndarray) -> Dict[str, np.ndarray]:
    """Within-population exploitability of every pure strategy.

    Args:
        A (np.ndarray): Team payoff matrix ``(teams, pushers)``.

    Returns:
        Dict[str, np.ndarray]: ``team`` (m,) = value - worst-case payoff of each team;
        ``pusher`` (n,) = best team payoff against each pusher - value.
    """
    v = solve_zero_sum(A)["value"]
    return {"team": v - A.min(axis=1), "pusher": A.max(axis=0) - v, "value": v}


def relative_population_performance(A: np.ndarray) -> float:
    """Value of the cross-population matrix game (Balduzzi et al., 2019).

    Args:
        A (np.ndarray): Payoff of population 1 (rows) against population 2 (columns).

    Returns:
        float: Equilibrium value for population 1.
    """
    return solve_zero_sum(A)["value"]


def best_response_cycle(A: np.ndarray) -> dict:
    """Follow alternating pure best responses inside the population (cycle detection).

    Starting from the last team, alternately pick the pusher that minimises the team's payoff
    and the team that maximises payoff against that pusher, until a (team, pusher) pair repeats.
    A cycle of length 1 is a pure equilibrium of the meta-game; a longer cycle is a
    non-transitive loop (team a beats pusher x, which beats team b, which beats ...).

    Args:
        A (np.ndarray): Team payoff matrix.

    Returns:
        dict: ``path`` (list of (team, pusher) pairs until the first repetition) and ``cycle``
        (the pairs of the cycle that closed).
    """
    i, seen, path = A.shape[0] - 1, {}, []
    while True:
        j = int(A[i].argmin())
        if (i, j) in seen:
            return {"path": path, "cycle": path[seen[(i, j)]:]}
        seen[(i, j)] = len(path)
        path.append((i, j))
        i = int(A[:, j].argmax())
