"""
Agent-environment interaction loop of the Push-and-Balance game (training and evaluation).

Machine Learning - Final Project (Team 5: Multi-Agent Game Playing)

``GameRunner`` plays N games in lock-step. Each game slot draws, at the start of every episode,
one team (balancer + guardian) and one pusher (per pusher seat) from the given *rosters*
(lists of policies: learners, frozen snapshots or heuristics). This is how the opponent pools
of self-play are sampled. Games whose policies coincide are batched together, so a step costs
one forward pass per distinct policy.

When learners are attached, the runner writes their transitions into their replay buffers:

* balancer and guardian: one-step transitions with the shared team reward;
* pushers: SMDP transitions - from one decision to the next (or to the end of the episode),
  with the discounted reward accumulated over the option and its discount gamma^k.

Order of one step (all roles act on the readings of the same instant ``t``):
perception (W1/W2/W4 on the 16-step window) -> balancer, guardian and idle pushers act ->
physics (cart force, push, assist) -> rewards -> window update -> store transitions ->
reset finished games.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from environment.perception import Perception
from environment.push_balance import GameConfig, PushBalanceEnv
from environment.physics import THETA_LIMIT


@dataclass
class Learners:
    """Learners attached to a run (None = that role is played by the rosters).

    Attributes:
        balancer: DQNAgent or None.
        guardian: DQNAgent or None.
        pushers (list): One DQNAgent (or None) per pusher seat.
        eps (Callable[[str, float], float]): Exploration of a role at training progress [0, 1].
        updates_per_step (int): Gradient steps per learner per vector step.
    """
    balancer: Optional[object] = None
    guardian: Optional[object] = None
    pushers: List[Optional[object]] = field(default_factory=list)
    eps: Callable[[str, float], float] = lambda role, prog: 0.0
    updates_per_step: int = 1


class GameRunner:
    """Plays the game with rosters of policies, optionally training learners.

    Args:
        cfg (GameConfig): Game parameters.
        waves (np.ndarray): Push vocabulary.
        n_envs (int): Parallel games.
        seed (int): Seed (initial states, noise, roster draws).
        perception (bool): Run the W2 / W4 modules (False for the "no perception" ablation).
    """

    def __init__(self, cfg: GameConfig, waves: np.ndarray, n_envs: int, seed: int,
                 perception: bool = True) -> None:
        self.cfg, self.n = cfg, n_envs
        self.env = PushBalanceEnv(n_envs, cfg, waves, seed)
        self.perc = Perception(n_envs, use_deep=perception)
        self.perception = perception
        self.rng = np.random.RandomState(seed + 1)
        self.gamma = cfg.gamma

    # ------------------------------------------------------------------ #
    def _draw(self, weights: np.ndarray, k: int) -> np.ndarray:
        return self.rng.choice(len(weights), size=k, p=weights / weights.sum())

    @staticmethod
    def _grouped(policies, ids: np.ndarray, idx_all: np.ndarray, fn) -> np.ndarray:
        """Call ``fn(policy, idx)`` once per distinct policy and scatter the results."""
        out = np.zeros(len(idx_all), dtype=int)
        for pid in np.unique(ids):
            sel = ids == pid
            out[sel] = fn(policies[pid], idx_all[sel])
        return out

    # ------------------------------------------------------------------ #
    def run(self, balancers: list, guardians: list, pushers: list, team_w: np.ndarray, push_w: np.ndarray,
            episodes: Optional[int] = None, steps: Optional[int] = None, learners: Optional[Learners] = None,
            record: bool = False, log_every: int = 0, tag: str = "", sensor_attack=None,
            attack_onset: int = 100, trace_frac: float = 0.05) -> Dict[str, pd.DataFrame]:
        """Play until ``episodes`` episodes have finished or ``steps`` env steps were taken.

        Args:
            balancers (list): Balancer roster (index = team id).
            guardians (list): Guardian roster (same length; team ``i`` = balancer i + guardian i).
            pushers (list): Pusher roster (shared by every pusher seat).
            team_w (np.ndarray): Sampling weights of the teams.
            push_w (np.ndarray): Sampling weights of the pushers.
            episodes (Optional[int]): Stop after this many finished episodes.
            steps (Optional[int]): Stop after this many environment steps (sum over games).
            learners (Optional[Learners]): Learners to train (their roles ignore the rosters).
            record (bool): Also return per-launch and per-step traces (analysis).
            log_every (int): Print a progress line every this many episodes (0 = never).
            tag (str): Prefix of the progress lines.
            sensor_attack: Optional W5 sensor-spoofing policy ``f(true_O, true_A, t, obs) -> delta``.
                It reads the TRUE noisy readings and every agent of the game sees the spoofed ones
                (the W5 threat model), from step ``attack_onset`` on.
            attack_onset (int): First attacked step of every episode.
            trace_frac (float): With ``record``, share of the (game, step) pairs kept in the
                per-step traces (1.0 = complete trajectories, for the example-episode figures).

        Returns:
            Dict[str, pd.DataFrame]: ``episodes`` (one row per finished episode) and, with
            ``record``, ``launches`` and ``steps`` traces.
        """
        env, n, P_seats = self.env, self.n, self.cfg.n_pushers
        L = learners or Learners(pushers=[None] * P_seats)
        if not L.pushers:
            L.pushers = [None] * P_seats
        all_idx = np.arange(n)
        env.reset(np.ones(n, dtype=bool))
        obs0 = env.observe()
        self.perc.buf.reset(all_idx, obs0)
        if sensor_attack is not None:
            from environment.perception import WindowBuffer
            true_buf = WindowBuffer(n)
            true_buf.reset(all_idx, obs0)
        team_id = self._draw(team_w, n)
        push_id = np.stack([self._draw(push_w, n) for _ in range(P_seats)], axis=1)
        # per-episode accumulators
        ep_ret = np.zeros(n)
        ep_assist = np.zeros(n)
        ep_launch = np.zeros((n, P_seats))
        ep_maxth = np.zeros(n)
        ep_fpush = np.zeros(n)
        # SMDP accumulators of learning pushers
        smdp = [dict(active=np.zeros(n, bool), s=None, a=np.zeros(n, int), R=np.zeros(n), k=np.zeros(n, int))
                for _ in range(P_seats)]
        rows, launches, traces = [], [], []
        ep_count = np.zeros(n, dtype=int)                 # episode index of every slot (traces)
        done_eps, total_steps = 0, 0
        target = episodes if episodes is not None else np.inf
        max_steps = steps if steps is not None else np.inf
        P = self.perc.compute()
        while done_eps < target and total_steps < max_steps:
            prog = min(1.0, total_steps / max_steps) if np.isfinite(max_steps) else 0.0
            # ---------------- actions ----------------------------------------
            if L.balancer is not None:
                ob_b = P["obs"]
                a_b = L.balancer.act(ob_b, L.eps("balancer", prog), idx=all_idx)
            else:
                a_b = self._grouped(balancers, team_id, all_idx, lambda p, i: p.act(P, env, i))
            if L.guardian is not None:
                from agents.roles import guardian_obs
                ob_g = guardian_obs(P, env, all_idx, self.perception)
                a_g = L.guardian.act(ob_g, L.eps("guardian", prog), idx=all_idx)
            else:
                a_g = self._grouped(guardians, team_id, all_idx, lambda p, i: p.act(P, env, i))
            decide = env.pusher_decides()
            a_p = np.zeros((n, P_seats), dtype=int)
            ob_p = [None] * P_seats
            for j in range(P_seats):
                d_idx = np.nonzero(decide[:, j])[0]
                if len(d_idx) == 0:
                    continue
                lp = L.pushers[j]
                if lp is not None:
                    from agents.roles import pusher_obs
                    ob_p[j] = pusher_obs(P, env, all_idx, j, self.perception)
                    acc = smdp[j]
                    # close the options that end now (BEFORE the new decisions are recorded)
                    close = acc["active"] & decide[:, j]
                    if close.any():
                        lp.store(acc["s"][close], acc["a"][close], acc["R"][close], ob_p[j][close],
                                 np.zeros(close.sum()), self.gamma ** acc["k"][close], np.nonzero(close)[0])
                    a_p[d_idx, j] = lp.act(ob_p[j][d_idx], L.eps("pusher", prog), idx=d_idx)
                    if acc["s"] is None:
                        acc["s"] = np.zeros_like(ob_p[j])
                    acc["s"][d_idx] = ob_p[j][d_idx]
                    acc["a"][d_idx] = a_p[d_idx, j]
                    acc["R"][d_idx] = 0.0
                    acc["k"][d_idx] = 0
                    acc["active"][d_idx] = True
                else:
                    a_p[d_idx, j] = self._grouped(pushers, push_id[d_idx, j], d_idx,
                                                  lambda p, i, j=j: p.act(P, env, i, j))
            if record:
                for j in range(P_seats):
                    d_idx = np.nonzero(decide[:, j] & (a_p[:, j] > 0))[0]
                    for i in d_idx:
                        launches.append(dict(seat=j, slot=int(i), ep=int(ep_count[i]), team=team_id[i],
                                             pusher=push_id[i, j], t=env.t[i],
                                             x=env.S[i, 0], x_dot=env.S[i, 1], theta=env.S[i, 2],
                                             theta_dot=env.S[i, 3], action=a_p[i, j],
                                             shape=(a_p[i, j] - 1) // 2,
                                             direction=1 if (a_p[i, j] - 1) % 2 == 0 else -1,
                                             assist=env.assist_prev[i],
                                             risk=float(P["risk"][i]) if "risk" in P else np.nan))
            # ---------------- environment step --------------------------------
            S_before = env.S.copy()
            out = env.step(a_b, a_g, a_p)
            total_steps += n
            fell, trunc = out["fell"], out["trunc"]
            finished = fell | trunc
            if record:
                sub = self.rng.rand(n) < trace_frac if trace_frac < 1.0 else np.ones(n, bool)
                for i in np.nonzero(sub)[0]:
                    traces.append(dict(slot=int(i), ep=int(ep_count[i]), team=team_id[i], t=env.t[i] - 1,
                                       theta=S_before[i, 2],
                                       theta_dot=S_before[i, 3], x=S_before[i, 0], assist=a_g[i],
                                       a_bal=a_b[i], f_push=out["f_push"][i], x_dot=S_before[i, 1],
                                       risk=float(P["risk"][i]) if "risk" in P else np.nan))
            # ---------------- bookkeeping ---------------------------------------
            ep_ret += (~fell).astype(float) - self.cfg.assist_cost * a_g
            ep_assist += a_g
            ep_launch += out["launched"]
            ep_maxth = np.maximum(ep_maxth, np.abs(env.S[:, 2]))
            ep_fpush += np.abs(out["f_push"])
            for j in range(P_seats):
                if L.pushers[j] is not None:
                    acc = smdp[j]
                    acc["R"] += np.where(acc["active"], self.gamma ** acc["k"] * out["r_push"][:, j], 0.0)
                    acc["k"] += acc["active"].astype(int)
            # ---------------- window + perception of the next state ----------------
            obs_next = env.observe()
            if sensor_attack is not None:
                true_buf.push(obs_next, a_b)
                delta = sensor_attack(true_buf.W[:, :, :4], true_buf.W[:, :, 4], env.t, obs_next)
                obs_next = obs_next + np.where((env.t >= attack_onset)[:, None], delta, 0.0).astype(np.float32)
            self.perc.buf.push(obs_next, a_b)
            P_next = self.perc.compute()
            # ---------------- store one-step transitions ----------------------
            if L.balancer is not None:
                L.balancer.store(ob_b, a_b, out["r_team"], P_next["obs"], fell.astype(float),
                                 np.full(n, self.gamma), all_idx)
            if L.guardian is not None:
                from agents.roles import guardian_obs
                L.guardian.store(ob_g, a_g, out["r_team"], guardian_obs(P_next, env, all_idx, self.perception),
                                 fell.astype(float), np.full(n, self.gamma), all_idx)
            for j in range(P_seats):
                lp = L.pushers[j]
                if lp is None or not finished.any():
                    continue
                acc = smdp[j]
                end = finished & acc["active"]
                if end.any():
                    from agents.roles import pusher_obs
                    s2 = pusher_obs(P_next, env, all_idx, j, self.perception)
                    lp.store(acc["s"][end], acc["a"][end], acc["R"][end], s2[end],
                             fell[end].astype(float), self.gamma ** acc["k"][end], np.nonzero(end)[0])
                    acc["active"][end] = False
            # ---------------- learning ----------------------------------------
            for agent in [L.balancer, L.guardian] + list(L.pushers):
                if agent is not None:
                    agent.update(L.updates_per_step)
            # ---------------- finished episodes --------------------------------
            if finished.any():
                for i in np.nonzero(finished)[0]:
                    rows.append(dict(slot=int(i), ep=int(ep_count[i]), team=int(team_id[i]), pusher=int(push_id[i, 0]),
                                     pushers=tuple(int(v) for v in push_id[i]),
                                     length=int(env.t[i]), fell=bool(fell[i]),
                                     fall_side=int(np.sign(env.S[i, 2])) if fell[i] else 0,
                                     fail_x=bool(fell[i] and abs(env.S[i, 2]) <= THETA_LIMIT),
                                     team_return=float(ep_ret[i]), assist_frac=float(ep_assist[i] / env.t[i]),
                                     launches=float(ep_launch[i].sum()),
                                     launches_per_seat=tuple(float(v) for v in ep_launch[i]),
                                     max_theta=float(ep_maxth[i]),
                                     push_impulse=float(ep_fpush[i] * 0.02)))
                done_eps += int(finished.sum())
                fin_idx = np.nonzero(finished)[0]
                for agent in [L.balancer, L.guardian] + list(L.pushers):
                    if agent is not None:
                        agent.end_episode(fin_idx)
                idx = env.reset(finished)
                ep_count[idx] += 1
                obs0 = env.observe()
                self.perc.buf.reset(idx, obs0[idx])
                if sensor_attack is not None:
                    true_buf.reset(idx, obs0[idx])
                P_next = self.perc.compute()
                team_id[idx] = self._draw(team_w, len(idx))
                for j in range(P_seats):
                    push_id[idx, j] = self._draw(push_w, len(idx))
                ep_ret[idx] = ep_assist[idx] = ep_maxth[idx] = ep_fpush[idx] = 0.0
                ep_launch[idx] = 0.0
                if log_every and (done_eps // log_every) != ((done_eps - int(finished.sum())) // log_every):
                    df = pd.DataFrame(rows[-log_every:])
                    print(f"  {tag} eps {done_eps:5d} steps {total_steps:7d} | fall {df.fell.mean():.2f} "
                          f"len {df.length.mean():5.1f} assist {df.assist_frac.mean():.2f} "
                          f"launch {df.launches.mean():.2f}", flush=True)
            P = P_next
        res = {"episodes": pd.DataFrame(rows)}
        if record:
            res["launches"] = pd.DataFrame(launches)
            res["steps"] = pd.DataFrame(traces)
        return res
