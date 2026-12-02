"""
Multi-agent training of the rehab-session game (medical application, W6 domain).

Machine Learning - Final Project (Team 5: Multi-Agent Game Playing)

The three learners of the rehab session (see ``environment/rehab_session.py``) start from the
earlier stages of the project and are fine-tuned together on the W6 *training* cohort:

* **exoskeleton** - actor = the W6 DQN-5 network (the W3 architecture with the 5-level head of
  W6), read as a Boltzmann policy ``Q / T``; critic from scratch;
* **monitor** - initialised from the final CartPole guardian (same 68-D input: the W6 LSTM is
  the W2 architecture, the W4 latent is computed on the same W1 features) = feature reuse;
* **therapist** - hidden layers copied from the final CartPole pusher (same 10-D input); new
  output layer for 8 shapes x 2 directions x 2 intensities (architecture modification).

Generations alternate a therapist phase and a team phase, as in ``train.py``. The opponent
pools start with the W6 standard of care: a protocol therapist (random perturbations, like the
W6 trial schedules) and the W6 tuned PD assist (exoskeleton off, assist always on).

Usage
-----
    python src/train_rehab.py --mode clinical --seed 42
    python src/train_rehab.py --mode stress --seed 42
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agents.dqn import mlp  # noqa: E402
from agents.ppo import PPOAgent, ScaledLogits, make_ppo  # noqa: E402
from agents.roles import NetPolicy, Scale, guardian_obs, pusher_obs, save_policy  # noqa: E402
from environment.codebook import get_codebook, to_25hz  # noqa: E402
from environment.physics import OBS_SCALE  # noqa: E402
from environment.rehab_session import RehabConfig, RehabSession  # noqa: E402
from w1.dataset import ROOT_DIR  # noqa: E402
from w3.agent import QNetwork  # noqa: E402

CKPT = ROOT_DIR / "checkpoints" / "final" / "rehab"
RUNS = ROOT_DIR / "runs" / "final" / "rehab"
W6_DQN5 = ROOT_DIR / "checkpoints" / "workshop6" / "ctrl_dqn5_finetune_s42.pt"
N_PATIENTS = 16


# --------------------------------------------------------------------------- #
# Policies used as fixed members of the pools (standard of care)
# --------------------------------------------------------------------------- #
class ProtocolTherapist:
    """Random perturbations, like the W6 trial schedules (no adaptation to the patient)."""

    role, name = "pusher", "Protocol"

    def __init__(self, p: float = 0.06, seed: int = 0) -> None:
        self.p, self.rng = p, np.random.RandomState(seed)

    def act(self, P, env, idx, j: int = 0, eps: float = 0.0) -> np.ndarray:
        n = len(idx)
        return np.where(self.rng.rand(n) < self.p, 1 + self.rng.randint(0, env.n_actions_pusher - 1, n), 0)


class ConstExo:
    """Exoskeleton at a fixed level (2 = zero torque: transparent)."""

    role = "balancer"

    def __init__(self, level: int = 2, name: str = "Exo off") -> None:
        self.level, self.name = level, name

    def act(self, P, env, idx, j: int = 0, eps: float = 0.0) -> np.ndarray:
        return np.full(len(idx), self.level, dtype=int)


class ConstMonitor:
    """Assist always on (1) or never (0)."""

    role = "guardian"

    def __init__(self, value: int, name: str = "") -> None:
        self.value, self.name = value, name or ("W6 PD always" if value else "No assist")

    def act(self, P, env, idx, j: int = 0, eps: float = 0.0) -> np.ndarray:
        return np.full(len(idx), self.value, dtype=int)


class RiskMonitor:
    """W6 risk-gated assist: on while the W6 LSTM risk exceeds a threshold (0.5 s hold)."""

    role, name = "guardian", "W6 risk-gated"

    def __init__(self, thr: float = 0.1) -> None:
        self.thr, self.hold = thr, None

    def act(self, P, env, idx, j: int = 0, eps: float = 0.0) -> np.ndarray:
        if self.hold is None or len(self.hold) != env.n or env.t <= 76:
            self.hold = np.zeros(env.n)
        self.hold = np.where(P["risk"] >= self.thr, 25, np.maximum(self.hold - 1, 0))
        return (self.hold[idx] > 0).astype(int)


# --------------------------------------------------------------------------- #
# Learners (transfer from W6 and from the CartPole game)
# --------------------------------------------------------------------------- #
def exo_learner(seed: int) -> PPOAgent:
    """Exoskeleton PPO learner whose actor is the W6 DQN-5 Q-network (logits Q / T)."""
    torch.manual_seed(seed)
    q = QNetwork(n_actions=5)
    q.load_state_dict(torch.load(W6_DQN5, map_location="cpu", weights_only=False)["state_dict"])
    critic = nn.Sequential(Scale(OBS_SCALE), mlp(4, 1, [128, 128]))
    return PPOAgent(ScaledLogits(q, 0.05), critic, N_PATIENTS, lr=1e-4, ent_coef=0.001, horizon=4096, seed=seed)


def transfer_mlp(src_path: Path, n_out: int, in_dim: int) -> nn.Module:
    """MLP actor whose hidden layers are copied from a CartPole policy snapshot.

    Args:
        src_path (Path): CartPole snapshot (``gen*_guardian.pt`` / ``gen*_pusher.pt``).
        n_out (int): Output size of the new actor.
        in_dim (int): Input size (must match the snapshot).

    Returns:
        nn.Module: Actor (output layer copied too when the sizes match).
    """
    net = mlp(in_dim, n_out, [128, 128])
    if src_path is not None and src_path.exists():
        sd = torch.load(src_path, map_location="cpu", weights_only=False)["state_dict"]
        own = net.state_dict()
        for k, v in sd.items():
            if k in own and own[k].shape == v.shape:
                own[k] = v
        net.load_state_dict(own)
    return net


def monitor_learner(seed: int, src: Path) -> PPOAgent:
    """Monitor PPO learner initialised from the CartPole guardian."""
    torch.manual_seed(seed)
    return PPOAgent(transfer_mlp(src, 2, 68), mlp(68, 1, [128, 128]), N_PATIENTS, lr=3e-4, ent_coef=0.01,
                    horizon=4096, minibatch=256, seed=seed)


def therapist_learner(seed: int, src: Path, n_actions: int) -> PPOAgent:
    """Therapist PPO learner with hidden layers from the CartPole pusher (new output layer)."""
    torch.manual_seed(seed)
    actor = transfer_mlp(src, n_actions, 10)
    last = [m for m in actor.modules() if isinstance(m, nn.Linear)][-1]
    last.weight.data.mul_(0.01)
    nn.init.zeros_(last.bias)
    return PPOAgent(actor, mlp(10, 1, [128, 128]), N_PATIENTS, lr=3e-4, ent_coef=0.01, horizon=1024,
                    minibatch=128, seed=seed)


# --------------------------------------------------------------------------- #
# Synchronous session runner
# --------------------------------------------------------------------------- #
def run_sessions(env: RehabSession, exo, mon, ther, trials: int, learners: dict | None = None,
                 record: bool = False, trace_every: int = 0) -> dict:
    """Play ``trials`` synchronous trials of ``env.n`` patients.

    Args:
        env (RehabSession): Session environment.
        exo, mon, ther: Policies (``act(P, env, idx)``) or PPO learners (see ``learners``).
        trials (int): Number of trials.
        learners (dict | None): Roles played by PPO learners (keys ``exo``, ``mon``, ``ther``).
        record (bool): Keep the launch log of every trial.
        trace_every (int): With ``record``, also keep per-step traces of the first trial every
            ``trace_every`` control steps (0 = no traces).

    Returns:
        dict: ``patients`` (one row per patient-trial) and, with ``record``, ``launches`` (and
        ``steps`` when ``trace_every`` > 0).
    """
    L = learners or {}
    rows, launches, steps = [], [], []
    g = 0.99
    for tr in range(trials):
        P = env.reset()
        n = env.n
        all_idx = np.arange(n)
        acc = dict(active=np.zeros(n, bool), R=np.zeros(n), k=np.zeros(n, int))
        tau_abs, assist_steps, chal_steps, launched = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        intens = [[] for _ in range(n)]
        while not env.done:
            alive = env.sim.alive.copy()
            a_idx = np.nonzero(alive)[0]
            # ---- team actions (only standing patients produce learning data) --------
            if "exo" in L:
                a_exo = np.full(n, 2)
                a_exo[a_idx] = L["exo"].act(P["obs"][a_idx], idx=a_idx)
            else:
                a_exo = exo.act(P, env, all_idx)
            ob_m = guardian_obs(P, env, all_idx, True)
            if "mon" in L:
                a_mon = np.zeros(n, dtype=int)
                a_mon[a_idx] = L["mon"].act(ob_m[a_idx], idx=a_idx)
            else:
                a_mon = mon.act(P, env, all_idx)
            # ---- therapist decisions (SMDP options) ---------------------------------
            decide = env.pusher_decides()[:, 0]
            d_idx = np.nonzero(decide)[0]
            a_th = np.zeros(n, dtype=int)
            if len(d_idx):
                ob_p = pusher_obs(P, env, all_idx, 0, True)
                if "ther" in L:
                    close = acc["active"] & decide
                    if close.any():
                        L["ther"].store(None, None, acc["R"][close], ob_p[close], np.zeros(close.sum()),
                                        g ** acc["k"][close], np.nonzero(close)[0])
                    a_th[d_idx] = L["ther"].act(ob_p[d_idx], idx=d_idx)
                    acc["active"][d_idx], acc["R"][d_idx], acc["k"][d_idx] = True, 0.0, 0
                else:
                    a_th[d_idx] = ther.act(P, env, d_idx)
            for i in d_idx[a_th[d_idx] > 0]:
                intens[i].append(float(np.asarray(env.cfg.intensities)[env.decode(np.array([a_th[i]]))[2][0]]))
            out = env.step(a_exo, a_mon, a_th)
            P2 = env.perceive()
            if record and trace_every and tr == 0 and env.t % trace_every == 0:
                steps.append(pd.DataFrame(dict(t=env.t * 0.02, slot=all_idx, alive=out["alive_before"],
                                               exo_level=a_exo, assist=a_mon, tau=out["tau"], risk=P["risk"],
                                               mos=P["mos"], theta=P["obs"][:, 2], launched=out["launched"][:, 0])))
            # ---- bookkeeping -------------------------------------------------------
            tau_abs += np.abs(out["tau"]) * out["alive_before"]
            assist_steps += out["assist"] * out["alive_before"]
            chal_steps += out["challenge"]
            launched += out["launched"][:, 0]
            truncated = env.done
            if "ther" in L:
                acc["R"] += np.where(acc["active"], g ** acc["k"] * out["r_push"][:, 0], 0.0)
                acc["k"] += acc["active"].astype(int)
                end = acc["active"] & (out["fell"] | (truncated & alive))
                if end.any():
                    L["ther"].store(None, None, acc["R"][end], pusher_obs(P2, env, all_idx, 0, True)[end],
                                    out["fell"][end].astype(float), g ** acc["k"][end], np.nonzero(end)[0])
                    acc["active"][end] = False
            if a_idx.size:
                term = out["fell"][a_idx].astype(float)
                if "exo" in L:
                    L["exo"].store(None, None, out["r_team"][a_idx], P2["obs"][a_idx], term,
                                   np.full(len(a_idx), g), a_idx)
                if "mon" in L:
                    L["mon"].store(None, None, out["r_team"][a_idx], guardian_obs(P2, env, all_idx, True)[a_idx],
                                   term, np.full(len(a_idx), g), a_idx)
            for agent in L.values():
                agent.update()
            P = P2
        for agent in L.values():
            agent.end_episode(all_idx)
        pt = env.patients
        for i in range(n):
            rows.append(dict(trial=tr, pid=int(pt.pid.iloc[i]), impairment=pt.impairment.iloc[i],
                             age_group=pt.age_group.iloc[i], sex=pt.sex.iloc[i], device=pt.device.iloc[i],
                             severity=float(pt.severity.iloc[i]), fell=bool(env.sim.fell[i]),
                             fall_side=int(env.sim.fall_side[i]), challenge_s=float(chal_steps[i] * 0.02),
                             mean_abs_tau=float(tau_abs[i] / env.t), assist_frac=float(assist_steps[i] / env.t),
                             perturbations=float(launched[i]),
                             mean_intensity=float(np.mean(intens[i])) if intens[i] else np.nan))
        if record:
            launches += [dict(trial=tr, **d) for d in env.launch_log]
    out = {"patients": pd.DataFrame(rows)}
    if record:
        out["launches"] = pd.DataFrame(launches)
        if steps:
            out["steps"] = pd.concat(steps, ignore_index=True)
    return out


def load_cohort_split(split: str) -> pd.DataFrame:
    """Patients of one W6 split (``train`` / ``val`` / ``test``)."""
    c = pd.read_csv(ROOT_DIR / "data" / "robotics" / "cohort.csv")
    return c[c.split == split].reset_index(drop=True)


def rehab_waves() -> np.ndarray:
    """The GAN vocabulary at the W6 sampling rate (16 samples at 25 Hz, peak 1)."""
    return to_25hz(get_codebook("gan")["waves"])


def train_rehab(mode: str = "clinical", seed: int = 42, gens: int = 3, trials: int = 40,
                src_run: str = "main_s42", verbose: bool = True) -> Path:
    """Alternating multi-agent fine-tuning on the W6 training cohort.

    Args:
        mode (str): ``clinical`` or ``stress``.
        seed (int): Seed.
        gens (int): Generations.
        trials (int): Trials of 16 patients per phase.
        src_run (str): CartPole run whose final guardian / pusher initialise the monitor / therapist.
        verbose (bool): Print progress.

    Returns:
        Path: Run directory.
    """
    name = f"{mode}_s{seed}"
    ck, rd = CKPT / name, RUNS / name
    ck.mkdir(parents=True, exist_ok=True)
    rd.mkdir(parents=True, exist_ok=True)
    cfg = RehabConfig(mode=mode)
    waves = rehab_waves()
    train = load_cohort_split("train")
    env = RehabSession(train, N_PATIENTS, cfg, waves, seed)
    src = ROOT_DIR / "checkpoints" / "final" / src_run
    last_gen = max(int(p.stem[3:].split("_")[0]) for p in src.glob("gen*_guardian.pt")) if src.exists() else 0
    exo = exo_learner(seed)
    mon = monitor_learner(seed + 1, src / f"gen{last_gen}_guardian.pt" if last_gen else None)
    ther = therapist_learner(seed + 2, src / f"gen{last_gen}_pusher.pt" if last_gen else None, env.n_actions_pusher)
    json.dump(dict(mode=mode, seed=seed, gens=gens, trials=trials, src_run=src_run, src_gen=last_gen,
                   cfg=cfg.to_dict(), n_patients=N_PATIENTS), open(rd / "config.json", "w"), indent=2)
    team_pool = [(ConstExo(2), ConstMonitor(1, "W6 PD always"))]
    ther_pool = [ProtocolTherapist(seed=seed)]
    logs, t0 = [], time.time()
    rng = np.random.RandomState(seed)
    for gen in range(1, gens + 1):
        # therapist phase: against the team pool (one team per trial, newest 50 %)
        ther.reset_buffers()
        for tr in range(trials):
            k = len(team_pool) - 1 if (rng.rand() < 0.5 or len(team_pool) == 1) else rng.randint(len(team_pool) - 1)
            res = run_sessions(env, team_pool[k][0], team_pool[k][1], None, 1, learners={"ther": ther})
            logs.append(res["patients"].assign(gen=gen, phase="therapist", opponent=k, wall_s=time.time() - t0))
        save_policy(ck / f"gen{gen}_therapist.pt", ther.actor, "pusher", True, False, dict(gen=gen, mode=mode))
        ther_pool.append(NetPolicy("pusher", ther.frozen_copy(), True, name=f"therapist g{gen}", stochastic=True,
                                   seed=seed + 100 * gen))
        # team phase: exoskeleton + monitor against the therapist pool
        exo.reset_buffers()
        mon.reset_buffers()
        for tr in range(trials):
            k = len(ther_pool) - 1 if rng.rand() < 0.5 else rng.randint(len(ther_pool))
            res = run_sessions(env, None, None, ther_pool[k], 1, learners={"exo": exo, "mon": mon})
            logs.append(res["patients"].assign(gen=gen, phase="team", opponent=k, wall_s=time.time() - t0))
        save_policy(ck / f"gen{gen}_exo.pt", exo.actor, "balancer", True, False, dict(gen=gen, mode=mode))
        save_policy(ck / f"gen{gen}_monitor.pt", mon.actor, "guardian", True, False, dict(gen=gen, mode=mode))
        team_pool.append((NetPolicy("balancer", exo.frozen_copy(), name=f"exo g{gen}", stochastic=True,
                                    seed=seed + 100 * gen + 1),
                          NetPolicy("guardian", mon.frozen_copy(), True, name=f"monitor g{gen}", stochastic=True,
                                    seed=seed + 100 * gen + 2)))
        log = pd.concat(logs, ignore_index=True)
        log.to_csv(rd / "train_patients.csv", index=False)
        if verbose:
            for ph in ("therapist", "team"):
                d = log[(log.gen == gen) & (log.phase == ph)]
                print(f"[rehab {name}] gen {gen} {ph:9s}: falls {d.fell.mean():.3f} challenge {d.challenge_s.mean():.2f}s "
                      f"pert {d.perturbations.mean():.2f} |tau| {d.mean_abs_tau.mean():.1f} "
                      f"assist {d.assist_frac.mean():.2f} ({time.time() - t0:.0f}s)", flush=True)
    json.dump(dict(train_time_s=time.time() - t0), open(rd / "summary.json", "w"))
    return rd


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="clinical", choices=["clinical", "stress"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gens", type=int, default=3)
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--src-run", default="main_s42")
    a = ap.parse_args()
    torch.set_num_threads(1)
    train_rehab(a.mode, a.seed, a.gens, a.trials, a.src_run)


if __name__ == "__main__":
    main()
