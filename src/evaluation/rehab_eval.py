"""
Evaluation of the rehab-session game on the held-out W6 test patients (domain validation).

Machine Learning - Final Project (Team 5: Multi-Agent Game Playing)

Every condition plays the same 100 test patients (W6 ``test`` split, never seen in W6 training
nor in the multi-agent fine-tuning) for ``trials`` trials with common random numbers (the same
session seed, hence the same sensor / motor noise sequences, for every condition).

Care teams (exoskeleton + safety monitor)
    * ``No assist``            - exoskeleton transparent, no monitor (patient alone);
    * ``W6 PD always``         - the W6 tuned damping controller always on (W6 standard);
    * ``W6 DQN-5``             - the W6 fine-tuned DQN exoskeleton, no monitor;
    * ``W6 risk-gated``        - the W6 tuned PD switched on by the W6 LSTM risk (threshold 0.1);
    * ``learned (<run>)``      - last generation of each multi-agent run.
Therapists
    * ``Protocol``             - random perturbations (W6 trial schedules);
    * ``learned (<run>)``      - last generation therapist of each run.

Outputs (``runs/final/results/rehab_*.csv``): the condition grid, per-patient rows for
subgroup analyses, the therapist launch logs (dose personalisation), per-step traces of the
learned team (role coordination) and the generation-by-generation progress of each run.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agents.roles import NetPolicy, load_policy  # noqa: E402
from evaluate import reseed  # noqa: E402
from environment.rehab_session import RehabConfig, RehabSession  # noqa: E402
from train_rehab import (CKPT, W6_DQN5, ConstExo, ConstMonitor, ProtocolTherapist, RiskMonitor,  # noqa: E402
                         load_cohort_split, rehab_waves, run_sessions)
from w3.agent import QNetwork  # noqa: E402

EVAL_SEED = 9100
RUNS = ("clinical_s42", "clinical_s7", "stress_s42")


def w6_dqn5() -> NetPolicy:
    """The W6 fine-tuned DQN-5 exoskeleton as a greedy policy."""
    q = QNetwork(n_actions=5)
    q.load_state_dict(torch.load(W6_DQN5, map_location="cpu", weights_only=False)["state_dict"])
    return NetPolicy("balancer", q.eval(), name="W6 DQN-5")


def learned_agents(run: str, gen: int | None = None) -> Dict[str, object]:
    """Exoskeleton, monitor and therapist of one rehab run (last generation by default).

    Args:
        run (str): Run name (``clinical_s42`` ...).
        gen (int | None): Generation (None = last).

    Returns:
        Dict[str, object]: ``exo``, ``mon``, ``ther`` policies and ``gen``.
    """
    d = CKPT / run
    if gen is None:
        gen = max(int(p.stem[3:].split("_")[0]) for p in d.glob("gen*_exo.pt"))
    return {"exo": load_policy(d / f"gen{gen}_exo.pt"), "mon": load_policy(d / f"gen{gen}_monitor.pt"),
            "ther": load_policy(d / f"gen{gen}_therapist.pt"), "gen": gen}


def baseline_teams() -> List[Tuple[str, object, object]]:
    """W6 standard-of-care teams.

    Returns:
        List[Tuple[str, object, object]]: (name, exoskeleton, monitor).
    """
    return [("No assist", ConstExo(2), ConstMonitor(0)),
            ("W6 PD always", ConstExo(2), ConstMonitor(1, "W6 PD always")),
            ("W6 DQN-5", w6_dqn5(), ConstMonitor(0)),
            ("W6 risk-gated", ConstExo(2), RiskMonitor())]


def session(mode: str = "clinical", n_patients: int = 100) -> RehabSession:
    """Evaluation session on the W6 test patients (fixed order, common random numbers).

    Args:
        mode (str): Payoff structure (only affects the logged rewards).
        n_patients (int): Patients per trial (100 = the whole test split at once).

    Returns:
        RehabSession: Environment.
    """
    return RehabSession(load_cohort_split("test"), n_patients, RehabConfig(mode=mode), rehab_waves(), EVAL_SEED,
                        fixed_patients=True)


def summarise(df: pd.DataFrame) -> dict:
    """Clinical outcome summary of a batch of patient-trials.

    Args:
        df (pd.DataFrame): Rows of :func:`train_rehab.run_sessions`.

    Returns:
        dict: fall rate, near-fall (challenge) time, exoskeleton torque, assist share, dose.
    """
    return dict(falls=float(df.fell.mean()), challenge_s=float(df.challenge_s.mean()),
                mean_abs_tau=float(df.mean_abs_tau.mean()), assist_frac=float(df.assist_frac.mean()),
                perturbations=float(df.perturbations.mean()), mean_intensity=float(df.mean_intensity.mean()),
                n=len(df))


def evaluate_rehab(trials: int = 4, runs=RUNS, verbose: bool = True) -> Dict[str, pd.DataFrame]:
    """Grid of care teams x therapists on the test patients, plus records for the analyses.

    Args:
        trials (int): Trials per condition (each with all 100 test patients).
        runs: Rehab runs to include (missing ones are skipped).
        verbose (bool): Print progress.

    Returns:
        Dict[str, pd.DataFrame]: ``grid``, ``patients``, ``launches``, ``steps``, ``progress``.
    """
    runs = [r for r in runs if (CKPT / r).exists() and any((CKPT / r).glob("gen*_exo.pt"))]
    agents = {r: learned_agents(r) for r in runs}
    teams = baseline_teams() + [(f"learned ({r})", agents[r]["exo"], agents[r]["mon"]) for r in runs]
    thers = [("Protocol", None)] + [(f"learned ({r})", agents[r]["ther"]) for r in runs]
    grid, pats, launches, steps = [], [], [], []
    for tn, exo, mon in teams:
        for hn, ther in thers:
            t0 = time.time()
            env = session()
            th = ther if ther is not None else ProtocolTherapist(seed=EVAL_SEED)
            for k, pol in enumerate((exo, mon, th)):          # common random numbers per condition
                reseed(pol, EVAL_SEED + 7919 * k)
            rec = tn.startswith("learned") or hn.startswith("learned") or tn == "W6 risk-gated"
            res = run_sessions(env, exo, mon, th, trials, record=rec, trace_every=5 if rec else 0)
            p = res["patients"].assign(team=tn, therapist=hn)
            pats.append(p)
            grid.append(dict(team=tn, therapist=hn, **summarise(p)))
            if rec and len(res.get("launches", [])):
                launches.append(res["launches"].assign(team=tn, therapist=hn))
            if rec and "steps" in res:
                steps.append(res["steps"].assign(team=tn, therapist=hn))
            if verbose:
                g = grid[-1]
                print(f"  rehab {tn:24s} vs {hn:24s}: falls {g['falls']:.3f} challenge {g['challenge_s']:.2f}s "
                      f"|tau| {g['mean_abs_tau']:.1f} assist {g['assist_frac']:.2f} ({time.time() - t0:.0f}s)",
                      flush=True)
    # generation-by-generation progress of every run (learned team vs protocol; learned therapist vs W6 PD)
    prog = []
    for r in runs:
        g_last = agents[r]["gen"]
        for g in range(1, g_last + 1):
            a = learned_agents(r, g)
            for side, (exo, mon, th) in (("team vs Protocol", (a["exo"], a["mon"], ProtocolTherapist(seed=EVAL_SEED))),
                                         ("therapist vs W6 PD always", (ConstExo(2), ConstMonitor(1), a["ther"]))):
                for k, pol in enumerate((exo, mon, th)):
                    reseed(pol, EVAL_SEED + 7919 * k)
                p = run_sessions(session(), exo, mon, th, max(1, trials // 2))["patients"]
                prog.append(dict(run=r, gen=g, side=side, **summarise(p)))
        if verbose:
            print(f"  rehab progress {r}", flush=True)
    out = {"grid": pd.DataFrame(grid), "patients": pd.concat(pats, ignore_index=True),
           "progress": pd.DataFrame(prog)}
    out["launches"] = pd.concat(launches, ignore_index=True) if launches else pd.DataFrame()
    out["steps"] = pd.concat(steps, ignore_index=True) if steps else pd.DataFrame()
    # patient attributes on the launch log and traces (slot = row of the test split)
    test = load_cohort_split("test")[["pid", "impairment", "age_group", "severity", "device"]]
    test = test.assign(slot=np.arange(len(test)))
    for k in ("launches", "steps"):
        if len(out[k]):
            out[k] = out[k].merge(test, on="slot", how="left")
    return out
