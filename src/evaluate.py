"""
Comprehensive evaluation of the Push-and-Balance multi-agent system.

Machine Learning - Final Project (Team 5: Multi-Agent Game Playing)

All evaluations use **held-out game seeds** (``EVAL_SEED`` and up, never used in training). The
learned agents act with their stochastic PPO policies (mixed strategies, as in training); the
DQNs of earlier workshops and the rule-based agents act deterministically (the random pusher
excepted). Every policy's sampling RNG is reseeded per pairing (common random numbers). Parts (``--part``):

* ``crossplay``   - every team snapshot (generation 0, heuristic team, generations 1..K) against
                    every pusher (three heuristics, generations 1..K) for each seed of a variant;
                    from the matrices: Nash mixtures, value, exploitability, best-response cycles.
* ``baselines``   - learned agents against the W1-style heuristics, role by role.
* ``ablations``   - final agents of every variant against a common reference set of opponents.
* ``scalability`` - 1, 2 and 3 pushers sharing the budget: outcomes, coordination, compute.
* ``robustness``  - distribution shifts (pole, cart force, sensor noise, push strength), the W5
                    sensor-spoofing attacker, and a fresh exploiter trained against the final team.
* ``generalize``  - unseen push vocabularies (library, pulses, fresh GAN samples).
* ``strategy``    - traces of every generation for strategy-evolution and failure analyses.
* ``rehab``       - the rehab-session game on the 100 held-out W6 test patients (care teams x
                    therapists, subgroups, dose personalisation, role coordination); see
                    ``evaluation/rehab_eval.py``.

Usage
-----
    python src/evaluate.py --part all
    python src/evaluate.py --part crossplay --variant main
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agents.heuristics import (FixedGuardian, GreedyPusher, MinimaxBalancer, MinimaxPusher,  # noqa: E402
                               PDBalancer, RandomPusher, RiskGuardian, ThresholdGuardian)
from agents.roles import NetPolicy, load_policy, w3_balancer_net  # noqa: E402
from environment.codebook import get_codebook  # noqa: E402
from environment.push_balance import GameConfig  # noqa: E402
from environment.rollout import GameRunner  # noqa: E402
from evaluation.gametheory import exploitability, solve_zero_sum  # noqa: E402
from train import CKPT_ROOT, RUNS_ROOT, variant_settings  # noqa: E402

RESULTS = RUNS_ROOT / "results"
EVAL_SEED = 9000
SEEDS = (42, 7, 99)


# --------------------------------------------------------------------------- #
# Populations
# --------------------------------------------------------------------------- #
def done(variant: str, seed: int) -> bool:
    """True when the training run finished (its summary exists; partial runs are skipped).

    Args:
        variant (str): Variant.
        seed (int): Training seed.

    Returns:
        bool: Whether ``runs/final/<variant>_s<seed>/summary.json`` exists.
    """
    return (RUNS_ROOT / f"{variant}_s{seed}" / "summary.json").exists()


def game_config(variant: str = "main") -> GameConfig:
    """Game parameters of a training run (read back from its config.json when available).

    Args:
        variant (str): Variant name.

    Returns:
        GameConfig: Parameters.
    """
    cfg = GameConfig()
    st = variant_settings(variant)
    cfg.codebook, cfg.n_pushers = st["codebook"], st["n_pushers"]
    return cfg


def gen0_teams(guardian: bool = True) -> List[Tuple[str, object, object]]:
    """Generation-0 and heuristic teams.

    Args:
        guardian (bool): Heuristic team with the XcoM-rule guardian (False: never assists).

    Returns:
        List[Tuple[str, object, object]]: (name, balancer, guardian).
    """
    return [("gen0 (W3 DQN)", NetPolicy("balancer", w3_balancer_net(True), name="W3 DQN"), FixedGuardian(0)),
            ("heuristic (PD + XcoM)", PDBalancer(), ThresholdGuardian() if guardian else FixedGuardian(0))]


def heuristic_pushers(seed: int = 0) -> List[Tuple[str, object]]:
    """The three W1-style pushers.

    Args:
        seed (int): Seed of the random pusher.

    Returns:
        List[Tuple[str, object]]: (name, policy).
    """
    return [("Random", RandomPusher(seed=seed)), ("Greedy", GreedyPusher()), ("Minimax", MinimaxPusher())]


def load_population(variant: str, seed: int) -> Dict[str, list]:
    """All snapshots of one training run.

    Args:
        variant (str): Variant.
        seed (int): Training seed.

    Returns:
        Dict[str, list]: ``teams`` [(name, balancer, guardian)], ``pushers`` [(name, policy)].
    """
    st = variant_settings(variant)
    d = CKPT_ROOT / f"{variant}_s{seed}"
    teams = gen0_teams(st["guardian"])
    pushers = heuristic_pushers(seed)
    g = 1
    while (d / f"gen{g}_balancer.pt").exists():
        b = load_policy(d / f"gen{g}_balancer.pt")
        gp = d / f"gen{g}_guardian.pt"
        teams.append((f"team g{g}", b, load_policy(gp) if gp.exists() else FixedGuardian(0)))
        if st["n_pushers"] == 1:
            pushers.append((f"pusher g{g}", load_policy(d / f"gen{g}_pusher.pt")))
        else:
            from train import _MultiSeat
            seats = [load_policy(d / f"gen{g}_pusher_{j}.pt") for j in range(st["n_pushers"])]
            pushers.append((f"pushers g{g}", _MultiSeat(seats, f"pushers g{g}")))
        g += 1
    return {"teams": teams, "pushers": pushers}


def play(team: Tuple[str, object, object], pusher: Tuple[str, object], cfg: GameConfig, waves: np.ndarray,
         episodes: int = 48, seed: int = EVAL_SEED, record: bool = False, sensor_attack=None) -> Dict[str, pd.DataFrame]:
    """Play ``episodes`` games of one team against one pusher (all seats).

    Args:
        team (Tuple[str, object, object]): (name, balancer, guardian).
        pusher (Tuple[str, object]): (name, policy).
        cfg (GameConfig): Game.
        waves (np.ndarray): Push vocabulary.
        episodes (int): Number of games (played in one batch).
        seed (int): Held-out seed.
        record (bool): Keep traces.
        sensor_attack: Optional W5 sensor-spoofing policy.

    Returns:
        Dict[str, pd.DataFrame]: Runner output.
    """
    for k, pol in enumerate([team[1], team[2], pusher[1]]):
        reseed(pol, seed + 7919 * k)
    runner = GameRunner(cfg, waves, episodes, seed, perception=True)
    return runner.run([team[1]], [team[2]], [pusher[1]], np.ones(1), np.ones(1), episodes=episodes, record=record,
                      sensor_attack=sensor_attack)


def reseed(policy, seed: int) -> None:
    """Restart the sampling RNG of a policy (and of the seats of a multi-pusher snapshot).

    Every pairing is then played with the same random numbers whatever the evaluation order.

    Args:
        policy: Any policy object.
        seed (int): Seed.
    """
    if hasattr(policy, "seats"):
        for j, s in enumerate(policy.seats):
            reseed(s, seed + j)
    elif hasattr(policy, "reseed"):
        policy.reseed(seed)
    elif hasattr(policy, "rng"):                       # random heuristic pusher
        policy.rng = np.random.RandomState(seed)


def summarise(df: pd.DataFrame) -> dict:
    """Outcome statistics of a batch of episodes.

    Args:
        df (pd.DataFrame): Episodes.

    Returns:
        dict: fall rate, survival, length, assist fraction, launches, team return, x-failures.
    """
    return dict(fall=float(df.fell.mean()), survival=float(1 - df.fell.mean()), length=float(df.length.mean()),
                assist=float(df.assist_frac.mean()), launches=float(df.launches.mean()),
                team_return=float(df.team_return.mean()), fail_x=float(df.fail_x.mean()),
                max_theta=float(df.max_theta.mean()))


# --------------------------------------------------------------------------- #
# Cross-play and game theory
# --------------------------------------------------------------------------- #
def crossplay(variant: str = "main", seeds=SEEDS, episodes: int = 48) -> pd.DataFrame:
    """Team x pusher outcome matrices of every seed of a variant.

    Args:
        variant (str): Variant.
        seeds: Training seeds.
        episodes (int): Games per pair.

    Returns:
        pd.DataFrame: One row per (seed, team, pusher).
    """
    rows = []
    cfg = game_config(variant)
    waves = get_codebook(cfg.codebook)["waves"]
    for s in seeds:
        if not done(variant, s):
            continue
        pop = load_population(variant, s)
        t0 = time.time()
        for ti, team in enumerate(pop["teams"]):
            for pi, pusher in enumerate(pop["pushers"]):
                df = play(team, pusher, cfg, waves, episodes)["episodes"]
                rows.append(dict(variant=variant, seed=s, team_idx=ti, team=team[0], pusher_idx=pi,
                                 pusher=pusher[0], **summarise(df)))
        print(f"  crossplay {variant} s{s}: {len(pop['teams'])}x{len(pop['pushers'])} ({time.time() - t0:.0f}s)",
              flush=True)
    return pd.DataFrame(rows)


def game_theory(cp: pd.DataFrame) -> Dict[str, dict]:
    """Nash equilibrium, value and exploitability of each seed's cross-play matrix.

    Args:
        cp (pd.DataFrame): Output of :func:`crossplay`.

    Returns:
        Dict[str, dict]: Per seed: matrix, team / pusher names, Nash mixtures, value,
        exploitability per snapshot.
    """
    out = {}
    for s, d in cp.groupby("seed"):
        A = d.pivot(index="team_idx", columns="pusher_idx", values="survival").to_numpy()
        teams = d.drop_duplicates("team_idx").sort_values("team_idx").team.tolist()
        pushers = d.drop_duplicates("pusher_idx").sort_values("pusher_idx").pusher.tolist()
        ne = solve_zero_sum(A)
        ex = exploitability(A)
        out[str(s)] = dict(matrix=A.tolist(), teams=teams, pushers=pushers, nash_team=ne["row"].tolist(),
                           nash_pusher=ne["col"].tolist(), value=ne["value"],
                           exploit_team=ex["team"].tolist(), exploit_pusher=ex["pusher"].tolist())
    return out


# --------------------------------------------------------------------------- #
# Final agents and reference opponents
# --------------------------------------------------------------------------- #
def final_agents(variant: str, seed: int) -> Dict[str, tuple]:
    """Last-generation team and pusher of one run.

    Args:
        variant (str): Variant.
        seed (int): Seed.

    Returns:
        Dict[str, tuple]: ``team`` (name, balancer, guardian), ``pusher`` (name, policy),
        ``codebook`` (str), ``gen`` (int).
    """
    pop = load_population(variant, seed)
    st = variant_settings(variant)
    return {"team": (f"{variant} s{seed}",) + tuple(pop["teams"][-1][1:]),
            "pusher": (f"{variant} s{seed}", pop["pushers"][-1][1]), "codebook": st["codebook"],
            "gen": len(pop["teams"]) - 2, "n_pushers": st["n_pushers"]}


def heuristic_teams() -> List[Tuple[str, object, object]]:
    """W1-style teams (balancer heuristic x guardian heuristic) plus the W3 DQN.

    Returns:
        List[Tuple[str, object, object]]: (name, balancer, guardian).
    """
    return [("W3 DQN, never assist", NetPolicy("balancer", w3_balancer_net(True)), FixedGuardian(0)),
            ("PD, never assist", PDBalancer(), FixedGuardian(0)),
            ("PD, always assist", PDBalancer(), FixedGuardian(1)),
            ("PD + XcoM rule", PDBalancer(), ThresholdGuardian()),
            ("PD + W1 risk model", PDBalancer(), RiskGuardian("w1")),
            ("PD + W2 LSTM risk", PDBalancer(), RiskGuardian("w2")),
            ("Minimax + XcoM rule", MinimaxBalancer(), ThresholdGuardian())]


def evaluate_baselines(seeds=SEEDS, episodes: int = 48) -> pd.DataFrame:
    """Learned agents vs W1-style heuristics, role by role.

    Teams: every heuristic team, the final learned teams, and the final learned balancer with
    heuristic guardians (isolates the guardian). Opponents: the three heuristic pushers and
    the final learned pushers of all seeds.

    Returns:
        pd.DataFrame: One row per (team, pusher).
    """
    cfg = game_config("main")
    waves = get_codebook("gan")["waves"]
    finals = [final_agents("main", s) for s in seeds if done("main", s)]
    teams = heuristic_teams()
    for f in finals:
        teams.append((f"learned team ({f['team'][0]})", f["team"][1], f["team"][2]))
        for gname, g in (("never", FixedGuardian(0)), ("always", FixedGuardian(1)), ("XcoM rule", ThresholdGuardian()),
                         ("W2 risk", RiskGuardian("w2"))):
            teams.append((f"learned balancer + {gname} ({f['team'][0]})", f["team"][1], g))
    pushers = heuristic_pushers() + [(f"learned pusher ({f['pusher'][0]})", f["pusher"][1]) for f in finals]
    rows = []
    for tm in teams:
        for pu in pushers:
            df = play(tm, pu, cfg, waves, episodes)["episodes"]
            rows.append(dict(team=tm[0], pusher=pu[0], **summarise(df)))
        print(f"  baselines: {tm[0]}", flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Ablations (common reference opponents)
# --------------------------------------------------------------------------- #
ABLATIONS = ("main", "nogan", "noperc", "linear", "noselfplay", "noguardian", "w3init")


def evaluate_ablations(variants=ABLATIONS, seeds=SEEDS, episodes: int = 48) -> pd.DataFrame:
    """Final team of each variant vs reference pushers; final pusher vs reference teams.

    Reference pushers: the three heuristics and the final main pushers (GAN vocabulary).
    Reference teams: PD + XcoM rule and the final main teams. A pusher always plays with its
    own vocabulary (pulses for ``nogan``).

    Returns:
        pd.DataFrame: One row per (variant, seed, side, opponent).
    """
    cfg = game_config("main")
    gan = get_codebook("gan")["waves"]
    mains = [final_agents("main", s) for s in seeds if done("main", s)]
    ref_p = heuristic_pushers() + [(f"main pusher s{m['pusher'][0][-2:]}", m["pusher"][1]) for m in mains]
    ref_t = [("PD + XcoM rule", PDBalancer(), ThresholdGuardian())] + [(f"main team {m['team'][0]}",) + m["team"][1:]
                                                                      for m in mains]
    rows = []
    for v in variants:
        for s in seeds:
            if not done(v, s):
                continue
            f = final_agents(v, s)
            own = get_codebook(f["codebook"])["waves"]
            for pu in ref_p:
                df = play(f["team"], pu, cfg, gan, episodes)["episodes"]
                rows.append(dict(variant=v, seed=s, side="team", opponent=pu[0], **summarise(df)))
            for tm in ref_t:
                df = play(tm, f["pusher"], cfg, own, episodes)["episodes"]
                rows.append(dict(variant=v, seed=s, side="pusher", opponent=tm[0], **summarise(df)))
            print(f"  ablation {v} s{s}", flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Scalability (number of pushers)
# --------------------------------------------------------------------------- #
def coordination(launches: pd.DataFrame, L: int = 32) -> dict:
    """Coordination statistics of several pushers from their launch log.

    Args:
        launches (pd.DataFrame): Recorded launches (``seat``, ``t``, ``direction``, episode id implicit
            through ``team``; one batch = one game per slot, so rows are grouped by consecutive time).
        L (int): Push length (steps).

    Returns:
        dict: share of launches that overlap another seat's push, and the share of overlapping pairs
        pushing in the same direction.
    """
    if launches.empty or launches.seat.nunique() < 2:
        return dict(overlap=np.nan, same_dir=np.nan)
    over, same, tot = 0, 0, 0
    for g, d in launches.groupby("game"):
        d = d.sort_values("t")
        for _, r in d.iterrows():
            others = d[(d.seat != r.seat) & (np.abs(d.t - r.t) < L)]
            tot += 1
            if len(others):
                over += 1
                same += int((others.direction == r.direction).any())
    return dict(overlap=over / max(tot, 1), same_dir=same / max(over, 1))


def evaluate_scalability(seeds=SEEDS, episodes: int = 48) -> pd.DataFrame:
    """1, 2 and 3 pushers sharing the push budget.

    Returns:
        pd.DataFrame: For each N and seed: own self-play outcome, outcome of the main team against
        the N-pusher team, coordination statistics and compute cost per environment step.
    """
    rows = []
    waves = get_codebook("gan")["waves"]
    mains = {s: final_agents("main", s) for s in seeds if done("main", s)}
    for N, v in ((1, "main"), (2, "pushers2"), (3, "pushers3")):
        for s in seeds:
            if not done(v, s):
                continue
            f = final_agents(v, s)
            cfg = game_config(v)
            res = play(f["team"], f["pusher"], cfg, waves, episodes, record=True)
            row = dict(n_pushers=N, seed=s, opponent="own team", **summarise(res["episodes"]))
            row.update(coordination(_tag_games(res["launches"])))
            summ = json.load(open(RUNS_ROOT / f"{v}_s{s}" / "summary.json"))
            conf = json.load(open(RUNS_ROOT / f"{v}_s{s}" / "config.json"))
            row["ms_per_1k_steps"] = 1000 * summ["train_time_s"] / (2 * conf["gens"] * conf["steps"]) * 1000
            rows.append(row)
            if s in mains:
                res2 = play(mains[s]["team"], f["pusher"], cfg, waves, episodes)
                rows.append(dict(n_pushers=N, seed=s, opponent="main team (1-pusher training)",
                                 **summarise(res2["episodes"])))
            print(f"  scalability N={N} s{s}", flush=True)
    return pd.DataFrame(rows)


def _tag_games(launches: pd.DataFrame) -> pd.DataFrame:
    """Add a game id (slot x episode index of the slot) to a launch log.

    Args:
        launches (pd.DataFrame): Launch log with ``slot`` and ``ep``.

    Returns:
        pd.DataFrame: Copy with a ``game`` column.
    """
    d = launches.copy()
    d["game"] = d["slot"] * 1000 + d["ep"]
    return d


# --------------------------------------------------------------------------- #
# Robustness and generalisation
# --------------------------------------------------------------------------- #
SHIFTS = {
    "nominal": {},
    "pole 0.7x shorter": {"half_length": 0.35},
    "pole 1.5x longer": {"half_length": 0.75},
    "pole 2x heavier": {"mass_pole": 0.2},
    "cart force 0.8x": {"force_mag": 8.0},
    "sensor noise 4x": {"noise_frac": 0.02},
    "pushes 1.25x stronger": {"push_peak": 1.0},
}


def shifted_config(shift: dict) -> GameConfig:
    """Main game with one parameter changed.

    Args:
        shift (dict): Overrides of ``PoleParams`` or ``GameConfig`` fields.

    Returns:
        GameConfig: Shifted game.
    """
    cfg = game_config("main")
    for k, v in shift.items():
        if hasattr(cfg.pole, k):
            setattr(cfg.pole, k, v)
        else:
            setattr(cfg, k, v)
    return cfg


def w5_attacker():
    """The selected W5 WGAN-GP sensor-spoofing attacker as a closed-loop policy."""
    from w5.w5_common import load_attacker
    from w1.dataset import ROOT_DIR
    return load_attacker(ROOT_DIR / "checkpoints" / "workshop5" / "gan_wgan_best.pt")[0]


def evaluate_robustness(seeds=SEEDS, episodes: int = 48) -> pd.DataFrame:
    """Distribution shifts and the W5 attacker, for the final teams and reference teams.

    Teams: final main teams, PD + XcoM rule, the W3 DQN. Opponents: no pusher, the Minimax
    heuristic and the final main pusher of the same seed.

    Returns:
        pd.DataFrame: One row per (team, condition, opponent).
    """
    gan = get_codebook("gan")["waves"]
    rows = []
    mains = [final_agents("main", s) for s in seeds if done("main", s)]
    teams = [(f"learned team {m['team'][0]}",) + m["team"][1:] for m in mains] + [
        ("PD + XcoM rule", PDBalancer(), ThresholdGuardian())]
    for ti, tm in enumerate(teams):
        own_p = mains[ti]["pusher"] if ti < len(mains) else mains[0]["pusher"]
        opps = [("no pusher", RandomPusher(p=0.0)), ("Minimax", MinimaxPusher()), ("learned pusher", own_p[1])]
        for cname, shift in SHIFTS.items():
            cfg = shifted_config(shift)
            for on, op in opps:
                df = play(tm, (on, op), cfg, gan, episodes)["episodes"]
                rows.append(dict(team=tm[0], condition=cname, opponent=on, **summarise(df)))
        # W5 sensor-spoofing attacker (unseen adversary type), with and without pushes
        for on, op in opps[:2]:
            df = play(tm, (on, op), game_config("main"), gan, episodes, sensor_attack=w5_attacker())["episodes"]
            rows.append(dict(team=tm[0], condition="W5 sensor attacker", opponent=on, **summarise(df)))
        print(f"  robustness {tm[0]}", flush=True)
    return pd.DataFrame(rows)


def train_exploiter(team: Tuple[str, object, object], steps: int = 400_000, seed: int = 123) -> pd.DataFrame:
    """Train a fresh pusher (PPO) against one frozen team: exploitability outside the population.

    Args:
        team (Tuple[str, object, object]): Frozen team.
        steps (int): Environment steps.
        seed (int): Seed.

    Returns:
        pd.DataFrame: Training episodes (fall rate over time).
    """
    from agents.roles import make_learner
    from environment.rollout import Learners
    cfg = game_config("main")
    waves = get_codebook("gan")["waves"]
    pus = make_learner("pusher", 1 + 2 * len(waves), 32, seed=seed)
    runner = GameRunner(cfg, waves, 32, seed)
    res = runner.run([team[1]], [team[2]], [None], np.ones(1), np.ones(1), steps=steps,
                     learners=Learners(pushers=[pus]))
    df = res["episodes"].assign(team=team[0], step=np.cumsum(res["episodes"].length))
    final = play(team, ("exploiter", NetPolicy("pusher", pus.frozen_copy(), stochastic=True)), cfg, waves, 96)["episodes"]
    df.attrs["final"] = summarise(final)
    return df


def evaluate_exploiters(seeds=SEEDS) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Exploiters against the final team of each seed, generation-1 team and the heuristic team.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: training curves and final outcomes.
    """
    curves, finals = [], []
    targets = []
    for s in seeds:
        if done("main", s):
            pop = load_population("main", s)
            targets.append((f"final team s{s}",) + tuple(pop["teams"][-1][1:]))
            if s == seeds[0]:
                targets.append((f"team g1 s{s}",) + tuple(pop["teams"][2][1:]))
    targets.append(("PD + XcoM rule", PDBalancer(), ThresholdGuardian()))
    for tm in targets:
        df = train_exploiter(tm)
        curves.append(df)
        finals.append(dict(team=tm[0], **df.attrs["final"]))
        print(f"  exploiter vs {tm[0]}: fall {df.attrs['final']['fall']:.2f}", flush=True)
    return pd.concat(curves, ignore_index=True), pd.DataFrame(finals)


def unseen_gan_codebook(seed: int = 2024) -> np.ndarray:
    """Eight GAN prototypes from latent codes never used to build the training vocabulary (cached).

    Args:
        seed (int): Seed of the new latent codes.

    Returns:
        np.ndarray: ``(8, 32)`` waveforms.
    """
    from environment.codebook import build_codebook
    path = CKPT_ROOT / f"codebook_gan_unseen_s{seed}.npz"
    if not path.exists():
        cb = build_codebook("gan", seed=seed)
        np.savez(path, **cb)
    return np.load(path)["waves"]


def evaluate_generalization(seeds=SEEDS, episodes: int = 48) -> pd.DataFrame:
    """Final teams against pushes from vocabularies never seen in training.

    Vocabularies: ``gan`` (training), ``gan_unseen`` (8 new GAN samples), ``library`` (the GAN's
    training data), ``pulse`` (rectangular). Opponents: Random, Greedy, Minimax and the final
    learned pusher (which then plays with unfamiliar shapes).

    Returns:
        pd.DataFrame: One row per (team, vocabulary, opponent).
    """
    vocab = {"gan (training)": get_codebook("gan")["waves"],
             "gan (unseen samples)": unseen_gan_codebook(),
             "library (real shapes)": get_codebook("library")["waves"],
             "pulse (primitive)": get_codebook("pulse")["waves"]}
    rows = []
    mains = [final_agents("main", s) for s in seeds if done("main", s)]
    teams = [(f"learned team {m['team'][0]}",) + m["team"][1:] for m in mains] + [
        ("PD + XcoM rule", PDBalancer(), ThresholdGuardian())]
    for ti, tm in enumerate(teams):
        own = mains[min(ti, len(mains) - 1)]["pusher"]
        for vn, w in vocab.items():
            for pn, pol in heuristic_pushers() + [("learned pusher", own[1])]:
                df = play(tm, (pn, pol), game_config("main"), w, episodes)["episodes"]
                rows.append(dict(team=tm[0], vocabulary=vn, opponent=pn, **summarise(df)))
        print(f"  generalization {tm[0]}", flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Strategy evolution and failure analysis (traces)
# --------------------------------------------------------------------------- #
def evaluate_strategy(seeds=SEEDS, episodes: int = 64) -> Dict[str, pd.DataFrame]:
    """Traces of every generation: pushers against a fixed reference team and against their
    contemporary team; guardians and balancers through per-step traces.

    Returns:
        Dict[str, pd.DataFrame]: ``launches``, ``steps``, ``episodes`` with seed / generation columns.
    """
    cfg = game_config("main")
    waves = get_codebook("gan")["waves"]
    L, S, E = [], [], []
    ref = ("PD + XcoM rule", PDBalancer(), ThresholdGuardian())
    for s in seeds:
        if not done("main", s):
            continue
        pop = load_population("main", s)
        n_gen = len(pop["teams"]) - 2
        for g in range(1, n_gen + 1):
            team_g, pusher_g = pop["teams"][g + 1], pop["pushers"][g + 2]
            for opp_name, team in (("reference team", ref), ("contemporary team", team_g)):
                res = play(team, pusher_g, cfg, waves, episodes, record=True)
                for k, df in (("launches", res["launches"]), ("steps", res["steps"]), ("episodes", res["episodes"])):
                    df = df.assign(seed=s, gen=g, matchup=f"pusher g{g} vs {opp_name}")
                    {"launches": L, "steps": S, "episodes": E}[k].append(df)
            # the generation-g team against the strongest heuristic pusher (guardian / balancer traces)
            res = play(team_g, ("Minimax", MinimaxPusher()), cfg, waves, episodes, record=True)
            S.append(res["steps"].assign(seed=s, gen=g, matchup=f"team g{g} vs Minimax"))
            E.append(res["episodes"].assign(seed=s, gen=g, matchup=f"team g{g} vs Minimax"))
            L.append(res["launches"].assign(seed=s, gen=g, matchup=f"team g{g} vs Minimax"))
        print(f"  strategy traces s{s}", flush=True)
    return {"launches": pd.concat(L, ignore_index=True), "steps": pd.concat(S, ignore_index=True),
            "episodes": pd.concat(E, ignore_index=True)}


@torch.no_grad()
def policy_maps(seed: int = 42, n: int = 41) -> pd.DataFrame:
    """Balancer P(push right) and guardian P(assist) on a (theta, theta_dot) grid, per generation.

    The guardian needs a 16-step window: the grid state is held constant over the window
    (quasi-static reading), the cart is centred and at rest.

    Returns:
        pd.DataFrame: grid values per generation and role.
    """
    from environment.perception import Perception
    from environment.push_balance import PushBalanceEnv
    pop = load_population("main", seed)
    th = np.linspace(-0.2, 0.2, n)
    om = np.linspace(-1.5, 1.5, n)
    TH, OM = np.meshgrid(th, om)
    obs = np.stack([np.zeros(TH.size), np.zeros(TH.size), TH.ravel(), OM.ravel()], axis=1).astype(np.float32)
    perc = Perception(len(obs))
    perc.buf.W[:, :, :4] = obs[:, None, :]
    perc.buf.W[:, :, 4] = 0.5
    P = perc.compute()
    env = PushBalanceEnv(len(obs), game_config("main"), get_codebook("gan")["waves"])
    rows = []
    idx = np.arange(len(obs))
    for g in range(1, len(pop["teams"]) - 1):
        name, b, gd = pop["teams"][g + 1]
        # action probabilities of the stochastic policies (softmax of the actors' logits)
        pr_b = torch.softmax(b.net(torch.as_tensor(b.obs(P, env, idx), dtype=torch.float32)), dim=1)[:, 1].numpy()
        pr_g = torch.softmax(gd.net(torch.as_tensor(gd.obs(P, env, idx), dtype=torch.float32)), dim=1)[:, 1].numpy()
        rows.append(pd.DataFrame(dict(gen=g, theta=TH.ravel(), theta_dot=OM.ravel(), push_right=pr_b, assist=pr_g,
                                      risk=P["risk"])))
    return pd.concat(rows, ignore_index=True)


# --------------------------------------------------------------------------- #
# Entry point (other parts are added below)
# --------------------------------------------------------------------------- #
def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", default="all")
    ap.add_argument("--variant", default="main")
    ap.add_argument("--episodes", type=int, default=48)
    a = ap.parse_args()
    torch.set_num_threads(1)
    RESULTS.mkdir(parents=True, exist_ok=True)
    parts = [a.part] if a.part != "all" else ["crossplay", "baselines", "ablations", "scalability", "robustness",
                                                "exploiters", "generalize", "strategy", "rehab"]
    for part in parts:
        t0 = time.time()
        if part == "crossplay":
            variants = [a.variant] if a.part == "crossplay" else ["main"]
            for v in variants:
                cp = crossplay(v, episodes=a.episodes)
                cp.to_csv(RESULTS / f"crossplay_{v}.csv", index=False)
                json.dump(game_theory(cp), open(RESULTS / f"gametheory_{v}.json", "w"), indent=1)
        elif part == "baselines":
            evaluate_baselines(episodes=a.episodes).to_csv(RESULTS / "baselines.csv", index=False)
        elif part == "ablations":
            evaluate_ablations(episodes=a.episodes).to_csv(RESULTS / "ablations.csv", index=False)
        elif part == "scalability":
            evaluate_scalability(episodes=a.episodes).to_csv(RESULTS / "scalability.csv", index=False)
        elif part == "robustness":
            evaluate_robustness(episodes=a.episodes).to_csv(RESULTS / "robustness.csv", index=False)
        elif part == "exploiters":
            curves, finals = evaluate_exploiters()
            curves.to_csv(RESULTS / "exploiter_curves.csv", index=False)
            finals.to_csv(RESULTS / "exploiters.csv", index=False)
        elif part == "generalize":
            evaluate_generalization(episodes=a.episodes).to_csv(RESULTS / "generalization.csv", index=False)
        elif part == "strategy":
            tr = evaluate_strategy()
            for k, df in tr.items():
                df.to_csv(RESULTS / f"strategy_{k}.csv.gz", index=False)
            policy_maps().to_csv(RESULTS / "policy_maps.csv.gz", index=False)
        elif part == "rehab":
            from evaluation.rehab_eval import evaluate_rehab
            out = evaluate_rehab()
            for k, df in out.items():
                df.to_csv(RESULTS / (f"rehab_{k}.csv.gz" if k in ("patients", "steps") else f"rehab_{k}.csv"),
                          index=False)
        print(f"[evaluate] {part} done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
