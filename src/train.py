"""
Multi-agent self-play training of the Push-and-Balance game.

Machine Learning - Final Project (Team 5: Multi-Agent Game Playing)

Training scheme (fictitious self-play with best responses, in the spirit of PSRO / RARL)
---------------------------------------------------------------------------------------
Generation 0 is what earlier workshops left us: the **W3 DQN** as balancer, a guardian that
never assists, and the **W1-style heuristic pushers** (random, greedy, minimax look-ahead) that
use the **GAN push vocabulary** (W5/W6). Each later generation k has two phases:

1. **Pusher phase** - the pusher learner (continuing from generation k-1) trains against teams
   drawn from the *team pool* {team_0, ..., team_{k-1}} plus the heuristic team
   (PD balancer + XcoM-rule guardian): 50 % the latest team, 50 % uniformly the others.
2. **Team phase** - the balancer and the guardian learn *together* (shared team reward) against
   pushers drawn from the *pusher pool* {heuristic pushers, pusher_1, ..., pusher_k}: 50 % the
   newest pusher, 50 % the others.

After each phase the learners are frozen into the pools, so every agent keeps meeting
"increasingly skilled versions" of its opponents while not forgetting the older ones
(Heinrich and Silver, 2016; Lanctot et al., 2017). The learners are on-policy PPO actor-critics
(``agents/ppo.py``); their trajectory buffers are emptied at the start of every phase because the
opponents' policies changed (non-stationarity). Exploration comes from the stochastic policies
(the ``eps`` schedule below is only used by the DQN learners of the pilot study).

Ablations (``--variant``)
-------------------------
* ``main``        - everything above (GAN vocabulary, W2/W4 perception, guardian, self-play).
* ``nogan``       - pushers use rectangular pulses instead of the GAN vocabulary.
* ``noperc``      - guardian and pusher see the raw reading instead of the W2 / W4 features.
* ``linear``      - guardian and pusher use linear Q-functions (no hidden layer).
* ``noselfplay``  - every phase trains against the generation-0 opponents only.
* ``noguardian``  - the guardian never assists (2-agent game).
* ``w3init``      - the balancer's actor starts from the W3 DQN (Boltzmann policy Q / T) instead of
                    random weights of the same W3 architecture (transfer ablation).
* ``pushersN``    - N pusher agents share the push budget (scalability), e.g. ``pushers2``.

Usage
-----
    python src/train.py --variant main --seed 42
    python src/train.py --variant nogan --seed 42 --gens 4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agents.heuristics import (FixedGuardian, GreedyPusher, MinimaxPusher, PDBalancer,  # noqa: E402
                               RandomPusher, ThresholdGuardian)
from agents.roles import NetPolicy, make_learner, save_policy, w3_balancer_net  # noqa: E402
from environment.codebook import get_codebook  # noqa: E402
from environment.push_balance import GameConfig  # noqa: E402
from environment.rollout import GameRunner, Learners  # noqa: E402
from w1.dataset import ROOT_DIR  # noqa: E402

CKPT_ROOT = ROOT_DIR / "checkpoints" / "final"
RUNS_ROOT = ROOT_DIR / "runs" / "final"
DEFAULTS = dict(gens=6, steps=200_000, n_envs=32, updates=1)


def variant_settings(variant: str) -> dict:
    """Switches of an experiment variant.

    Args:
        variant (str): Variant name (see module docstring).

    Returns:
        dict: ``codebook``, ``perception``, ``linear``, ``selfplay``, ``guardian``, ``n_pushers``.
    """
    s = dict(codebook="gan", perception=True, linear=False, selfplay=True, guardian=True, n_pushers=1,
             pretrained=False)
    if variant == "w3init":
        s["pretrained"] = True
    elif variant == "nogan":
        s["codebook"] = "pulse"
    elif variant == "noperc":
        s["perception"] = False
    elif variant == "linear":
        s["linear"] = True
    elif variant == "noselfplay":
        s["selfplay"] = False
    elif variant == "noguardian":
        s["guardian"] = False
    elif variant.startswith("pushers"):
        s["n_pushers"] = int(variant[len("pushers"):])
    elif variant != "main":
        raise ValueError(variant)
    return s


def eps_schedule(gen: int):
    """Exploration per role as a function of the training progress of a phase.

    Args:
        gen (int): Generation (exploration is larger in the first generation).

    Returns:
        Callable[[str, float], float]: ``eps(role, progress)``.
    """
    start = {"balancer": 0.05, "guardian": 0.30 if gen == 1 else 0.15, "pusher": 0.30 if gen == 1 else 0.15}
    end = {"balancer": 0.01, "guardian": 0.02, "pusher": 0.05}

    def eps(role: str, prog: float) -> float:
        p = min(1.0, prog / 0.7)
        return start[role] + p * (end[role] - start[role])
    return eps


def pool_weights(n: int, newest_share: float = 0.5) -> np.ndarray:
    """Sampling weights: ``newest_share`` for the last member, the rest uniform.

    Args:
        n (int): Pool size.
        newest_share (float): Probability of the newest member.

    Returns:
        np.ndarray: Weights (sum 1).
    """
    if n == 1:
        return np.ones(1)
    w = np.full(n, (1 - newest_share) / (n - 1))
    w[-1] = newest_share
    return w


def train(variant: str = "main", seed: int = 42, gens: int = DEFAULTS["gens"], steps: int = DEFAULTS["steps"],
          n_envs: int = DEFAULTS["n_envs"], updates: int = DEFAULTS["updates"], cfg: GameConfig | None = None,
          verbose: bool = True) -> Path:
    """Run self-play training of one variant and seed.

    Args:
        variant (str): Experiment variant.
        seed (int): Seed (networks, replay, games).
        gens (int): Generations after generation 0.
        steps (int): Environment steps per phase.
        n_envs (int): Parallel games.
        updates (int): Gradient steps per learner per vector step.
        cfg (GameConfig | None): Game parameters (defaults if None).
        verbose (bool): Print progress.

    Returns:
        Path: Run directory (logs).
    """
    st = variant_settings(variant)
    cfg = cfg or GameConfig()
    cfg.codebook, cfg.n_pushers = st["codebook"], st["n_pushers"]
    name = f"{variant}_s{seed}"
    ck_dir, run_dir = CKPT_ROOT / name, RUNS_ROOT / name
    ck_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(seed)
    torch.manual_seed(seed)
    waves = get_codebook(cfg.codebook)["waves"]
    n_act_p = 1 + 2 * len(waves)
    perc = st["perception"]
    json.dump(dict(variant=variant, seed=seed, gens=gens, steps=steps, n_envs=n_envs, updates=updates,
                   settings=st, game=cfg.to_dict()), open(run_dir / "config.json", "w"), indent=2)

    # ---------------- generation 0 -------------------------------------------
    team_pool = [(NetPolicy("balancer", w3_balancer_net(True), name="W3 DQN"), FixedGuardian(0)),
                 (PDBalancer(), ThresholdGuardian() if st["guardian"] else FixedGuardian(0))]
    team_names = ["gen0 (W3 DQN)", "heuristic (PD + XcoM)"]
    push_pool = [RandomPusher(seed=seed), GreedyPusher(), MinimaxPusher()]
    push_names = ["Random", "Greedy", "Minimax"]
    gen0_teams, gen0_pushers = list(team_pool), list(push_pool)

    bal = make_learner("balancer", 2, n_envs, pretrained=st["pretrained"], seed=seed)
    grd = (make_learner("guardian", 2, n_envs, perception=perc, linear=st["linear"], seed=seed + 1)
           if st["guardian"] else None)
    pus = [make_learner("pusher", n_act_p, n_envs, perception=perc, linear=st["linear"], seed=seed + 2 + j)
           for j in range(cfg.n_pushers)]
    runner = GameRunner(cfg, waves, n_envs, seed, perception=perc)
    logs, t_start = [], time.time()

    def run_phase(gen: int, phase: str) -> pd.DataFrame:
        """Train one side for ``steps`` environment steps and return its episode log."""
        if phase == "pusher":
            teams = team_pool if st["selfplay"] else gen0_teams
            w = pool_weights(len(teams)) if st["selfplay"] else np.ones(len(teams))
            for p in pus:
                p.reset_buffers()
            L = Learners(pushers=list(pus), eps=eps_schedule(gen), updates_per_step=updates)
            res = runner.run([t[0] for t in teams], [t[1] for t in teams], push_pool, w, np.ones(len(push_pool)),
                             steps=steps, learners=L, log_every=256 if verbose else 0,
                             tag=f"[{name} g{gen} pusher]")
            opp = [team_names[i] if st["selfplay"] else ["gen0 (W3 DQN)", "heuristic (PD + XcoM)"][i]
                   for i in res["episodes"].team]
        else:
            pushers = push_pool if st["selfplay"] else gen0_pushers
            w = pool_weights(len(pushers)) if st["selfplay"] else np.ones(len(pushers))
            bal.reset_buffers()
            if grd is not None:
                grd.reset_buffers()
            L = Learners(balancer=bal, guardian=grd, pushers=[None] * cfg.n_pushers, eps=eps_schedule(gen),
                         updates_per_step=updates)
            fixed_g = [FixedGuardian(0)]                      # used only when the guardian is ablated
            res = runner.run([team_pool[0][0]], fixed_g, pushers, np.ones(1), w, steps=steps, learners=L,
                             log_every=256 if verbose else 0, tag=f"[{name} g{gen} team]")
            names = push_names if st["selfplay"] else ["Random", "Greedy", "Minimax"]
            opp = [names[i] for i in res["episodes"].pusher]
        df = res["episodes"].assign(gen=gen, phase=phase, opponent=opp, episode=np.arange(len(res["episodes"])),
                                    wall_s=time.time() - t_start)
        return df

    for gen in range(1, gens + 1):
        # 1. pusher best response ------------------------------------------------
        df = run_phase(gen, "pusher")
        logs.append(df)
        for j, p in enumerate(pus):
            suffix = "" if cfg.n_pushers == 1 else f"_{j}"
            save_policy(ck_dir / f"gen{gen}_pusher{suffix}.pt", p.q, "pusher", perc, st["linear"],
                        dict(gen=gen, variant=variant, seed=seed))
        if cfg.n_pushers == 1:
            push_pool.append(NetPolicy("pusher", pus[0].frozen_copy(), perc, name=f"pusher g{gen}", stochastic=True,
                                       seed=seed + 100 * gen))
            push_names.append(f"pusher g{gen}")
        else:
            # several pusher seats: the pool keeps the joint snapshot as one entry per seat
            from agents.roles import NetPolicy as NP
            push_pool.append(_MultiSeat([NP("pusher", p.frozen_copy(), perc, stochastic=True, seed=seed + 100 * gen + 10 + j)
                                         for j, p in enumerate(pus)], f"pushers g{gen}"))
            push_names.append(f"pushers g{gen}")
        # 2. team best response --------------------------------------------------
        df = run_phase(gen, "team")
        logs.append(df)
        save_policy(ck_dir / f"gen{gen}_balancer.pt", bal.q, "balancer", True, False,
                    dict(gen=gen, variant=variant, seed=seed))
        b_snap = NetPolicy("balancer", bal.frozen_copy(), name=f"balancer g{gen}", stochastic=True, seed=seed + 100 * gen + 1)
        if grd is not None:
            save_policy(ck_dir / f"gen{gen}_guardian.pt", grd.q, "guardian", perc, st["linear"],
                        dict(gen=gen, variant=variant, seed=seed))
            g_snap = NetPolicy("guardian", grd.frozen_copy(), perc, name=f"guardian g{gen}", stochastic=True,
                               seed=seed + 100 * gen + 2)
        else:
            g_snap = FixedGuardian(0)
        team_pool.append((b_snap, g_snap))
        team_names.append(f"team g{gen}")
        log = pd.concat(logs, ignore_index=True)
        log.to_csv(run_dir / "train_episodes.csv", index=False)
        if verbose:
            last = log[log.gen == gen]
            for ph in ("pusher", "team"):
                d = last[last.phase == ph]
                print(f"[{name}] gen {gen} {ph:6s} phase: {len(d)} episodes, fall {d.fell.mean():.2f}, "
                      f"assist {d.assist_frac.mean():.2f}, launches {d.launches.mean():.2f} "
                      f"({time.time() - t_start:.0f}s)", flush=True)
    json.dump(dict(train_time_s=time.time() - t_start, team_names=team_names, push_names=push_names),
              open(run_dir / "summary.json", "w"), indent=2)
    return run_dir


class _MultiSeat:
    """A joint snapshot of several pusher seats, used as one member of the pusher pool."""

    role = "pusher"

    def __init__(self, seats: list, name: str) -> None:
        self.seats, self.name = seats, name

    def act(self, P, env, idx, j: int = 0, eps: float = 0.0) -> np.ndarray:
        return self.seats[j].act(P, env, idx, j)


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="main")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gens", type=int, default=DEFAULTS["gens"])
    ap.add_argument("--steps", type=int, default=DEFAULTS["steps"], help="environment steps per phase")
    ap.add_argument("--n-envs", type=int, default=DEFAULTS["n_envs"])
    ap.add_argument("--updates", type=int, default=DEFAULTS["updates"])
    a = ap.parse_args()
    torch.set_num_threads(1)
    train(a.variant, a.seed, a.gens, a.steps, a.n_envs, a.updates)


if __name__ == "__main__":
    main()
