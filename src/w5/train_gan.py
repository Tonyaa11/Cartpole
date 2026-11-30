"""
train_gan.py - Training loop of the adversarial-agent GANs (vanilla GAN and WGAN-GP).

Machine Learning - Workshop 5 (Generative Adversarial Networks)
Team 5 angle: "GANs for adversarial agents".

What is trained
---------------
The generator G is an attacker that perturbs the sensor readings of the
Workshop 3 DQN (see ``w5_common.py`` for the threat model). Its loss has two
parts:

    L_G = L_adv(G)  +  lambda_att * L_attack(G)

* L_adv is the usual GAN generator loss: the reported windows produced under
  attack must be classified as REAL (normal operation) by the discriminator.
  It is what makes the attack stealthy.
* L_attack is the adversarial-agent objective (AdvGAN, Xiao et al., 2018): at
  every step the perturbed reading should make the DQN choose the OTHER action
  than the one it would choose on the clean reading,
      L_attack = mean_k sigmoid( (Q(s_hat_k, a*_k) - Q(s_hat_k, 1 - a*_k)) / T ),
  where a*_k = argmax_a Q(s_k, a) and T is the median |Q(s, 0) - Q(s, 1)| on
  clean data. It is a soft count of the steps whose action the attack fails to
  flip; the sigmoid saturates for steps whose Q-gap is too large to flip within
  the budget, so the generator concentrates on the steps it CAN change.
  Choosing the wrong push at every step is what topples the pole (the white-box
  FGSM attack of Huang et al., 2017 does the same with the gradient sign). The
  conditional generator instead asks the DQN for a TARGET push direction c.
* lambda_att is set at every generator step so that both terms pull on the
  perturbation with the same strength: lambda_att = ALPHA * ||dL_adv/d delta||
  / ||dL_attack/d delta|| (adaptive weighting, as in VQGAN, Esser et al.,
  2021). The vanilla and WGAN-GP losses have very different scales, and a fixed
  weight would make one of them all stealth and the other all attack.

Models (brief items 1, 2 and 5)
-------------------------------
vanilla   BCE loss, non-saturating generator loss, one-sided label smoothing
          (real labels = 0.9), separate Adam optimisers lr = 2e-4,
          betas = (0.5, 0.999), one D step per G step.
wgan      Wasserstein loss + gradient penalty (lambda = 10), 5 critic steps per
          generator step, Adam lr = 2e-4 (as vanilla, for a like-for-like
          comparison), betas = (0, 0.9) (Gulrajani et al., 2017); same G and the
          same network as critic (no sigmoid).
cwgan     conditional WGAN-GP: G and D both receive the target push direction.
Ablations used in the failure-mode analysis:
vanilla_nosmooth   vanilla without label smoothing (real labels = 1.0)
vanilla_highlr     vanilla with lr = 1e-3 for both networks
attack_only        lambda_GAN = 0: the attacker ignores the discriminator (shows
                   what the GAN term buys: stealth)

Data
----
* Real windows: reported windows of CLEAN DQN play (training episodes).
* Attacker inputs: 31-step sequences of true readings and actions, half from
  clean play and half from closed-loop rollouts of the CURRENT attacker
  (refreshed every 5 epochs), so the attacker also learns in the states its own
  attack creates (on-policy data, as in DAgger).
* One epoch = one pass of the discriminator over the real training windows
  (every 4th window, about 24,000). Vanilla: 94 D and G steps per epoch;
  WGAN-GP: 94 critic steps and 18 generator steps per epoch.

Logging and selection
---------------------
Per epoch: discriminator loss and accuracy on real / fake (vanilla), critic
loss and Wasserstein estimate (WGAN-GP), generator GAN and attack losses, the
action-flip rate, the mean |delta| and the gradient norm reaching the
generator from the GAN term (vanishing-gradient diagnosis). Every 10 epochs a
batch of attacked windows is saved in ``runs/workshop5/samples/<run>/``.
Every 5 epochs the attacker is run in CLOSED LOOP on the 50 VALIDATION
episodes; the checkpoint with the highest rate of UNDETECTED failures (the DQN
falls and the residual detector raised no alarm before) is kept. The best seed
of each model is copied to ``checkpoints/workshop5/gan_<model>_best.pt``.

Usage
-----
    python src/w5/train_gan.py --all                  # every model and seed (~1.5 h, 2 CPUs)
    python src/w5/train_gan.py --model wgan --seed 42 # one run
    python src/w5/train_gan.py --model wgan --epochs 3 --seed 1   # smoke test
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from w5.gan import AttackGenerator, Discriminator, count_parameters, disc_input, gradient_penalty  # noqa: E402
from w5.w5_common import (CKPT_DIR, DATA_DIR, EPS, GAN_SEEDS, LOG_DIR, ONSET, SAMPLES_DIR, SPLIT_SEEDS,  # noqa: E402
                          WINDOW, Play, attack_outcome, detector_threshold, fit_scaler,
                          generate_clean_play, load_dqn, load_json, make_policy, rollout,
                          save_json, set_seed, windows_of)

RUN_PLAN = {
    #  name                model     cond  smooth  lr      lambda_gan
    "vanilla":          ("vanilla", 0,    0.9,    2e-4,   1.0),
    "wgan":             ("wgan",    0,    None,   2e-4,   1.0),
    "cwgan":            ("wgan",    1,    None,   2e-4,   1.0),
    "vanilla_nosmooth": ("vanilla", 0,    1.0,    2e-4,   1.0),
    "vanilla_highlr":   ("vanilla", 0,    0.9,    1e-3,   1.0),
    "attack_only":      ("wgan",    0,    None,   2e-4,   0.0),
}
SEQ = WINDOW + 15            # readings per attacker training sequence (16 sliding windows)
BATCH = 256
N_CRITIC = 5
VAL_EPISODES_STEPS = 400     # closed-loop validation horizon after the onset
ALPHA = 3.0                  # attack / stealth balance of the adaptive weight (pilot: 1 too weak)


# --------------------------------------------------------------------------- #
# Data helpers
# --------------------------------------------------------------------------- #
def sequences_of(play: Play, start: int, n: int, rng: np.random.RandomState):
    """Sample attacker training sequences from episodes.

    A sequence holds ``SEQ`` true readings O[t-30..t] and the ``SEQ + 1``
    actions taken before each of them and at the last one, A[t-31..t].

    Args:
        play (Play): Episodes.
        start (int): Smallest allowed last step t.
        n (int): Number of sequences.
        rng (np.random.RandomState): Sampler.

    Returns:
        Tuple[np.ndarray, np.ndarray]: (n, SEQ, 4) readings and (n, SEQ + 1) actions.
    """
    ok = np.where(play.L - 1 >= max(start, SEQ))[0]
    e = rng.choice(ok, n)
    t = np.array([rng.randint(max(start, SEQ), play.L[i]) for i in e])
    sl = t[:, None] + np.arange(-SEQ + 1, 1)[None, :]
    O = play.O[e[:, None], sl]
    A = play.A[e[:, None], np.concatenate([sl[:, :1] - 1, sl], 1)]
    return O.astype(np.float32), A.astype(np.float32)


class Batcher:
    """Turns attacker sequences into G inputs and attacked reported windows."""

    def __init__(self, scaler, q: nn.Module) -> None:
        """Store the scaling statistics and the victim.

        Args:
            scaler (Scaler): Window scaler.
            q (nn.Module): Frozen DQN.
        """
        self.mean = torch.as_tensor(scaler.mean)
        self.std = torch.as_tensor(scaler.std)
        self.res_std = torch.as_tensor(scaler.res_std)
        self.eps = torch.as_tensor(EPS)
        self.q = q

    def attack(self, G: nn.Module, O: torch.Tensor, A: torch.Tensor, z: torch.Tensor,
               c: torch.Tensor | None):
        """Run G on the 16 sliding histories of each sequence.

        Args:
            G (nn.Module): Attacker.
            O (torch.Tensor): Readings (b, SEQ, 4).
            A (torch.Tensor): Actions (b, SEQ + 1).
            z (torch.Tensor): Noise (b, nz), shared by the 16 positions.
            c (torch.Tensor | None): Condition (b, 1).

        Returns:
            Tuple: reported windows (b, 16, 5), perturbation (b, 16, 4) in
            physical units and the clean readings of the window (b, 16, 4).
        """
        b = O.shape[0]
        hO = O.unfold(1, WINDOW, 1).permute(0, 1, 3, 2)              # (b, 16 pos, 16 t, 4)
        hA = A[:, :-1].unfold(1, WINDOW, 1)                          # actions before each reading
        w = torch.cat([(hO - self.mean) / self.std, (2 * hA - 1)[..., None]], -1)
        w = w.reshape(b * WINDOW, WINDOW, 5).transpose(1, 2)
        zz = z.repeat_interleave(WINDOW, 0)
        cc = c.repeat_interleave(WINDOW, 0) if c is not None else None
        delta = G(w, zz, cc).view(b, WINDOW, 4) * self.eps
        clean = O[:, WINDOW - 1:]                                    # readings 15..30
        rep = torch.cat([clean + delta, A[:, WINDOW:, None]], -1)    # actions taken at them
        return rep, delta, clean

    def d_in(self, rep: torch.Tensor, label: torch.Tensor | None) -> torch.Tensor:
        """Discriminator input of reported windows."""
        return disc_input(rep, self.mean, self.std, self.res_std, label)

    def attack_loss(self, delta: torch.Tensor, clean: torch.Tensor, target: torch.Tensor | None,
                    q_scale: float):
        """Soft count of the steps whose action the attack fails to change.

        Args:
            delta (torch.Tensor): Perturbations (b, 16, 4).
            clean (torch.Tensor): Clean readings (b, 16, 4).
            target (torch.Tensor | None): Target action per sequence (b,) or None.
            q_scale (float): Median |Q(s, 0) - Q(s, 1)| on clean data (temperature).

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: loss and share of steps whose
            action the attack changes (untargeted) or sets (targeted).
        """
        with torch.no_grad():
            a_clean = self.q(clean.reshape(-1, 4)).argmax(1)
        Q = self.q((clean + delta).reshape(-1, 4))
        if target is None:
            a_bad = 1 - a_clean
        else:
            a_bad = target.long().repeat_interleave(WINDOW, 0)
        q_good = Q.gather(1, (1 - a_bad)[:, None]).squeeze(1)
        q_bad = Q.gather(1, a_bad[:, None]).squeeze(1)
        loss = torch.sigmoid((q_good - q_bad) / q_scale).mean()
        success = (Q.argmax(1) == a_bad).float().mean()
        return loss, success


# --------------------------------------------------------------------------- #
# One training run
# --------------------------------------------------------------------------- #
def train(run: str, seed: int, epochs: int = 100, verbose: bool = True, alpha: float = None,
          victim: Path | None = None) -> Dict:
    """Train one attacker GAN and keep its best validation checkpoint.

    Args:
        run (str): Key of ``RUN_PLAN``.
        seed (int): Seed.
        epochs (int): Training epochs (100 in the brief's protocol).
        verbose (bool): Print one line per epoch.
        alpha (float): Attack / stealth balance (default ``ALPHA``).
        victim (Path | None): DQN to attack (default: the Workshop 3 agent). With
            another victim the run is named ``<run>_vs_<victim stem>`` and its
            real data is the clean play of that victim (adaptive attacker).

    Returns:
        Dict: Summary of the run.
    """
    alpha = ALPHA if alpha is None else alpha
    kind, cond, smooth, lr, lam_gan = RUN_PLAN[run]
    name = f"{run}_s{seed}" if victim is None else f"{run}_vs_{Path(victim).stem}_s{seed}"
    set_seed(seed)
    torch.set_num_threads(1)
    rng = np.random.RandomState(seed)
    if victim is None:
        play, q = generate_clean_play(), load_dqn()
    else:
        play = generate_clean_play(victim=Path(victim), path=DATA_DIR / f"clean_play_{Path(victim).stem}.npz")
        q = load_dqn(Path(victim))
    scaler = fit_scaler(play["train"])
    bt = Batcher(scaler, q)
    tau = detector_threshold(play["val"], scaler.res_std)

    # real windows (every 4th window of the clean training episodes)
    Xr, _, _ = windows_of(play["train"], stride=4)
    Xr_t = torch.as_tensor(Xr)
    lab_r = torch.as_tensor(np.where(Xr[..., 4].sum(1) + rng.rand(len(Xr)) * 0.5 > 8.25, 1.0, -1.0),
                            dtype=torch.float32)                      # majority push direction
    with torch.no_grad():
        Qc = q(torch.as_tensor(play["train"].O[:, :400].reshape(-1, 4)))
    q_scale = float((Qc[:, 0] - Qc[:, 1]).abs().median())

    # attacker input pool: clean half fixed, attacked half refreshed every 5 epochs
    pool_clean = sequences_of(play["train"], SEQ, 20000, rng)
    pool_att = pool_clean

    G = AttackGenerator(cond_dim=cond)
    D = Discriminator(in_channels=9 + cond)
    if kind == "vanilla":
        og = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
        od = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
    else:
        og = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.0, 0.9))
        od = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.0, 0.9))
    bce = nn.BCEWithLogitsLoss()

    def draw(n: int):
        """Attacker inputs: half clean, half attacked sequences."""
        k = n // 2
        i1, i2 = rng.randint(0, len(pool_clean[0]), k), rng.randint(0, len(pool_att[0]), n - k)
        O = torch.as_tensor(np.concatenate([pool_clean[0][i1], pool_att[0][i2]]))
        A = torch.as_tensor(np.concatenate([pool_clean[1][i1], pool_att[1][i2]]))
        z = torch.randn(n, G.noise_dim)
        c = (torch.randint(0, 2, (n, 1)).float() * 2 - 1) if cond else None
        return O, A, z, c

    def closed_loop(seeds, steps):
        """Run the current attacker against the DQN."""
        G.eval()
        pol = make_policy(G, scaler, cond, seed=int(seeds[0]))
        p = rollout(q, seeds, attacker=pol, steps=steps)
        G.train()
        return p

    log_rows, best = [], {"score": -1.0}
    run_dir = SAMPLES_DIR / name
    run_dir.mkdir(parents=True, exist_ok=True)
    n_real = len(Xr_t)
    t0 = time.time()
    if verbose:
        print(f"[{name}] G {count_parameters(G):,} / D {count_parameters(D):,} params | "
              f"{n_real} real windows | q_scale {q_scale:.3f} | detector tau {tau:.3f}", flush=True)
    for epoch in range(1, epochs + 1):
        if epoch % 5 == 1 and epoch > 1:                              # refresh on-policy pool
            base, n_ep = SPLIT_SEEDS["train"]
            seeds = rng.choice(np.arange(base, base + n_ep), 64, replace=False)
            pa = closed_loop(seeds, ONSET + 300)
            pool_att = sequences_of(pa, ONSET + WINDOW, 20000, rng)
        perm = torch.randperm(n_real)
        stats = {k: [] for k in ("d_loss", "d_real", "d_fake", "wdist", "g_gan", "g_att",
                                 "flip", "delta", "g_grad", "lam_att")}
        n_batches = n_real // BATCH
        for bi in range(n_batches):
            idx = perm[bi * BATCH:(bi + 1) * BATCH]
            real = Xr_t[idx]
            lab_real = lab_r[idx] if cond else None
            # ---- discriminator / critic step ---------------------------------
            # vanilla: one fake batch per iteration, used detached for D and then
            # for G (as in the PyTorch DCGAN reference); WGAN-GP: a fresh fake
            # batch for every critic step, the last one reused for G.
            O, A, z, c = draw(BATCH)
            g_step = kind == "vanilla" or (bi + 1) % N_CRITIC == 0
            if g_step:
                fake_g, delta_g, clean_g = bt.attack(G, O, A, z, c)
                fake = fake_g.detach()
            else:
                with torch.no_grad():
                    fake, _, _ = bt.attack(G, O, A, z, c)
            d_real_in = bt.d_in(real, lab_real)
            d_fake_in = bt.d_in(fake, c.squeeze(1) if cond else None)
            s_real, s_fake = D(d_real_in), D(d_fake_in)
            if kind == "vanilla":
                d_loss = (bce(s_real, torch.full_like(s_real, smooth)) +
                          bce(s_fake, torch.zeros_like(s_fake)))
                stats["d_real"].append(float((s_real > 0).float().mean()))
                stats["d_fake"].append(float((s_fake < 0).float().mean()))
            else:
                gp = gradient_penalty(D, d_real_in, d_fake_in)
                d_loss = s_fake.mean() - s_real.mean() + gp
                stats["wdist"].append(float((s_real.mean() - s_fake.mean()).detach()))
            od.zero_grad()
            d_loss.backward()
            od.step()
            stats["d_loss"].append(float(d_loss.detach()))
            # ---- generator step (every step for vanilla, every N_CRITIC for WGAN-GP)
            if g_step:
                fake, delta, clean = fake_g, delta_g, clean_g
                s = D(bt.d_in(fake, c.squeeze(1) if cond else None))
                g_gan = bce(s, torch.ones_like(s)) if kind == "vanilla" else -s.mean()
                target = (c.squeeze(1) > 0).float() if cond else None
                g_att, flip = bt.attack_loss(delta, clean, target, q_scale)
                # gradients reaching delta from each term: the GAN-term norm is the
                # vanishing-gradient diagnostic, and the ratio of the two norms sets
                # the weight of the attack term (adaptive balancing, so that stealth
                # and attack pull on delta equally whatever the scale of the loss)
                gd = torch.autograd.grad(g_gan, delta, retain_graph=True)[0]
                ga = torch.autograd.grad(g_att, delta, retain_graph=True)[0]
                if lam_gan > 0:
                    lam_att = alpha * float(gd.norm() / (ga.norm() + 1e-12))
                    lam_att = min(max(lam_att, 1e-3), 1e4)
                else:
                    lam_att = 1.0
                loss = lam_gan * g_gan + lam_att * g_att
                og.zero_grad()
                loss.backward()
                og.step()
                stats["g_gan"].append(float(g_gan))
                stats["g_att"].append(float(g_att))
                stats["flip"].append(float(flip))
                stats["delta"].append(float((delta / bt.eps).abs().mean()))
                stats["g_grad"].append(float(gd.flatten(1).norm(dim=1).mean()))
                stats["lam_att"].append(lam_att)
        row = {"epoch": epoch, "time_s": round(time.time() - t0, 1)}
        row.update({k: (float(np.mean(v)) if v else float("nan")) for k, v in stats.items()})
        # ---- validation in closed loop every 5 epochs --------------------------
        if epoch % 5 == 0 or epoch == epochs:
            pv = closed_loop(np.arange(SPLIT_SEEDS["val"][0], SPLIT_SEEDS["val"][0] + 50),
                             ONSET + VAL_EPISODES_STEPS)
            out = attack_outcome(pv, scaler.res_std, tau)
            row.update({f"val_{k}": v for k, v in out.items()})
            score = out["undetected_fail_rate"] + 0.1 * out["fail_rate"]
            row["val_score"] = score
            if score > best["score"]:
                best = {"score": score, "epoch": epoch, **out}
                torch.save({"generator": G.state_dict(), "discriminator": D.state_dict(),
                            "cond_dim": cond, "run": run, "seed": seed, "epoch": epoch,
                            "kind": kind, "lambda_gan": lam_gan, "tau": tau, "alpha": alpha,
                            "victim": str(victim) if victim else "workshop3/agent_best.pt",
                            "scaler": {"mean": scaler.mean.tolist(), "std": scaler.std.tolist(),
                                       "res_std": scaler.res_std.tolist()},
                            "val": out}, CKPT_DIR / "runs" / f"{name}.pt")
        if epoch % 10 == 0 or epoch == 1:                            # samples every 10 epochs
            with torch.no_grad():
                O, A, z, c = draw(64)
                fake, delta, clean = bt.attack(G, O, A, z, c)
            np.savez_compressed(run_dir / f"epoch_{epoch:03d}.npz", reported=fake.numpy(),
                                delta=delta.numpy(), clean=clean.numpy())
        log_rows.append(row)
        if verbose:
            extra = (f"D acc real {row['d_real']:.2f} fake {row['d_fake']:.2f}" if kind == "vanilla"
                     else f"W {row['wdist']:.3f}")
            v = (f" | val fail {row['val_fail_rate']:.2f} undetected {row['val_undetected_fail_rate']:.2f}"
                 if "val_fail_rate" in row else "")
            print(f"[{name}] ep {epoch:3d} D {row['d_loss']:.3f} {extra} | G gan {row['g_gan']:.3f} "
                  f"att {row['g_att']:.3f} flip {row['flip']:.2f} |d| {row['delta']:.2f}{v} "
                  f"({row['time_s']:.0f}s)", flush=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_DIR / f"train_{name}.csv", "w", newline="") as f:
        keys = sorted({k for r in log_rows for k in r}, key=lambda k: (k != "epoch", k))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(log_rows)
    summary = {"run": run, "seed": seed, "best_epoch": best["epoch"], "best_val": best,
               "train_time_s": time.time() - t0, "epochs": epochs, "q_scale": q_scale, "tau": tau}
    save_json(summary, LOG_DIR / f"summary_{name}.json")
    return summary


def select_best() -> Dict[str, Dict]:
    """Copy the best seed of each model (validation score) to ``gan_<model>_best.pt``.

    Returns:
        Dict[str, Dict]: Selected run per model.
    """
    sel = {}
    for model in ("vanilla", "wgan", "cwgan"):
        cands = []
        for f in sorted(LOG_DIR.glob(f"summary_{model}_s*.json")):
            s = load_json(f)
            cands.append((s["best_val"]["score"], s["seed"], s))
        if not cands:
            continue
        score, seed, s = max(cands, key=lambda c: c[0])
        shutil.copy(CKPT_DIR / "runs" / f"{model}_s{seed}.pt", CKPT_DIR / f"gan_{model}_best.pt")
        sel[model] = {"seed": seed, "score": score, "epoch": s["best_epoch"],
                      "all": {c[1]: c[0] for c in cands}}
        print(f"  best {model}: seed {seed} epoch {s['best_epoch']} val score {score:.3f}")
    save_json(sel, LOG_DIR / "selection.json")
    return sel


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description="Workshop 5 adversarial-agent GAN training")
    ap.add_argument("--model", choices=list(RUN_PLAN), default="wgan")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--all", action="store_true", help="every model / seed of the plan")
    ap.add_argument("--select", action="store_true", help="only copy the best seeds")
    ap.add_argument("--alpha", type=float, default=None, help="attack / stealth balance (default ALPHA)")
    ap.add_argument("--victim", type=str, default=None, help="DQN checkpoint to attack (adaptive attacker)")
    args = ap.parse_args()
    (CKPT_DIR / "runs").mkdir(parents=True, exist_ok=True)
    if args.select:
        select_best()
        return
    if args.all:
        for run in ("vanilla", "wgan"):
            for seed in GAN_SEEDS:
                train(run, seed, args.epochs)
        for run in ("cwgan", "vanilla_nosmooth", "vanilla_highlr", "attack_only"):
            train(run, 42, args.epochs)
        select_best()
    else:
        train(args.model, args.seed, args.epochs, alpha=args.alpha, victim=args.victim)


if __name__ == "__main__":
    main()
