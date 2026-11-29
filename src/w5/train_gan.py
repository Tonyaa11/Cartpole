"""
train_gan.py - Training loop for the vanilla GAN, WGAN-GP and conditional WGAN-GP.

Machine Learning - Workshop 5 (Generative Adversarial Networks)

Vanilla GAN (Goodfellow et al., 2014)
    min_G max_D  E[log D(x)] + E[log(1 - D(G(z)))]
    * binary cross-entropy, one D step then one G step per batch;
    * the generator uses the non-saturating loss -log D(G(z));
    * one-sided label smoothing: real targets = 0.9 (as required by the brief);
    * separate Adam optimisers, lr = 2e-4, betas = (0.5, 0.999) (DCGAN).

WGAN-GP (Arjovsky et al., 2017; Gulrajani et al., 2017)
    critic loss  = E[C(G(z))] - E[C(x)] + lambda * GP,   lambda = 10
    generator    = -E[C(G(z))]
    * n_critic = 5 critic steps for every generator step;
    * Adam, lr = 1e-4, betas = (0.0, 0.9) (the values of the WGAN-GP paper);
    * E[C(x)] - E[C(G(z))] is the estimate of the Wasserstein distance.

Conditional WGAN-GP (optional cGAN item)
    Same as WGAN-GP, but the generator receives the label (see ``gan.py``).

Logging and model selection
    * every epoch (one pass over the training windows): losses, discriminator
      accuracy on real / fake (vanilla), Wasserstein estimate and gradient
      penalty (WGAN), gradient norms reaching each network (to diagnose
      vanishing gradients) -> ``runs/workshop5/train_log_<run>.csv``;
    * every 10 epochs: 2,000 samples from a FIXED noise batch are scored on the
      VALIDATION windows (Frechet distance in the Workshop 2 feature space,
      physics residual, share of "danger" labels, diversity) and 64 of them are
      saved to ``runs/workshop5/samples/<run>/epoch_XXX.npz``;
    * the generator with the lowest validation Frechet distance is the run's
      best checkpoint (``checkpoints/workshop5/runs/<run>.pt``). The test windows
      are never used here.

Usage
-----
    python src/w5/train_gan.py --model vanilla --seed 42        # one run
    python src/w5/train_gan.py --model wgan --seed 7 --epochs 150
    python src/w5/train_gan.py --all                            # every run of the report
    python src/w5/train_gan.py --select-only                    # pick the best seed per model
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
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from w5.gan import (NOISE_DIM, ConditionalGenerator, Discriminator, Generator,  # noqa: E402
                    count_parameters, gradient_penalty)
from w5.w5_common import (CKPT_DIR, GAN_SEEDS, RUNS_DIR, SAMPLES_DIR, W2Features,  # noqa: E402
                          frechet_distance, from_gan_space, load_json, load_w5_data,
                          physics_residual, save_json, set_seed, step_scale_of, to_gan_space)

RUN_CKPT_DIR = CKPT_DIR / "runs"
N_EVAL = 2000          # generated samples scored every ``eval_every`` epochs
N_SAVED = 64           # samples saved to disk every ``eval_every`` epochs
DEFAULT_EPOCHS = 150   # the brief asks for 100+

DEFAULTS = {
    "vanilla": {"lr": 2e-4, "betas": (0.5, 0.999), "n_critic": 1},
    "wgan": {"lr": 1e-4, "betas": (0.0, 0.9), "n_critic": 5},
    "cwgan": {"lr": 1e-4, "betas": (0.0, 0.9), "n_critic": 5},
}


def run_name(model: str, seed: int, tag: str = "") -> str:
    """Name of one training run, e.g. ``wgan_s42`` or ``vanilla_nosmooth_s42``.

    Args:
        model (str): ``vanilla``, ``wgan`` or ``cwgan``.
        seed (int): Training seed.
        tag (str): Optional variant tag.

    Returns:
        str: Run name.
    """
    return f"{model}{'_' + tag if tag else ''}_s{seed}"


def grad_norm(model: nn.Module) -> float:
    """L2 norm of all the gradients currently stored in a model.

    Args:
        model (nn.Module): Network after ``backward``.

    Returns:
        float: Global gradient norm.
    """
    sq = [p.grad.detach().pow(2).sum() for p in model.parameters() if p.grad is not None]
    return float(torch.sqrt(torch.stack(sq).sum())) if sq else 0.0


@torch.no_grad()
def generate(gen: nn.Module, z: torch.Tensor, labels: torch.Tensor | None,
             conditional: bool) -> np.ndarray:
    """Generate windows in GAN space with the generator in eval mode.

    Args:
        gen (nn.Module): Generator.
        z (torch.Tensor): Noise batch.
        labels (torch.Tensor | None): Labels in {-1, +1} (conditional only).
        conditional (bool): Whether ``gen`` is a ConditionalGenerator.

    Returns:
        np.ndarray: Generated windows (n, 6, 16).
    """
    was_training = gen.training
    gen.eval()
    out = gen(z, labels) if conditional else gen(z)
    gen.train(was_training)
    return out.numpy()


def quality_snapshot(G: np.ndarray, data, feats: W2Features, F_val: np.ndarray,
                     step_scale: np.ndarray) -> Dict[str, float]:
    """Validation quality of a batch of generated samples (model selection).

    Args:
        G (np.ndarray): Generated windows in GAN space (n, 6, 16).
        data (W5Data): Data (for the scaling ranges).
        feats (W2Features): Frozen Workshop 2 feature extractor.
        F_val (np.ndarray): Workshop 2 features of the real validation windows.
        step_scale (np.ndarray): Typical real one-step change per variable.

    Returns:
        Dict[str, float]: Frechet distance, physics residual, danger share and
        diversity (mean distance to the batch centroid in feature space,
        relative to the same quantity on real windows).
    """
    X, y = from_gan_space(G, data.lo, data.hi)
    F, _ = feats(X)
    spread = np.linalg.norm(F - F.mean(0), axis=1).mean()
    spread_real = np.linalg.norm(F_val - F_val.mean(0), axis=1).mean()
    return {"val_fd": frechet_distance(F, F_val),
            "physics_residual": float(np.median(physics_residual(X, step_scale))),
            "danger_share": float(y.mean()),
            "diversity": float(spread / spread_real)}


def train(model: str, seed: int, epochs: int = DEFAULT_EPOCHS, batch_size: int = 128,
          eval_every: int = 10, label_smooth: float = 0.9, tag: str = "",
          lr: float | None = None) -> dict:
    """Train one generative model and keep its best generator.

    Args:
        model (str): ``vanilla``, ``wgan`` or ``cwgan``.
        seed (int): Seed (data order, noise and initialisation).
        epochs (int): Passes over the training windows (the brief asks 100+).
        batch_size (int): Real windows per critic / discriminator step.
        eval_every (int): Epochs between validation snapshots and saved samples.
        label_smooth (float): Target of real samples for the vanilla GAN
            (1.0 disables the smoothing; used for the failure-mode ablation).
        tag (str): Variant tag for the run name.
        lr (float | None): Learning rate override (both networks).

    Returns:
        dict: Run summary (also written to ``runs/workshop5/summary_<run>.json``).
    """
    torch.set_num_threads(1)
    set_seed(seed)
    cfg = dict(DEFAULTS[model])
    if lr is not None:
        cfg["lr"] = lr
    name = run_name(model, seed, tag)
    conditional = model == "cwgan"
    wasserstein = model in ("wgan", "cwgan")

    # ---- data ------------------------------------------------------------- #
    data = load_w5_data()
    real = torch.as_tensor(to_gan_space(data.train.X, data.train.y, data.lo, data.hi))
    loader = DataLoader(TensorDataset(real), batch_size=batch_size, shuffle=True,
                        drop_last=True, generator=torch.Generator().manual_seed(seed))
    feats = W2Features()
    F_val, _ = feats(data.val.X)
    step_scale = step_scale_of(data.train.X)
    pos_rate = float(data.train.y.mean())

    # ---- networks --------------------------------------------------------- #
    gen = ConditionalGenerator() if conditional else Generator()
    disc = Discriminator()
    opt_g = torch.optim.Adam(gen.parameters(), lr=cfg["lr"], betas=cfg["betas"])
    opt_d = torch.optim.Adam(disc.parameters(), lr=cfg["lr"], betas=cfg["betas"])
    bce = nn.BCEWithLogitsLoss()

    fixed_gen = torch.Generator().manual_seed(1234)          # same noise every snapshot
    z_fixed = torch.randn(N_EVAL, NOISE_DIM, generator=fixed_gen)
    lab_fixed = (torch.where(torch.rand(N_EVAL, generator=fixed_gen) < pos_rate, 1.0, -1.0)
                 if conditional else None)

    def sample_labels(n: int) -> torch.Tensor:
        """Labels in {-1, +1} drawn with the real share of danger windows."""
        return torch.where(torch.rand(n) < pos_rate, 1.0, -1.0)

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    RUN_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    sample_dir = SAMPLES_DIR / name
    sample_dir.mkdir(parents=True, exist_ok=True)
    log_path = RUNS_DIR / f"train_log_{name}.csv"
    columns = ["epoch", "d_loss", "g_loss", "d_real", "d_fake", "d_acc_real", "d_acc_fake",
               "w_dist", "gp", "g_grad_norm", "d_grad_norm", "val_fd", "physics_residual",
               "danger_share", "diversity", "epoch_time_s"]
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(columns)

    print(f"[{name}] G {count_parameters(gen):,} params | D {count_parameters(disc):,} params | "
          f"{len(loader)} batches/epoch | lr {cfg['lr']} | n_critic {cfg['n_critic']}")
    best = {"val_fd": float("inf"), "epoch": 0}
    history = []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        acc = {k: [] for k in ("d_loss", "g_loss", "d_real", "d_fake", "d_acc_real",
                               "d_acc_fake", "w_dist", "gp", "g_grad_norm", "d_grad_norm")}
        for it, (xb,) in enumerate(loader):
            n = xb.size(0)
            # ---------------- discriminator / critic step ---------------- #
            z = torch.randn(n, NOISE_DIM)
            with torch.no_grad():
                fake = gen(z, xb[:, -1, 0]) if conditional else gen(z)
            s_real, s_fake = disc(xb), disc(fake)
            if wasserstein:
                gp = gradient_penalty(disc, xb, fake)
                w = s_real.mean() - s_fake.mean()          # Wasserstein estimate
                d_loss = -w + gp
                acc["w_dist"].append(float(w)); acc["gp"].append(float(gp))
            else:
                d_loss = (bce(s_real, torch.full_like(s_real, label_smooth))
                          + bce(s_fake, torch.zeros_like(s_fake)))
                acc["d_real"].append(float(torch.sigmoid(s_real).mean()))
                acc["d_fake"].append(float(torch.sigmoid(s_fake).mean()))
                acc["d_acc_real"].append(float((s_real > 0).float().mean()))
                acc["d_acc_fake"].append(float((s_fake < 0).float().mean()))
            opt_d.zero_grad()
            d_loss.backward()
            acc["d_grad_norm"].append(grad_norm(disc))
            opt_d.step()
            acc["d_loss"].append(float(d_loss))

            # ---------------- generator step (every n_critic) ------------ #
            if (it + 1) % cfg["n_critic"] == 0:
                z = torch.randn(n, NOISE_DIM)
                fake = gen(z, sample_labels(n)) if conditional else gen(z)
                s = disc(fake)
                # non-saturating loss for the vanilla GAN, -E[C(G(z))] for WGAN
                g_loss = -s.mean() if wasserstein else bce(s, torch.ones_like(s))
                opt_g.zero_grad()
                g_loss.backward()
                acc["g_grad_norm"].append(grad_norm(gen))
                opt_g.step()
                acc["g_loss"].append(float(g_loss))

        row = {k: (float(np.mean(v)) if v else float("nan")) for k, v in acc.items()}
        row["epoch"] = epoch
        if epoch == 1 or epoch % eval_every == 0:
            G = generate(gen, z_fixed, lab_fixed, conditional)
            row.update(quality_snapshot(G, data, feats, F_val, step_scale))
            np.savez_compressed(sample_dir / f"epoch_{epoch:03d}.npz", samples=G[:N_SAVED])
            if row["val_fd"] < best["val_fd"]:
                best = {"val_fd": row["val_fd"], "epoch": epoch,
                        "physics_residual": row["physics_residual"],
                        "danger_share": row["danger_share"], "diversity": row["diversity"]}
                torch.save({"generator": gen.state_dict(), "model": model, "conditional": conditional,
                            "run_name": name, "seed": seed, "epoch": epoch, "config": cfg,
                            "label_smooth": label_smooth, "lo": data.lo, "hi": data.hi,
                            "pos_rate": pos_rate, "val_fd": row["val_fd"]},
                           RUN_CKPT_DIR / f"{name}.pt")
        row["epoch_time_s"] = time.time() - t0
        history.append(row)
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([row.get(c, float("nan")) for c in columns])
        if epoch == 1 or epoch % eval_every == 0:
            extra = (f"W {row['w_dist']:.3f} GP {row['gp']:.3f}" if wasserstein else
                     f"D(x) {row['d_real']:.2f} D(G(z)) {row['d_fake']:.2f} "
                     f"acc r/f {row['d_acc_real']:.2f}/{row['d_acc_fake']:.2f}")
            print(f"[{name}] epoch {epoch:3d} | D {row['d_loss']:.3f} G {row['g_loss']:.3f} | {extra} | "
                  f"val FD {row['val_fd']:.3f} phys {row['physics_residual']:.3f} "
                  f"danger {row['danger_share']:.3f} div {row['diversity']:.2f} | "
                  f"{row['epoch_time_s']:.1f}s", flush=True)

    summary = {"run_name": name, "model": model, "seed": seed, "epochs": epochs,
               "batch_size": batch_size, "config": {**cfg, "betas": list(cfg["betas"])},
               "label_smooth": label_smooth, "best": best,
               "generator_params": count_parameters(gen), "critic_params": count_parameters(disc),
               "train_windows": int(len(real)), "real_danger_share": pos_rate,
               "train_time_s": float(sum(h["epoch_time_s"] for h in history))}
    save_json(summary, RUNS_DIR / f"summary_{name}.json")
    print(f"[{name}] best epoch {best['epoch']} (val FD {best['val_fd']:.3f}) "
          f"-> {RUN_CKPT_DIR / (name + '.pt')}")
    return summary


def select_best() -> dict:
    """Pick, for each model, the seed with the lowest validation Frechet distance.

    Copies the winner to the file names required by the brief:
    ``checkpoints/workshop5/gan_vanilla_best.pt``, ``gan_wgan_best.pt`` (and
    ``gan_cwgan_best.pt`` for the optional conditional model). Variant runs
    (with a tag, e.g. the no-smoothing ablation) are not candidates. The test
    set is not involved.

    Returns:
        dict: Selection summary (``runs/workshop5/selection.json``).
    """
    selection = {}
    for model in ("vanilla", "wgan", "cwgan"):
        cands = []
        for f in sorted(RUNS_DIR.glob(f"summary_{model}_s*.json")):
            s = load_json(f)
            cands.append({"run_name": s["run_name"], "seed": s["seed"],
                          "best_epoch": s["best"]["epoch"], "val_fd": s["best"]["val_fd"]})
        if not cands:
            continue
        win = min(cands, key=lambda c: c["val_fd"])
        shutil.copyfile(RUN_CKPT_DIR / f"{win['run_name']}.pt", CKPT_DIR / f"gan_{model}_best.pt")
        selection[model] = {"selected": win, "candidates": cands}
        print(f"{model:8s}: {win['run_name']} (val FD {win['val_fd']:.3f}) "
              f"-> {CKPT_DIR / f'gan_{model}_best.pt'}")
    save_json(selection, RUNS_DIR / "selection.json")
    return selection


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    p = argparse.ArgumentParser(description="Train the Workshop 5 generative models")
    p.add_argument("--model", choices=["vanilla", "wgan", "cwgan"], default="wgan")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--label-smooth", type=float, default=0.9,
                   help="real target of the vanilla GAN (1.0 = no smoothing)")
    p.add_argument("--lr", type=float, default=None, help="override the learning rate")
    p.add_argument("--tag", default="", help="variant tag added to the run name")
    p.add_argument("--all", action="store_true",
                   help="vanilla + WGAN-GP for 3 seeds, cWGAN-GP seed 42, the no-smoothing "
                        "and lr = 1e-3 ablations, then the selection")
    p.add_argument("--select-only", action="store_true", help="only redo the seed selection")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.select_only:
        select_best()
    elif args.all:
        for m in ("vanilla", "wgan"):
            for s in GAN_SEEDS:
                train(m, s, epochs=args.epochs)
        train("cwgan", 42, epochs=args.epochs)
        train("vanilla", 42, epochs=args.epochs, label_smooth=1.0, tag="nosmooth")
        train("vanilla", 42, epochs=args.epochs, tag="highlr", lr=1e-3)
        select_best()
    else:
        train(args.model, args.seed, args.epochs, args.batch_size, args.eval_every,
              args.label_smooth, args.tag, args.lr)
