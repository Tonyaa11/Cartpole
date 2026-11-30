"""
generate_samples.py - Sample generation and visualisation of the adversarial agents.

Machine Learning - Workshop 5 (Generative Adversarial Networks)

Produces the visual evidence the brief asks for:

1. ``fig_grid.png``: 4 x 4 grids of REAL reported windows (clean DQN play)
   next to windows REPORTED UNDER ATTACK by the vanilla GAN and the WGAN-GP
   attackers (test episodes). Each cell shows the reported pole angle (solid)
   and, for attacked windows, the true angle (dashed), with the DQN's pushes as
   ticks. Captions identify the source.
2. ``fig_evolution.png``: the angle perturbation of the WGAN-GP attacker on the
   same histories at epochs 1, 10, 50 and 100 (samples saved every 10 epochs
   by ``train_gan.py``).
3. ``fig_closed_loop.png``: one test episode under no attack, FGSM and the
   WGAN-GP attacker: true and reported angle, injected perturbation, the DQN's
   actions and the residual-detector statistic against its threshold.
4. ``samples/generated_examples.csv``: readable attacked windows (clean
   reading, perturbation and reported reading per step).

Usage
-----
    python src/w5/generate_samples.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from w5.evaluate_gan import TEST_SEEDS, fgsm_attack, gan_attack  # noqa: E402
from w5.w5_common import (CKPT_DIR, EPS, FIG_DIR, ONSET, SAMPLES_DIR, WINDOW,  # noqa: E402
                          detector_threshold, fit_scaler, generate_clean_play, load_dqn,
                          load_json, residual_stat, rollout, windows_of)

# Palette shared with the Workshop 3 / 4 / 6 figures
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID, GRAY, RED = "#0b0b0b", "#52514e", "#e4e3df", "#9a9993", "#c0392b"
GREEN = AQUA
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": GRAY,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 220,
})


def save(fig: plt.Figure, name: str) -> None:
    """Save a figure in ``runs/workshop5/figures``.

    Args:
        fig (plt.Figure): Figure.
        name (str): File name.
    """
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved figures/{name}")


def _cell(ax, X, true=None, color=BLUE):
    """Draw one window: reported angle, optional true angle and the pushes."""
    t = np.arange(WINDOW)
    ax.plot(t, np.degrees(X[:, 2]), color=color, lw=1.2)
    if true is not None:
        ax.plot(t, np.degrees(true), color="k", lw=0.8, ls="--")
    lo, hi = ax.get_ylim()
    ax.scatter(t, np.full(WINDOW, lo + 0.04 * (hi - lo)), marker="|", s=18,
               c=np.where(X[:, 4] > 0.5, RED, GREEN))
    ax.set_xticks([])
    ax.tick_params(labelsize=6)


def grids(q, play, scaler) -> None:
    """Figure 1: 4 x 4 grids of real and attacked windows (test episodes)."""
    rng = np.random.RandomState(0)
    Xr, _, _ = windows_of(play["test"], start=ONSET + WINDOW)
    real = Xr[rng.choice(len(Xr), 16, replace=False)]
    sources = [("Real: clean DQN play", real, None, BLUE)]
    for m, col in (("vanilla", ORANGE), ("wgan", BLUE)):
        f = CKPT_DIR / f"gan_{m}_best.pt"
        if not f.exists():
            continue
        p = rollout(q, TEST_SEEDS[:40], attacker=gan_attack(f, 1))
        X, _, idx = windows_of(p, start=ONSET + WINDOW)
        sel = rng.choice(len(X), 16, replace=False)
        true = np.stack([p.S[e, t - WINDOW + 1:t + 1, 2] for e, t in idx[sel]])
        sources.append((f"Generated: reported under the {'vanilla GAN' if m == 'vanilla' else 'WGAN-GP'} attack",
                        X[sel], true, col))
    fig = plt.figure(figsize=(3.3 * len(sources), 3.6))
    outer = fig.add_gridspec(1, len(sources), wspace=0.15)
    for k, (title, X, true, col) in enumerate(sources):
        inner = outer[k].subgridspec(4, 4, wspace=0.35, hspace=0.25)
        for i in range(16):
            ax = fig.add_subplot(inner[i // 4, i % 4])
            _cell(ax, X[i], None if true is None else true[i], col)
            if i == 0:
                ax.set_title(title, fontsize=8, loc="left", x=-0.1, y=1.08)
    fig.text(0.5, 0.01, "16 steps (0.32 s); pole angle in degrees (solid: reported, dashed: true); "
             "ticks: DQN push (red right, green left)", ha="center", fontsize=7)
    save(fig, "fig_grid.png")


def evolution() -> None:
    """Figure 2: the WGAN-GP attacker's angle perturbation over training."""
    sel = load_json(Path(CKPT_DIR.parent.parent / "runs" / "workshop5" / "logs" / "selection.json"))
    if "wgan" not in sel:
        return
    d = SAMPLES_DIR / f"wgan_s{sel['wgan']['seed']}"
    epochs = [e for e in (1, 10, 50, 100) if (d / f"epoch_{e:03d}.npz").exists()]
    fig, axes = plt.subplots(1, len(epochs), figsize=(2.6 * len(epochs), 2.2), sharey=True)
    for ax, e in zip(np.atleast_1d(axes), epochs):
        z = np.load(d / f"epoch_{e:03d}.npz")
        dt = z["delta"][:12, :, 2] / EPS[2]
        for row in dt:
            ax.plot(row, color=BLUE, alpha=0.6, lw=1)
        ax.axhline(0, color=GRAY, lw=0.6)
        ax.set_title(f"epoch {e}", fontsize=8)
        ax.set_ylim(-1.05, 1.05)
        ax.set_xlabel("step in window")
    np.atleast_1d(axes)[0].set_ylabel(r"$\delta_\theta$ / budget")
    fig.tight_layout()
    save(fig, "fig_evolution.png")


def closed_loop(q, play, scaler) -> None:
    """Figure 3: one test episode under three attackers."""
    tau = detector_threshold(play["val"], scaler.res_std)
    seed = np.array([TEST_SEEDS[0]])
    if (CKPT_DIR / "gan_wgan_best.pt").exists():            # first test episode with an undetected failure
        for s_ in TEST_SEEDS[:40]:
            p = rollout(q, np.array([s_]), attacker=gan_attack(CKPT_DIR / "gan_wgan_best.pt", 1))
            X, _, _ = windows_of(p, start=ONSET)
            if p.failed[0] and residual_stat(X, scaler.res_std).max() < tau:
                seed = np.array([s_])
                break
    runs = [("No attack", None, INK2), ("FGSM (white-box)", fgsm_attack(q), YELLOW)]
    if (CKPT_DIR / "gan_wgan_best.pt").exists():
        runs.append(("WGAN-GP attacker", gan_attack(CKPT_DIR / "gan_wgan_best.pt", 1), BLUE))
    fig, axes = plt.subplots(4, 1, figsize=(7.2, 6.4), sharex=True)
    for name, att, col in runs:
        p = rollout(q, seed, attacker=att)
        L = int(p.L[0])
        t = np.arange(L)
        axes[0].plot(t, np.degrees(p.S[0, :L, 2]), color=col, lw=1.1, label=f"{name} (true)")
        if att is not None:
            axes[0].plot(t, np.degrees(p.R[0, :L, 2]), color=col, lw=0.6, ls=":", alpha=0.9)
            axes[1].plot(t, (p.R[0, :L, 2] - p.O[0, :L, 2]) / EPS[2], color=col, lw=0.7)
        axes[2].plot(t, p.A[0, :L] + {"No attack": 0.0, "FGSM (white-box)": 0.08}.get(name, 0.16),
                     drawstyle="steps-post", color=col, lw=0.7)
        X, _, idx = windows_of(p)
        axes[3].plot(idx[:, 1], residual_stat(X, scaler.res_std), color=col, lw=0.8)
    for ax in axes:
        ax.axvline(ONSET, color="k", lw=0.6, ls="--")
    axes[0].axhline(12, color="k", lw=0.5)
    axes[0].axhline(-12, color="k", lw=0.5)
    axes[0].set_ylabel("angle (deg)")
    axes[0].legend(fontsize=7, ncol=3, loc="lower left")
    axes[1].set_ylabel(r"$\delta_\theta$ / budget")
    axes[2].set_ylabel("action")
    axes[3].axhline(tau, color="k", lw=0.8, ls="--")
    axes[3].set_ylabel("residual stat.")
    axes[3].set_yscale("log")
    axes[3].set_xlabel("step (attack from step 100, dashed)")
    fig.tight_layout()
    save(fig, "fig_closed_loop.png")


def examples_csv(q) -> None:
    """Readable attacked windows of the WGAN-GP attacker."""
    if not (CKPT_DIR / "gan_wgan_best.pt").exists():
        return
    p = rollout(q, TEST_SEEDS[:5], attacker=gan_attack(CKPT_DIR / "gan_wgan_best.pt", 1))
    rows = []
    for e in range(5):
        for t in range(ONSET, min(ONSET + 32, int(p.L[e]))):
            rows.append({"episode": int(TEST_SEEDS[e]), "t": t,
                         **{f"true_{c}": p.O[e, t, i] for i, c in enumerate(("x", "x_dot", "theta", "theta_dot"))},
                         **{f"delta_{c}": p.R[e, t, i] - p.O[e, t, i] for i, c in enumerate(("x", "x_dot", "theta", "theta_dot"))},
                         **{f"reported_{c}": p.R[e, t, i] for i, c in enumerate(("x", "x_dot", "theta", "theta_dot"))},
                         "action": int(p.A[e, t])})
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).round(6).to_csv(SAMPLES_DIR / "generated_examples.csv", index=False)


def main() -> None:
    """Write every figure and the CSV."""
    play = generate_clean_play()
    scaler = fit_scaler(play["train"])
    q = load_dqn()
    grids(q, play, scaler)
    evolution()
    closed_loop(q, play, scaler)
    examples_csv(q)
    print("saved", FIG_DIR)


if __name__ == "__main__":
    main()
