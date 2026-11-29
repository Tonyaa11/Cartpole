"""
generate_samples.py - Sample generation and visualisation for Workshop 5.

Machine Learning - Workshop 5 (Generative Adversarial Networks)

Draws samples from the selected generators and produces the visual evidence of
the report (all files in ``runs/workshop5/``):

    figures/fig-w5-samples.png        4 x 4 grids: real | vanilla GAN | WGAN-GP | cWGAN-GP
    figures/fig-w5-evolution.png      WGAN-GP and vanilla samples at epochs 1, 10, 50 and last
    figures/fig-w5-distributions.png  phase space (theta, theta_dot) and physics residual
    samples/generated_examples.csv    64 readable samples per model (human inspection)

How to read one window of the grids
    Each small panel is one 16-step window (0.32 s of CartPole). The blue line is
    the pole angle and the orange line the cart position, both divided by their
    failure limits (12 degrees and 2.4 m), so the panel spans [-1, 1] and a line
    reaching +-1 means a failure. The grey ticks at the bottom are the actions
    (up = push right). A red title marks a window labelled "danger" (the episode
    fails within the next five steps).

Usage
-----
    python src/w5/generate_samples.py            # needs the checkpoints of train_gan.py
    python src/w5/generate_samples.py --n 1000   # also save 1,000 samples per model as CSV
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from w3.env import THETA_LIMIT, X_LIMIT  # noqa: E402
from w5.evaluate_gan import sample, shuffled_steps  # noqa: E402
from w5.w5_common import (CKPT_DIR, FIG_DIR, MODEL_NAMES, SAMPLES_DIR, from_gan_space,  # noqa: E402
                          load_w5_data, physics_residual, step_scale_of)

# Palette shared with the Workshop 3 / 4 figures
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID, GRAY, RED = "#0b0b0b", "#52514e", "#e4e3df", "#9a9993", "#c0392b"
SOURCE_COLORS = {"Real (test)": INK2, "Vanilla GAN": ORANGE, "WGAN-GP": BLUE,
                 "Conditional WGAN-GP": AQUA, "Shuffled steps (control)": GRAY}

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


def draw_window(ax: plt.Axes, w: np.ndarray, label: float) -> None:
    """Draw one 16-step window in a small panel (see the module docstring).

    Args:
        ax (plt.Axes): Target axes.
        w (np.ndarray): Window (16, 5) in physical units.
        label (float): 1 = danger, 0 = safe.
    """
    t = np.arange(len(w))
    ax.axhline(0, color=GRID, linewidth=0.6)
    ax.plot(t, w[:, 2] / THETA_LIMIT, color=BLUE, linewidth=1.1)
    ax.plot(t, w[:, 0] / X_LIMIT, color=ORANGE, linewidth=1.1)
    ax.vlines(t, -1.0, -1.0 + 0.12 * (2 * w[:, 4] - 1), color=GRAY, linewidth=0.8)
    ax.set_ylim(-1.15, 1.05)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    if label >= 0.5:
        ax.set_title("danger", color=RED, fontsize=6, pad=1)


def grid(fig, outer, X: np.ndarray, y: np.ndarray, title: str) -> None:
    """A 4 x 4 grid of windows inside one cell of a GridSpec.

    Args:
        fig (plt.Figure): Figure.
        outer: SubplotSpec that receives the grid.
        X (np.ndarray): 16 windows (16, 16, 5).
        y (np.ndarray): Their labels.
        title (str): Caption of the block (identifies the source).
    """
    inner = outer.subgridspec(4, 4, wspace=0.08, hspace=0.35)
    for k in range(16):
        draw_window(fig.add_subplot(inner[k // 4, k % 4]), X[k], y[k])
    ax = fig.add_subplot(outer, frameon=False)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=9, fontweight="bold", pad=12, color=INK)


def pick(X: np.ndarray, y: np.ndarray, n_danger: int, seed: int = 0):
    """16 windows: ``n_danger`` labelled danger (if available) and the rest safe.

    Args:
        X (np.ndarray): Windows.
        y (np.ndarray): Labels.
        n_danger (int): Danger windows wanted.
        seed (int): Random seed.

    Returns:
        Tuple[np.ndarray, np.ndarray]: 16 windows and their labels.
    """
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y >= 0.5), np.flatnonzero(y < 0.5)
    k = min(n_danger, len(pos))
    idx = np.r_[rng.choice(pos, k, replace=False) if k else np.array([], int),
                rng.choice(neg, 16 - k, replace=False)]
    rng.shuffle(idx)
    return X[idx], y[idx]


def fig_samples(sources: dict) -> None:
    """Real vs generated 4 x 4 grids side by side (brief: sample grids)."""
    fig = plt.figure(figsize=(7.2, 7.4))
    outer = fig.add_gridspec(2, 2, wspace=0.12, hspace=0.18)
    for k, (title, (X, y)) in enumerate(sources.items()):
        Xs, ys = pick(X, y, n_danger=3, seed=k)
        grid(fig, outer[k // 2, k % 2], Xs, ys, title)
    fig.text(0.5, 0.06, "blue: pole angle / 12 deg   orange: cart position / 2.4 m   "
             "grey ticks: action (up = push right)   red title: danger window",
             ha="center", fontsize=7, color=INK2)
    save(fig, "fig-w5-samples.png")


def fig_evolution(data) -> None:
    """Samples of the seed-42 runs at increasing epochs (from the saved snapshots)."""
    rows = [("wgan_s42", "WGAN-GP"), ("vanilla_s42", "Vanilla GAN")]
    epochs = [1, 10, 50]
    last = {}
    for run, _ in rows:
        files = sorted((SAMPLES_DIR / run).glob("epoch_*.npz"))
        last[run] = int(files[-1].stem.split("_")[1])
    fig, axes = plt.subplots(len(rows), 4, figsize=(7.2, 3.4), sharey=True)
    for r, (run, label) in enumerate(rows):
        for c, ep in enumerate(epochs + [last[run]]):
            G = np.load(SAMPLES_DIR / run / f"epoch_{ep:03d}.npz")["samples"][:24]
            X, _ = from_gan_space(G, data.lo, data.hi)
            ax = axes[r, c]
            for w in X:
                ax.plot(w[:, 2] / THETA_LIMIT, color=BLUE if r == 0 else ORANGE,
                        alpha=0.45, linewidth=0.9)
            ax.set_ylim(-1.05, 1.05)
            ax.set_title(f"{label}, epoch {ep}", fontsize=7.5)
            ax.grid(color=GRID, linewidth=0.5)
            if c == 0:
                ax.set_ylabel("pole angle / 12 deg")
            if r == len(rows) - 1:
                ax.set_xlabel("time step")
    fig.tight_layout()
    save(fig, "fig-w5-evolution.png")


def fig_distributions(sources: dict, step_scale: np.ndarray) -> None:
    """Phase space of the pole and distribution (ECDF) of the physics residual."""
    short = {"Conditional WGAN-GP": "cWGAN-GP", "Shuffled steps (control)": "Shuffled (ctrl)"}
    names = list(sources)
    fig = plt.figure(figsize=(7.2, 2.5))
    outer = fig.add_gridspec(1, 2, width_ratios=[5, 2.1], wspace=0.30)   # phase space | residual
    gs = outer[0, 0].subgridspec(1, len(names), wspace=0.10)
    rng = np.random.default_rng(0)
    for k, name in enumerate(names):
        X, _ = sources[name]
        idx = rng.choice(len(X), size=min(800, len(X)), replace=False)   # random windows, many episodes
        ax = fig.add_subplot(gs[0, k])
        ax.scatter(np.degrees(X[idx, :, 2]).ravel(), X[idx, :, 3].ravel(), s=0.6, alpha=0.25,
                   color=SOURCE_COLORS.get(name, INK2), rasterized=True, linewidths=0)
        ax.set_xlim(-13, 13); ax.set_ylim(-3.2, 3.2)
        ax.set_title(short.get(name, name), fontsize=7.5)
        ax.set_xlabel("theta (deg)", fontsize=7)
        ax.set_xticks([-10, 0, 10])
        if k == 0:
            ax.set_ylabel("theta_dot (rad/s)")
        else:
            ax.set_yticklabels([])
    ax = fig.add_subplot(outer[0, 1])
    for name in names:
        X, _ = sources[name]
        r = np.sort(np.clip(physics_residual(X, step_scale), 1e-8, None))
        ax.plot(r, np.arange(1, len(r) + 1) / len(r), color=SOURCE_COLORS.get(name, INK2),
                linewidth=1.3, label=short.get(name, name))
    ax.set_xscale("log")
    ax.set_xlabel("physics residual (x typical step)")
    ax.set_ylabel("cumulative share of windows")
    ax.set_title("Dynamics violation (ECDF)", fontsize=7.5)
    ax.grid(color=GRID, linewidth=0.5)
    ax.legend(frameon=False, fontsize=6, loc="center left", bbox_to_anchor=(0.2, 0.5))
    save(fig, "fig-w5-distributions.png")


def write_examples(sources: dict, n: int) -> None:
    """Readable CSV with ``n`` windows per source (one row per time step).

    Args:
        sources (dict): name -> (X, y).
        n (int): Windows per source.
    """
    frames = []
    for name, (X, y) in sources.items():
        for i in range(min(n, len(X))):
            df = pd.DataFrame(X[i], columns=["x", "x_dot", "theta", "theta_dot", "action"])
            df.insert(0, "t", np.arange(len(df)))
            df.insert(0, "window", i)
            df.insert(0, "source", name)
            df["label"] = int(y[i])
            frames.append(df)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(frames).to_csv(SAMPLES_DIR / "generated_examples.csv", index=False, float_format="%.5f")
    print(f"  saved samples/generated_examples.csv ({n} windows per source)")


def main() -> None:
    """Draw the samples and build every sample figure."""
    p = argparse.ArgumentParser(description="Workshop 5 sample visualisation")
    p.add_argument("--n", type=int, default=64, help="windows per model in generated_examples.csv")
    args = p.parse_args()

    data = load_w5_data()
    print("=" * 60)
    print("WORKSHOP 5 SAMPLES ->", FIG_DIR.parent)
    print("=" * 60)
    sources = {"Real (test)": (data.test.X, data.test.y)}
    for model in ("vanilla", "wgan", "cwgan"):
        path = CKPT_DIR / f"gan_{model}_best.pt"
        if path.exists():
            sources[MODEL_NAMES[model]] = from_gan_space(sample(path), data.lo, data.hi)
    fig_samples(sources)
    fig_evolution(data)
    dist = dict(sources)
    dist["Shuffled steps (control)"] = shuffled_steps(data.train.X, data.train.y, 5000)
    fig_distributions(dist, step_scale_of(data.train.X))
    write_examples(sources, args.n)


if __name__ == "__main__":
    main()
