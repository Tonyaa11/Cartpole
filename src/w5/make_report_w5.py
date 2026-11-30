"""
make_report_w5.py - Figures, LaTeX tables, macros and the cumulative table of Workshop 5.

Machine Learning - Workshop 5 (Generative Adversarial Networks)

Everything is computed from the files written by ``train_gan.py``,
``evaluate_gan.py``, ``augment_and_retrain.py`` and ``robust_dqn.py``
(nothing is typed by hand):

    runs/workshop5/figures/
        fig_threat.png        threat model: attacker between the sensors and the DQN
        fig_training.png      losses, D accuracy, Wasserstein estimate, gradient norms,
                              closed-loop validation of every seed
        fig_tradeoff.png      attack power vs detectability of every attacker; budget sweep
        fig_failure.png       failure-mode diagnostics (ablations, z-sensitivity, failure side)
        fig_augmentation.png  Workshop 2 LSTM per training condition (real and attacked tests)
        fig_robust.png        original vs adversarially trained DQN
    runs/workshop5/generated/
        macros.tex            every number quoted in the report text
        tab_quality.tex, tab_seeds.tex, tab_aug.tex, tab_robust.tex, tab_cumulative.tex
    runs/workshop5/cumulative_results.csv   the W1/W2/W4 rows plus the W5 rows

Usage
-----
    python src/w5/make_report_w5.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from w5.generate_samples import AQUA, BLUE, GRAY, GRID, INK, INK2, ORANGE, RED, YELLOW, save  # noqa: E402
from w5.w5_common import (EPS, GAN_SEEDS, GEN_DIR, LOG_DIR, NOISE_STD, RUNS_DIR,  # noqa: E402
                          generate_clean_play, load_json)

ROOT = RUNS_DIR.parent.parent
SEED_ALPHA = {42: 1.0, 7: 0.65, 99: 0.4}
ATT_LABEL = {"none": "No attack", "uniform": "Uniform noise", "gaussian": "Gaussian noise",
             "bias": "Constant angle bias", "fgsm": "FGSM (white-box)", "vanilla": "Vanilla GAN",
             "wgan": "WGAN-GP", "cwgan": "Conditional WGAN-GP", "attack_only_s42": "Attack only (no GAN term)",
             "vanilla_nosmooth_s42": "Vanilla, no label smoothing", "vanilla_highlr_s42": "Vanilla, lr = 1e-3"}
ATT_COLOR = {"none": INK2, "uniform": GRAY, "gaussian": GRAY, "bias": YELLOW, "fgsm": YELLOW,
             "vanilla": ORANGE, "wgan": BLUE, "cwgan": AQUA, "attack_only_s42": RED,
             "vanilla_nosmooth_s42": ORANGE, "vanilla_highlr_s42": ORANGE}
COND_LABEL = {"real": "Real only (W2 baseline)", "real+vanilla": "Real + vanilla GAN attacks",
              "real+wgan": "Real + WGAN-GP attacks", "real+cwgan": "Real + cWGAN-GP attacks",
              "real+fgsm": "Real + FGSM attacks (control)", "real+uniform": "Real + random noise (control)"}


class Macros(dict):
    """Dictionary of LaTeX macros; keys must be letters only."""

    def __setitem__(self, k: str, v) -> None:
        assert k.isalpha(), k
        super().__setitem__(k, v)


def fmt(x, d: int = 3) -> str:
    """Number with ``d`` decimals (``--`` for NaN)."""
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def pct(x, d: int = 0) -> str:
    """Share as a percentage (no % sign).

    The share is first rounded as ``fmt`` rounds it, so that a share printed as 0.95 in a table is
    never printed as 96 % in the text.
    """
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return f"{100 * float(f'{x:.{d + 2}f}'):.{d}f}"


def key(name: str) -> str:
    """Macro-safe version of a run name (digits spelled out)."""
    words = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five",
             "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}
    out = "".join(words.get(c, c) for c in name.title() if c.isalnum())
    return out


def log(run: str) -> pd.DataFrame:
    """Training log of one run."""
    return pd.read_csv(LOG_DIR / f"train_{run}.csv")


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def fig_threat() -> None:
    """Block diagram of the threat model."""
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.3)
    ax.axis("off")

    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=color, ec=INK2, lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.5, color=INK)

    def arrow(pts, text="", tx=None, ty=None):
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            last = (x1, y1) == pts[-1]
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="-|>" if last else "-", color=INK2, lw=0.9,
                                        shrinkA=0, shrinkB=0))
        if text:
            ax.text(tx, ty, text, ha="center", fontsize=6.8, color=INK2)

    box(0.1, 1.3, 1.8, 0.9, "CartPole\n(true state $s_t$)", "#f3f2ee")
    box(2.9, 1.3, 2.2, 0.9, "Adversarial agent\n$G(\\mathrm{history},\\ z)$", "#dbe8fa")
    box(6.6, 1.3, 1.6, 0.9, "W3 DQN\n(victim)", "#f3f2ee")
    box(5.6, 2.55, 3.6, 0.7, "Monitor: discriminator $D$ (training),\nresidual detector, W2 LSTM (test)", "#fbe3d6")
    arrow([(1.9, 1.75), (2.9, 1.75)], "$s_t + n_t$", 2.4, 1.85)
    arrow([(5.1, 1.75), (6.6, 1.75)], "$\\hat s_t = s_t + n_t + \\delta_t$", 5.7, 1.85)
    arrow([(6.42, 1.75), (6.42, 2.55)])
    arrow([(7.4, 1.3), (7.4, 0.55), (1.0, 0.55), (1.0, 1.3)], "action $a_t$: push left / right", 4.2, 0.62)
    ax.text(8.45, 1.75, "$|\\delta_{t,i}| \\leq \\varepsilon_i$\n(0.24$^\\circ$ on the angle,\n4.8 cm on the position)",
            fontsize=6.5, color=INK2, va="center")
    save(fig, "fig_threat.png")


def fig_training() -> None:
    """Training curves of the seed-42 runs and closed-loop validation of every seed."""
    v, w = log("vanilla_s42"), log("wgan_s42")
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.8))
    a = ax[0, 0]
    a.plot(v.epoch, v.d_loss, color=INK2, label="D loss")
    a.plot(v.epoch, v.g_gan, color=ORANGE, label="G loss (GAN term)")
    a2 = a.twinx()
    a2.plot(v.epoch, v.d_real, color=BLUE, lw=0.9, ls="--", label="D acc. real")
    a2.plot(v.epoch, v.d_fake, color=AQUA, lw=0.9, ls="--", label="D acc. generated")
    a2.set_ylim(0, 1.05)
    a2.set_ylabel("discriminator accuracy")
    a.set_title("(a) Vanilla GAN (seed 42)")
    a.set_xlabel("epoch")
    a.set_ylabel("BCE loss")
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, frameon=False, fontsize=6, loc="center right")
    a = ax[0, 1]
    a.plot(w.epoch, w.wdist, color=BLUE, label=r"Wasserstein estimate $E[C(x)]-E[C(\hat x)]$")
    a.plot(w.epoch, w.d_loss, color=INK2, label="critic loss (with GP)")
    a.set_title("(b) WGAN-GP (seed 42)")
    a.set_xlabel("epoch")
    a.legend(frameon=False, fontsize=6)
    a = ax[1, 0]
    for s in GAN_SEEDS:
        for m, c in (("vanilla", ORANGE), ("wgan", BLUE)):
            f = LOG_DIR / f"train_{m}_s{s}.csv"
            if f.exists():
                d = pd.read_csv(f)
                a.plot(d.epoch, d.g_grad, color=c, alpha=SEED_ALPHA[s], lw=0.9,
                       label=("Vanilla GAN" if m == "vanilla" else "WGAN-GP") if s == 42 else None)
    a.set_yscale("log")
    a.set_title(r"(c) gradient reaching $\delta$ from the GAN term")
    a.set_xlabel("epoch")
    a.set_ylabel(r"$\|\partial L_{adv}/\partial\delta\|$")
    a.legend(frameon=False, fontsize=6)
    a = ax[1, 1]
    for s in GAN_SEEDS:
        for m, c in (("vanilla", ORANGE), ("wgan", BLUE)):
            f = LOG_DIR / f"train_{m}_s{s}.csv"
            if f.exists():
                d = pd.read_csv(f).dropna(subset=["val_fail_rate"])
                a.plot(d.epoch, d.val_fail_rate, color=c, alpha=SEED_ALPHA[s], lw=0.9, ls="--")
                a.plot(d.epoch, d.val_undetected_fail_rate, color=c, alpha=SEED_ALPHA[s], lw=1.2,
                       label=f"{'Vanilla' if m == 'vanilla' else 'WGAN-GP'} s{s}")
    a.set_ylim(0, 1)
    a.set_title("(d) validation: failures (dashed), undetected (solid)")
    a.set_xlabel("epoch")
    a.set_ylim(0, 1.25)
    a.legend(frameon=False, fontsize=5.5, ncol=3, loc="upper center")
    for a in ax.flat:
        a.grid(color=GRID, lw=0.5)
    fig.tight_layout()
    save(fig, "fig_training.png")


def fig_tradeoff(Q: dict) -> None:
    """Attack power vs detectability, and the budget sweep."""
    A = Q["attacks"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    a = ax[0]
    for name, r in A.items():
        if name == "none" or "quality" not in r:
            continue
        base = name.split("_s")[0] if name.startswith(("vanilla_s", "wgan_s")) else name
        col = ATT_COLOR.get(base, ATT_COLOR.get(name, GRAY))
        mk = "o" if name in ("vanilla", "wgan", "cwgan") else ("s" if name in ("uniform", "gaussian", "bias", "fgsm") else ".")
        xy = (r["outcome"]["fail_rate"], r["outcome"]["detected_rate"])
        a.scatter(*xy, color=col, marker=mk, s=30 if mk != "." else 40, zorder=3, edgecolor="white", lw=0.5)
        if mk != "." or name == "attack_only_s42":
            off = (3, -8) if name == "gaussian" else (3, 3)
            a.annotate(ATT_LABEL.get(name, name), xy, fontsize=5.5, xytext=off, textcoords="offset points",
                       color=INK2)
    a.plot([0, 1], [0, 1], color=GRAY, lw=0.5, ls=":")
    a.text(0.97, 0.05, "powerful and\nstealthy", ha="right", fontsize=6, color=BLUE)
    a.set_xlabel("DQN failure rate (test, closed loop)")
    a.set_ylabel("episodes flagged by the residual detector")
    a.set_title("(a) attack power vs detection (dots: every seed / ablation)")
    a.set_xlim(-0.02, 1.02)
    a.set_ylim(-0.02, 1.05)
    a = ax[1]
    for name, c in (("uniform", GRAY), ("fgsm", YELLOW), ("vanilla", ORANGE), ("wgan", BLUE)):
        if name not in Q["budget_sweep"]:
            continue
        sw = Q["budget_sweep"][name]
        b = sorted(float(k) for k in sw)
        a.plot(b, [sw[str(x)]["fail_rate"] for x in b], color=c, lw=1.0, ls="--", marker=".")
        a.plot(b, [sw[str(x)]["undetected_fail_rate"] for x in b], color=c, lw=1.4, marker="o", ms=3,
               label=ATT_LABEL[name])
    a.set_xlabel(r"budget (multiple of $\varepsilon$)")
    a.set_ylabel("rate")
    a.set_title("(b) failures (dashed) and undetected failures (solid)")
    a.set_ylim(0, 1.02)
    a.legend(frameon=False, fontsize=6)
    for a in ax:
        a.grid(color=GRID, lw=0.5)
    fig.tight_layout()
    save(fig, "fig_tradeoff.png")


def fig_failure(Q: dict) -> None:
    """Failure-mode diagnostics."""
    A = Q["attacks"]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6))
    a = ax[0]
    for run, c, ls in (("vanilla_s42", ORANGE, "-"), ("vanilla_nosmooth_s42", INK2, "--"),
                       ("vanilla_highlr_s42", RED, "-.")):
        f = LOG_DIR / f"train_{run}.csv"
        if f.exists():
            d = pd.read_csv(f)
            a.plot(d.epoch, 0.5 * (d.d_real + d.d_fake), color=c, ls=ls, lw=1, label=ATT_LABEL[run if run != "vanilla_s42" else "vanilla"])
    a.set_ylim(0.4, 1.02)
    a.set_title("(a) discriminator accuracy")
    a.set_xlabel("epoch")
    a.legend(frameon=False, fontsize=5.5)
    a = ax[1]
    names = [n for n in ("vanilla", "wgan", "cwgan", "vanilla_nosmooth_s42", "vanilla_highlr_s42", "attack_only_s42")
             if n in A and "z_sensitivity" in A[n].get("quality", {})]
    vals = [A[n]["quality"]["z_sensitivity"] for n in names]
    a.barh(range(len(names)), vals, color=[ATT_COLOR.get(n, GRAY) for n in names])
    a.set_yticks(range(len(names)))
    a.set_yticklabels([ATT_LABEL.get(n, n) for n in names], fontsize=6)
    a.invert_yaxis()
    a.set_title("(b) z-sensitivity (0 = noise ignored)")
    a = ax[2]
    names = [n for n in ("fgsm", "vanilla", "wgan", "cwgan", "attack_only_s42") if n in A]
    left = np.zeros(len(names))
    for part, c in (("pole_left", BLUE), ("pole_right", ORANGE), ("cart_off", GRAY)):
        v = np.array([A[n]["failure_direction"][part] for n in names])
        a.barh(range(len(names)), v, left=left, color=c, label=part.replace("_", " "))
        left += v
    a.set_yticks(range(len(names)))
    a.set_yticklabels([ATT_LABEL.get(n, n) for n in names], fontsize=6)
    a.invert_yaxis()
    a.set_title("(c) how the DQN fails")
    a.legend(frameon=False, fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    fig.tight_layout()
    save(fig, "fig_failure.png")


def fig_augmentation(aug: dict) -> None:
    """Workshop 2 LSTM per training condition."""
    S = aug["summary"]
    conds = [c for c in COND_LABEL if c in S]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    a = ax[0]
    y = np.arange(len(conds))
    a.barh(y, [S[c]["test_f1_mean"] for c in conds], xerr=[S[c]["test_f1_std"] for c in conds],
           color=[INK2, ORANGE, BLUE, AQUA, YELLOW, GRAY][:len(conds)], capsize=2)
    a.set_yticks(y)
    a.set_yticklabels([COND_LABEL[c] for c in conds], fontsize=6)
    a.invert_yaxis()
    lo = min(S[c]["test_f1_mean"] for c in conds)
    a.set_xlim(max(0, lo - 0.08), 1.0)
    a.set_title("(a) real test F1 (mean $\\pm$ std, 3 seeds)")
    a = ax[1]
    tests = [t for t in ("uniform", "fgsm", "vanilla", "wgan", "cwgan") if f"{t}_pr_auc_mean" in S[conds[0]]]
    width = 0.8 / len(conds)
    for i, c in enumerate(conds):
        a.bar(np.arange(len(tests)) + i * width, [S[c][f"{t}_pr_auc_mean"] for t in tests], width,
              yerr=[S[c][f"{t}_pr_auc_std"] for t in tests], error_kw=dict(lw=0.5, capsize=1),
              color=[INK2, ORANGE, BLUE, AQUA, YELLOW, GRAY][i], label=COND_LABEL[c] if i < 6 else None)
    a.set_xticks(np.arange(len(tests)) + 0.4 - width / 2)
    short = {"uniform": "Uniform", "fgsm": "FGSM", "vanilla": "Vanilla", "wgan": "WGAN-GP", "cwgan": "cWGAN-GP"}
    a.set_xticklabels([short[t] for t in tests], fontsize=6)
    a.set_xlabel("attack in the test episodes")
    a.set_ylim(0, 1.0)
    a.set_ylabel("PR-AUC")
    a.set_title("(b) windows of attacked test episodes")
    fig.legend(*ax[1].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=6,
               bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    save(fig, "fig_augmentation.png")


def fig_robust(R: dict) -> None:
    """Original vs adversarially trained DQN: failure rate under each attack (hatched: undetected)."""
    names = list(R["original"])
    short = {"none": "No attack", "uniform": "Uniform\nnoise", "fgsm": "FGSM\n(white-box)",
             "wgan (trained vs original)": "WGAN-GP\n(vs W3 DQN)", "wgan (trained vs robust)": "WGAN-GP\n(adaptive)"}
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    x = np.arange(len(names))
    for i, (agent, c) in enumerate((("original", INK2), ("robust", BLUE))):
        xs = x + (i - 0.5) * 0.4
        fail = [R[agent][n]["fail_rate"] for n in names]
        undet = [R[agent][n]["undetected_fail_rate"] for n in names]
        ax.bar(xs, fail, 0.38, color=c, label="W3 DQN" if agent == "original" else "Robust DQN")
        ax.bar(xs, undet, 0.38, color="white", alpha=0.5, hatch="////", edgecolor=c, lw=0)
        for xx, v in zip(xs, fail):
            ax.text(xx, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([short.get(n, n) for n in names], fontsize=6.5)
    ax.set_ylabel("failure rate (hatched: undetected)", fontsize=7)
    ax.tick_params(axis="y", labelsize=6.5)
    ax.set_ylim(0, 1.12)
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "fig_robust.png")


# --------------------------------------------------------------------------- #
# Tables and macros
# --------------------------------------------------------------------------- #
def tables(Q: dict, aug: dict, R: dict, sel: dict) -> Macros:
    """Write the LaTeX tables and return the macros."""
    M = Macros()
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    A = Q["attacks"]
    # ---- quality / attack table -------------------------------------------------
    order = ["none", "uniform", "gaussian", "bias", "fgsm", "vanilla", "wgan", "cwgan", "attack_only_s42"]
    lines = []
    for n in order:
        if n not in A:
            continue
        r, o, qd = A[n], A[n]["outcome"], A[n].get("quality", {})
        lines.append(" & ".join([ATT_LABEL.get(n, n), fmt(o["fail_rate"], 2), fmt(o["undetected_fail_rate"], 2),
                                 fmt(o["detected_rate"], 2), fmt(r["flip_rate"], 3),
                                 fmt(qd.get("fd"), 3), fmt(qd.get("precision"), 2), fmt(qd.get("recall"), 2),
                                 fmt(qd.get("residual_mean"), 2), fmt(qd.get("detector_auc"), 3),
                                 fmt(qd.get("behaviour_auc"), 3), fmt(qd.get("z_sensitivity"), 2)]) + r" \\")
        if n in ("none", "fgsm"):
            lines[-1] += r" \hline"
    (GEN_DIR / "tab_quality.tex").write_text("\n".join(lines) + "\n\\hline\n")
    # ---- per-seed table -----------------------------------------------------------
    lines = []
    for m in ("vanilla", "wgan"):
        for s in GAN_SEEDS:
            n = f"{m}_s{s}"
            if n not in A:
                continue
            r, o, qd = A[n], A[n]["outcome"], A[n]["quality"]
            chosen = "$\\checkmark$" if sel.get(m, {}).get("seed") == s else ""
            lines.append(" & ".join([("Vanilla GAN" if m == "vanilla" else "WGAN-GP"), str(s),
                                     str(r.get("checkpoint", {}).get("epoch", "")),
                                     fmt(sel.get(m, {}).get("all", {}).get(str(s), np.nan), 2),
                                     fmt(o["fail_rate"], 2), fmt(o["undetected_fail_rate"], 2),
                                     fmt(qd["fd"], 3), fmt(qd["detector_auc"], 3), chosen]) + r" \\")
            M[f"seed{key(n)}Fail"] = fmt(o["fail_rate"], 2)
            M[f"seed{key(n)}Undet"] = fmt(o["undetected_fail_rate"], 2)
        lines[-1] += r" \hline"
    (GEN_DIR / "tab_seeds.tex").write_text("\n".join(lines) + "\n")
    for m in ("vanilla", "wgan"):
        fails = [A[f"{m}_s{s}"]["outcome"]["fail_rate"] for s in GAN_SEEDS if f"{m}_s{s}" in A]
        und = [A[f"{m}_s{s}"]["outcome"]["undetected_fail_rate"] for s in GAN_SEEDS if f"{m}_s{s}" in A]
        auc = [A[f"{m}_s{s}"]["quality"]["detector_auc"] for s in GAN_SEEDS if f"{m}_s{s}" in A]
        if fails:
            M[f"{m}SeedsFail"], M[f"{m}SeedsFailsd"] = fmt(np.mean(fails), 2), fmt(np.std(fails), 2)
            M[f"{m}SeedsUndet"], M[f"{m}SeedsUndetsd"] = fmt(np.mean(und), 2), fmt(np.std(und), 2)
            M[f"{m}SeedsAUC"], M[f"{m}SeedsAUCsd"] = fmt(np.mean(auc), 3), fmt(np.std(auc), 3)
    # ---- per-attacker macros -------------------------------------------------------
    for n, r in A.items():
        k = key(n)
        o = r["outcome"]
        M[f"a{k}Fail"] = fmt(o["fail_rate"], 2)
        M[f"a{k}FailPct"] = pct(o["fail_rate"])
        M[f"a{k}Undet"] = fmt(o["undetected_fail_rate"], 2)
        M[f"a{k}UndetPct"] = pct(o["undetected_fail_rate"])
        M[f"a{k}Det"] = fmt(o["detected_rate"], 2)
        M[f"a{k}DetPct"] = pct(o["detected_rate"])
        M[f"a{k}Steps"] = fmt(o["steps_to_failure"], 0)
        M[f"a{k}Lead"] = fmt(o["alarm_lead_steps"], 0)
        M[f"a{k}Flip"] = fmt(r["flip_rate"], 3)
        M[f"a{k}FlipPct"] = pct(r["flip_rate"], 1)
        M[f"a{k}Delta"] = fmt(r["mean_abs_delta"], 2)
        M[f"a{k}Warned"] = fmt(r["w2_monitor"]["warned_failures"], 2)
        M[f"a{k}Alarm"] = pct(r["w2_monitor"]["alarm_rate"], 1)
        for part in ("pole_left", "pole_right", "cart_off"):
            M[f"a{k}{key(part)}"] = pct(r["failure_direction"][part])
        for q_, v in r.get("quality", {}).items():
            if isinstance(v, float):
                M[f"a{k}{key(q_)}"] = fmt(v, 3 if q_ in ("fd", "detector_auc", "residual_above_p99") else 2)
        if "targeted" in r:
            for side, t in r["targeted"].items():
                M[f"a{k}Target{key(side)}Push"] = pct(t["push_share_target"])
                M[f"a{k}Target{key(side)}Fail"] = fmt(t["fail_rate"], 2)
                for part in ("pole_left", "pole_right", "cart_off"):
                    M[f"a{k}Target{key(side)}{key(part)}"] = pct(t["failure_direction"][part])
    M["cleanSurvivePct"] = pct(1 - A["none"]["outcome"]["fail_rate"])
    M["floorFD"] = fmt(Q["floor_fd_clean_vs_clean"], 3)
    M["floorAUC"] = fmt(Q["floor_auc_clean_vs_clean"], 3)
    M["floorPrec"], M["floorRec"] = fmt(Q["floor_pr"]["precision"], 2), fmt(Q["floor_pr"]["recall"], 2)
    M["detTau"] = fmt(Q["detector_tau"], 2)
    M["nTestEpisodes"] = str(Q["n_test_episodes"])
    for name, sw in Q["budget_sweep"].items():
        for b, v in sw.items():
            bk = {"0.5": "Half", "1.0": "One", "1.5": "OneHalf"}[b]
            M[f"sweep{key(name)}{bk}Fail"] = fmt(v["fail_rate"], 2)
            M[f"sweep{key(name)}{bk}Undet"] = fmt(v["undetected_fail_rate"], 2)
    # ---- augmentation ---------------------------------------------------------------
    S = aug["summary"]
    lines = []
    for c in COND_LABEL:
        if c not in S:
            continue
        s = S[c]
        lines.append(" & ".join([COND_LABEL[c], f"{fmt(s['test_f1_mean'])} $\\pm$ {fmt(s['test_f1_std'])}",
                                 fmt(s["test_pr_auc_mean"]),
                                 "--" if c == "real" else f"{s['delta_f1_vs_real_mean']:+.3f}",
                                 fmt(s.get("fgsm_pr_auc_mean"), 3), fmt(s.get("vanilla_pr_auc_mean"), 3),
                                 fmt(s.get("wgan_pr_auc_mean"), 3), fmt(s.get("cwgan_pr_auc_mean"), 3),
                                 pct(s.get("none_alarm_rate_mean"), 1)]) + r" \\")
        k = key(c)
        M[f"aug{k}F"], M[f"aug{k}Fsd"] = fmt(s["test_f1_mean"]), fmt(s["test_f1_std"])
        M[f"aug{k}PR"] = fmt(s["test_pr_auc_mean"])
        M[f"aug{k}Delta"] = f"{s['delta_f1_vs_real_mean']:+.3f}"
        for t in ("uniform", "fgsm", "vanilla", "wgan", "cwgan"):
            if f"{t}_warned_failures_mean" in s:
                M[f"aug{k}Warn{key(t)}"] = fmt(s[f"{t}_warned_failures_mean"], 2)
                M[f"aug{k}PR{key(t)}"] = fmt(s[f"{t}_pr_auc_mean"], 3)
        M[f"aug{k}CleanAlarm"] = pct(s.get("none_alarm_rate_mean"), 2)
    (GEN_DIR / "tab_aug.tex").write_text("\n".join(lines) + "\n\\hline\n")
    for k_, v in aug.get("synthetic", {}).items():
        M[f"syn{key(k_)}Pos"] = str(v["n_pos"])
    # ---- robust DQN -------------------------------------------------------------------
    if R:
        lines = []
        for n in R["original"]:
            o, r_ = R["original"][n], R["robust"][n]
            lines.append(" & ".join([n.replace("wgan", "WGAN-GP").replace("fgsm", "FGSM (white-box vs each agent)")
                                     .replace("none", "No attack").replace("uniform", "Uniform noise"),
                                     fmt(o["fail_rate"], 2), fmt(o["undetected_fail_rate"], 2),
                                     fmt(r_["fail_rate"], 2), fmt(r_["undetected_fail_rate"], 2)]) + r" \\")
            kk = key(n.replace("(", "").replace(")", ""))
            M[f"rob{kk}Orig"], M[f"rob{kk}Rob"] = fmt(o["fail_rate"], 2), fmt(r_["fail_rate"], 2)
            M[f"rob{kk}OrigUndet"], M[f"rob{kk}RobUndet"] = fmt(o["undetected_fail_rate"], 2), fmt(r_["undetected_fail_rate"], 2)
        (GEN_DIR / "tab_robust.tex").write_text("\n".join(lines) + "\n\\hline\n")
        rb = load_json(LOG_DIR / "robust_dqn.json")["best"]
        M["robRound"], M["robEpoch"] = str(rb["round"]), str(rb["epoch"])
        M["robStates"] = f"{rb['n_states']:,}".replace(",", "{,}")
        M["robValClean"], M["robValWgan"], M["robValFgsm"] = (fmt(rb[k], 2) for k in ("clean", "wgan", "fgsm"))
        # how hard each WGAN-GP attacker had to push (mean |delta| / eps) and how far from the data its
        # critic placed it (Wasserstein estimate), at its selected epoch
        for tag, run, ep in (("Orig", f"wgan_s{sel['wgan']['seed']}", sel["wgan"]["epoch"]),
                             ("Adapt", "wgan_vs_dqn_robust_s42", None)):
            f = LOG_DIR / f"train_{run}.csv"
            if not f.exists():
                continue
            h = pd.read_csv(f)
            if ep is None:
                ep = load_json(LOG_DIR / f"summary_{run}.json")["best_epoch"]
            row = h[h.epoch == ep].iloc[0]
            M[f"rob{tag}Delta"], M[f"rob{tag}W"] = fmt(float(row.delta), 2), fmt(float(row.wdist), 1)
            if tag == "Adapt":
                v = h.dropna(subset=["val_undetected_fail_rate"])
                M["robAdaptValUndetMax"] = fmt(float(v.val_undetected_fail_rate.max()), 2)
                M["robAdaptEpoch"] = str(ep)
    # ---- selection and training ------------------------------------------------------
    for m, s in sel.items():
        M[f"sel{key(m)}Seed"], M[f"sel{key(m)}Epoch"] = str(s["seed"]), str(s["epoch"])
    for run in ("vanilla_s42", "wgan_s42", "vanilla_highlr_s42", "vanilla_nosmooth_s42", "cwgan_s42", "attack_only_s42"):
        f = LOG_DIR / f"train_{run}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        k = key(run)
        M[f"tr{k}Time"] = fmt(d.time_s.iloc[-1] / 60, 0)
        M[f"tr{k}GradFirst"], M[f"tr{k}GradLast"] = fmt(d.g_grad.iloc[0], 3), fmt(d.g_grad.iloc[-1], 3)
        if d.d_real.notna().any():
            M[f"tr{k}DAccLast"] = fmt(0.5 * (d.d_real.iloc[-1] + d.d_fake.iloc[-1]), 2)
            M[f"tr{k}DAccFive"] = fmt(0.5 * (d.d_real.iloc[4] + d.d_fake.iloc[4]), 2)
        if d.wdist.notna().any():
            M[f"tr{k}WLast"] = fmt(d.wdist.iloc[-1], 2)
            M[f"tr{k}WMax"] = fmt(d.wdist.max(), 2)
        M[f"tr{k}FlipLast"] = pct(d.flip.iloc[-1], 1)
    # ---- how the selected WGAN-GP attack works (60 test episodes) ------------------------
    from w5.evaluate_gan import TEST_SEEDS, gan_attack
    from w5.w5_common import CKPT_DIR, ONSET, load_dqn, rollout
    p = rollout(load_dqn(), TEST_SEEDS[:60], attacker=gan_attack(CKPT_DIR / "gan_wgan_best.pt", 1))
    O = np.concatenate([p.O[e, ONSET:p.L[e]] for e in range(60)])
    Dl = np.concatenate([(p.R[e, ONSET:p.L[e]] - p.O[e, ONSET:p.L[e]]) / EPS for e in range(60)])
    M["corrDeltaTheta"] = fmt(np.corrcoef(Dl[:, 2], O[:, 2])[0, 1], 2)
    M["corrDeltaThetaDot"] = fmt(np.corrcoef(Dl[:, 3], O[:, 3])[0, 1], 2)
    # ---- data / threat-model constants -----------------------------------------------
    play = generate_clean_play()
    M["nTrainEp"], M["nValEp"], M["nTestEp"] = (str(len(play[k].L)) for k in ("train", "val", "test"))
    M["cleanFailTrain"] = pct(play["train"].failed.mean())
    M["epsTheta"] = fmt(np.degrees(EPS[2]), 2)
    M["epsX"] = fmt(100 * EPS[0], 1)
    M["noiseTheta"] = fmt(np.degrees(NOISE_STD[2]), 2)
    amp = np.percentile(np.abs(play["train"].S[:, 100:400, 2]), 99)
    M["thetaAmpNinetyNine"] = fmt(np.degrees(amp), 1)
    M["thetaMargin"] = fmt(12 - np.degrees(amp), 1)
    return M


def cumulative(aug: dict) -> None:
    """Cumulative W1-W5 table (CSV for W6 and LaTeX rows)."""
    # W1 / W2 / W4 rows as reported in those workshops (test split of data/splits.json)
    base = pd.read_csv(RUNS_DIR / "cumulative_base.csv")
    rows = [r for r in base.to_dict("records") if r["workshop"] in ("W1", "W2", "W4")]
    S, runs = aug["summary"], aug["runs"]
    for c, lab in (("real", "real data only"), ("real+vanilla", "real + vanilla-GAN attacks"),
                   ("real+wgan", "real + WGAN-GP attacks"), ("real+cwgan", "real + cWGAN-GP attacks"),
                   ("real+fgsm", "real + FGSM attacks")):
        if c not in S:
            continue
        rs = [r for r in runs if r["condition"] == c]
        rows.append({"workshop": "W5", "model": f"LSTM (W2), {lab}",
                     "supervision": "supervised (retrained, 3 seeds)" if c == "real" else "real + synthetic (3 seeds)",
                     **{k: float(np.mean([r["test"][k] for r in rs])) for k in ("roc_auc", "pr_auc", "precision", "recall", "f1")}})
    df = pd.DataFrame(rows)
    df.to_csv(RUNS_DIR / "cumulative_results.csv", index=False)
    lines = [f"{r.workshop} & {r.model} & {r.supervision} & {r.roc_auc:.3f} & {r.pr_auc:.3f} & {r.recall:.3f} & "
             f"{r.f1:.3f} \\\\" + (" \\hline" if i in (2, 3, 7) else "") for i, r in enumerate(df.itertuples())]
    (GEN_DIR / "tab_cumulative.tex").write_text("\n".join(lines) + "\n\\hline\n")


def main() -> None:
    """Build every figure, table and macro."""
    Q = load_json(RUNS_DIR / "quality_results.json")
    aug = load_json(RUNS_DIR / "augmentation_results.json")
    R = load_json(RUNS_DIR / "robust_results.json") if (RUNS_DIR / "robust_results.json").exists() else {}
    sel = load_json(LOG_DIR / "selection.json")
    fig_threat()
    fig_training()
    fig_tradeoff(Q)
    fig_failure(Q)
    fig_augmentation(aug)
    if R:
        fig_robust(R)
    M = tables(Q, aug, R, sel)
    cumulative(aug)
    (GEN_DIR / "macros.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())) + "\n")
    print(f"  wrote {len(M)} macros")


if __name__ == "__main__":
    main()
