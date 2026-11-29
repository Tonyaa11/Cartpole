"""
make_report_w5.py - Figures, LaTeX tables and the cumulative table of Workshop 5.

Machine Learning - Workshop 5 (Generative Adversarial Networks)

Everything is computed from the files written by ``train_gan.py``,
``evaluate_gan.py`` and ``augment_and_retrain.py`` (nothing is typed by hand):

    runs/workshop5/figures/
        fig-w5-training.png      losses, D accuracy, Wasserstein estimate, gradient norms
        fig-w5-failure.png       failure-mode ablations and the minority-class share
        fig-w5-augmentation.png  Workshop 2 LSTM test F1 / PR-AUC per training condition
    runs/workshop5/generated/
        macros.tex               every number quoted in the report text
        tab_quality.tex          generation-quality table (rows)
        tab_seeds.tex            per-seed robustness table (rows)
        tab_aug.tex              augmentation table (rows)
        tab_cumulative.tex       cumulative W1-W5 table (rows)
    runs/workshop5/cumulative_results.csv   the W4 table plus the W5 rows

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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from w5.generate_samples import AQUA, BLUE, GRAY, GRID, INK, INK2, ORANGE, RED, YELLOW, save  # noqa: E402
from w5.w5_common import GAN_SEEDS, GEN_DIR, MODEL_NAMES, RUNS_DIR, load_json  # noqa: E402

SEED_ALPHA = {42: 1.0, 7: 0.65, 99: 0.4}
COND_LABELS = {"real": "Real only (W2 baseline)", "real+vanilla": "Real + vanilla GAN",
               "real+wgan": "Real + WGAN-GP", "real+cwgan": "Real + cWGAN-GP",
               "real+cwgan_danger": "Real + cWGAN-GP danger only",
               "tstr_vanilla": "Synthetic only: vanilla", "tstr_wgan": "Synthetic only: WGAN-GP",
               "tstr_cwgan": "Synthetic only: cWGAN-GP"}


CUM_LABELS = {"real": "real data only", "real+vanilla": "real + vanilla GAN", "real+wgan": "real + WGAN-GP",
              "real+cwgan": "real + cWGAN-GP", "real+cwgan_danger": "real + cWGAN-GP danger",
              "tstr_wgan": "WGAN-GP data only"}


def log(run: str) -> pd.DataFrame:
    """Training log of one run."""
    return pd.read_csv(RUNS_DIR / f"train_log_{run}.csv")


def fig_training() -> None:
    """Training curves of the seed-42 runs and validation FD of every seed."""
    v, w = log("vanilla_s42"), log("wgan_s42")
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.8))
    a = ax[0, 0]
    a.plot(v.epoch, v.d_loss, color=INK2, label="D loss")
    a.plot(v.epoch, v.g_loss, color=ORANGE, label="G loss")
    a2 = a.twinx()
    a2.plot(v.epoch, v.d_acc_real, color=BLUE, linewidth=0.9, linestyle="--", label="D acc. real")
    a2.plot(v.epoch, v.d_acc_fake, color=AQUA, linewidth=0.9, linestyle="--", label="D acc. fake")
    a2.set_ylim(0, 1.05); a2.set_ylabel("discriminator accuracy")
    a.set_title("(a) Vanilla GAN (seed 42): losses and D accuracy")
    a.set_xlabel("epoch"); a.set_ylabel("BCE loss")
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, frameon=False, fontsize=6, loc="lower right", bbox_to_anchor=(1.0, 0.12))
    a = ax[0, 1]
    a.plot(w.epoch, w.w_dist, color=BLUE, label="Wasserstein estimate E[C(x)] - E[C(G(z))]")
    a.plot(w.epoch, w.gp, color=YELLOW, label="gradient penalty")
    a.set_title("(b) WGAN-GP (seed 42): critic quantities")
    a.set_xlabel("epoch"); a.set_ylabel("value"); a.legend(frameon=False, fontsize=6)
    a = ax[1, 0]
    for model, col in (("vanilla", ORANGE), ("wgan", BLUE)):
        for s in GAN_SEEDS:
            f = RUNS_DIR / f"train_log_{model}_s{s}.csv"
            if f.exists():
                d = pd.read_csv(f).dropna(subset=["val_fd"])
                a.plot(d.epoch, d.val_fd, color=col, alpha=SEED_ALPHA[s], marker="o", markersize=2,
                       label=f"{MODEL_NAMES[model]} seed {s}")
    a.set_yscale("log"); a.set_xlabel("epoch"); a.set_ylabel("validation Frechet distance")
    a.set_title("(c) Generation quality during training (3 seeds)")
    a.set_ylim(0.015, 10)                                          # room for the legend below the curves
    a.legend(frameon=False, fontsize=5.5, ncol=2, loc="lower left")
    a = ax[1, 1]
    a.plot(v.epoch, v.g_grad_norm, color=ORANGE, label="vanilla: ||grad G||")
    a.plot(w.epoch, w.g_grad_norm, color=BLUE, label="WGAN-GP: ||grad G||")
    a.plot(v.epoch, v.d_grad_norm, color=ORANGE, linestyle=":", label="vanilla: ||grad D||")
    a.plot(w.epoch, w.d_grad_norm, color=BLUE, linestyle=":", label="WGAN-GP: ||grad C||")
    a.set_yscale("log"); a.set_xlabel("epoch"); a.set_ylabel("gradient norm (mean per step)")
    a.set_title("(d) Gradient signal (vanishing-gradient check)")
    a.legend(frameon=False, fontsize=6)
    for a in ax.ravel():
        a.grid(color=GRID, linewidth=0.5)
    fig.tight_layout()
    save(fig, "fig-w5-training.png")


def fig_failure(real_share: float) -> None:
    """Failure-mode ablations and the share of generated danger windows."""
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
    runs = [("vanilla_s42", "vanilla (baseline)", ORANGE),
            ("vanilla_nosmooth_s42", "no smoothing", RED),
            ("vanilla_highlr_s42", "lr 1e-3", YELLOW), ("wgan_s42", "WGAN-GP", BLUE)]
    for run, label, col in runs:
        if not (RUNS_DIR / f"train_log_{run}.csv").exists():
            continue
        d = log(run)
        ev = d.dropna(subset=["val_fd"])
        ax[0].plot(ev.epoch, ev.val_fd, color=col, marker="o", markersize=2, label=label)
        if "vanilla" in run:
            ax[1].plot(d.epoch, d.d_acc_fake.rolling(3, min_periods=1).mean(), color=col, label=label)
    ax[0].set_yscale("log"); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("validation FD")
    ax[0].set_ylim(0.1, 60)
    ax[0].set_title("(a) Quality of the ablations")
    ax[0].legend(frameon=False, fontsize=5.5, ncol=2, loc="upper left")
    ax[1].set_ylim(0, 1.05); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("D accuracy on fakes")
    ax[1].set_title("(b) Discriminator dominance")
    for model, col in (("vanilla", ORANGE), ("wgan", BLUE), ("cwgan", AQUA)):
        for s in GAN_SEEDS:
            f = RUNS_DIR / f"train_log_{model}_s{s}.csv"
            if f.exists():
                d = pd.read_csv(f).dropna(subset=["danger_share"])
                ax[2].plot(d.epoch, 100 * d.danger_share, color=col, alpha=SEED_ALPHA[s],
                           label=MODEL_NAMES[model] if s == 42 else None)
    ax[2].axhline(100 * real_share, color=INK, linestyle="--", linewidth=0.9, label="real data")
    ax[2].set_xlabel("epoch"); ax[2].set_ylabel("danger windows (%)")
    ax[2].set_title("(c) Minority class in the samples"); ax[2].legend(frameon=False, fontsize=5.5)
    for a in ax:
        a.grid(color=GRID, linewidth=0.5)
    fig.tight_layout()
    save(fig, "fig-w5-failure.png")


def fig_augmentation(aug: dict) -> None:
    """Test F1 and PR-AUC of the Workshop 2 LSTM per training condition."""
    conds = [c for c in COND_LABELS if c in aug["summary"]]
    runs = aug["runs"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    for k, metric in enumerate(("f1", "pr_auc")):
        a = ax[k]
        for i, c in enumerate(conds):
            vals = [r["test"][metric] for r in runs if r["condition"] == c]
            col = INK2 if c == "real" else (GRAY if c.startswith("tstr") else BLUE)
            a.barh(i, np.mean(vals), color=col, alpha=0.35 if c.startswith("tstr") else 0.8, height=0.6)
            a.scatter(vals, [i] * len(vals), color=INK, s=8, zorder=3)
            a.text(max(vals) + 0.02, i, f"{np.mean(vals):.3f}", va="center", fontsize=6.5)   # right of the dots
        base = aug["summary"]["real"][f"{metric}_mean"]
        a.axvline(base, color=RED, linestyle="--", linewidth=0.8)
        a.set_yticks(range(len(conds)), [COND_LABELS[c] for c in conds])
        if k == 0:                       # shared y axis: invert once, baseline on top
            a.invert_yaxis()
        a.set_xlabel({"f1": "test F1 (threshold from validation)", "pr_auc": "test PR-AUC"}[metric])
        a.set_xlim(0, 1.08)
        a.grid(axis="x", color=GRID, linewidth=0.5)
    fig.tight_layout()
    save(fig, "fig-w5-augmentation.png")


def fmt(x: float, d: int = 3) -> str:
    """Number for LaTeX (``--`` for missing)."""
    return "--" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def write_tex(q: dict, aug: dict, sel: dict) -> dict:
    """Write the macros and table rows; return the macros."""
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    M = {}
    ref, s = q["reference"], q["selected"]
    rows = []
    order = [("Real windows (train subset)", ref["real_train"]), ("Shuffled steps (control)", ref["shuffled_steps"])]
    order += [(MODEL_NAMES[m], s[m]) for m in ("vanilla", "wgan", "cwgan") if m in s]
    for name, r in order:
        rows.append(f"{name} & {fmt(r['fd'])} & {fmt(r['precision'], 2)} & {fmt(r['recall'], 2)} & "
                    f"{fmt(r['c2st_auc'])} & {fmt(r['physics_median'], 2)} & {fmt(100 * r['danger_share'], 1)} & "
                    f"{fmt(r['label_auc'])} & {fmt(r['corr_gap'], 2)} & {fmt(r['nn_ratio'], 2)} & "
                    f"{fmt(r['dup_ratio'], 2)} \\\\ \\hline")
    (GEN_DIR / "tab_quality.tex").write_text("\n".join(rows) + "\n")
    rows = []
    for model in ("vanilla", "wgan"):
        rs = [q["runs"][f"{model}_s{sd}"] for sd in GAN_SEEDS if f"{model}_s{sd}" in q["runs"]]
        for r in rs:
            mark = " (sel.)" if sel.get(model, {}).get("selected", {}).get("seed") == r["seed"] else ""
            rows.append(f"{MODEL_NAMES[model]} & {r['seed']}{mark} & {r['best_epoch']} & {fmt(r['val_fd'])} & "
                        f"{fmt(r['fd'])} & {fmt(r['precision'], 2)} & {fmt(r['recall'], 2)} & "
                        f"{fmt(r['physics_median'], 2)} & {fmt(100 * r['danger_share'], 1)} \\\\ \\hline")
        if rs:
            f = lambda k: f"${np.mean([r[k] for r in rs]):.3f} \\pm {np.std([r[k] for r in rs]):.3f}$"  # noqa: E731
            rows.append(f"\\textit{{mean $\\pm$ std}} & & & {f('val_fd')} & {f('fd')} & & & & \\\\ \\hline")
            M[f"{model}FDmean"] = f"{np.mean([r['fd'] for r in rs]):.3f}"
            M[f"{model}FDstd"] = f"{np.std([r['fd'] for r in rs]):.3f}"
            M[f"{model}RecMin"] = fmt(min(r["recall"] for r in rs), 2)    # spread across seeds
            M[f"{model}RecMax"] = fmt(max(r["recall"] for r in rs), 2)
            M[f"{model}DangerMax"] = fmt(100 * max(r["danger_share"] for r in rs), 1)
            M[f"{model}DangerMin"] = fmt(100 * min(r["danger_share"] for r in rs), 1)
    for tag, label in (("nosmooth", "Vanilla, no label smoothing"), ("highlr", "Vanilla, lr $10^{-3}$")):
        r = q["runs"].get(f"vanilla_{tag}_s42")
        if r:
            rows.append(f"{label} & 42 & {r['best_epoch']} & {fmt(r['val_fd'])} & {fmt(r['fd'])} & "
                        f"{fmt(r['precision'], 2)} & {fmt(r['recall'], 2)} & {fmt(r['physics_median'], 2)} & "
                        f"{fmt(100 * r['danger_share'], 1)} \\\\ \\hline")
            M[f"{tag}FD"] = fmt(r["fd"])
            M[f"{tag}Recall"] = fmt(r["recall"], 2)
            M[f"{tag}Danger"] = fmt(100 * r["danger_share"], 1)
            M[f"{tag}Prec"] = fmt(r["precision"], 2)
            M[f"{tag}Phys"] = fmt(r["physics_median"], 2)
    r = q["runs"].get("cwgan_s42")
    if r:
        rows.append(f"{MODEL_NAMES['cwgan']} & 42 & {r['best_epoch']} & {fmt(r['val_fd'])} & {fmt(r['fd'])} & "
                    f"{fmt(r['precision'], 2)} & {fmt(r['recall'], 2)} & {fmt(r['physics_median'], 2)} & "
                    f"{fmt(100 * r['danger_share'], 1)} \\\\ \\hline")
    (GEN_DIR / "tab_seeds.tex").write_text("\n".join(rows) + "\n")

    rows = []
    for c, label in COND_LABELS.items():
        if c not in aug["summary"]:
            continue
        a = aug["summary"][c]
        one = len(a["seeds"]) == 1                     # a single seed has no spread to report
        pm = lambda k: f"{a[k + '_mean']:.3f}" if one else f"${a[k + '_mean']:.3f} \\pm {a[k + '_std']:.3f}$"  # noqa: E731
        delta = "--" if c == "real" or not np.isfinite(a["delta_f1_vs_real_mean"]) else \
            f"{a['delta_f1_vs_real_mean']:+.3f}"
        rows.append(f"{label} & {a['n_train']:,} & {100 * a['train_positive_share']:.1f} & {pm('f1')} & "
                    f"{pm('precision')} & {pm('recall')} & {pm('pr_auc')} & {delta} & {len(a['seeds'])} \\\\ \\hline"
                    .replace(",", "{,}"))
        key = c.replace("+", "").replace("_", "")
        M[f"aug{key}F"] = f"{a['f1_mean']:.3f}"
        M[f"aug{key}Fstd"] = f"{a['f1_std']:.3f}"
        M[f"aug{key}PR"] = f"{a['pr_auc_mean']:.3f}"
        M[f"aug{key}ROC"] = f"{a['roc_auc_mean']:.3f}"
        M[f"aug{key}Rec"] = f"{a['recall_mean']:.3f}"
        M[f"aug{key}Prec"] = f"{a['precision_mean']:.3f}"
        M[f"aug{key}Delta"] = delta
    (GEN_DIR / "tab_aug.tex").write_text("\n".join(rows) + "\n")

    for k, r in [("real", ref["real_train"]), ("shuf", ref["shuffled_steps"])] + \
            [(m, s[m]) for m in ("vanilla", "wgan", "cwgan") if m in s]:
        # LaTeX macro names may only contain letters, hence the explicit suffixes
        suffix = {"fd": "FD", "precision": "Prec", "recall": "Rec", "c2st_auc": "Ctst",
                  "physics_median": "Phys", "physics_ok_share": "PhysOK", "danger_share": "Danger",
                  "label_auc": "LabelAUC", "is_w": "IS", "corr_gap": "Corr", "acf_gap": "Acf",
                  "nn_ratio": "NN", "dup_ratio": "Dup"}
        for key, suf in suffix.items():
            key = "is_w2" if key == "is_w" else key
            if key in r:
                pct = key in ("danger_share", "physics_ok_share")
                M[f"{k}{suf}"] = fmt(100 * r[key] if pct else r[key], 1 if pct else 3)
    for m in ("vanilla", "wgan", "cwgan"):
        if m in sel:
            M[f"{m}Seed"] = str(sel[m]["selected"]["seed"])
            M[f"{m}Epoch"] = str(sel[m]["selected"]["best_epoch"])
    return M


def cumulative(aug: dict) -> None:
    """Append the W5 rows to the cumulative W1-W4 table (CSV + LaTeX rows)."""
    cum = pd.read_csv(RUNS_DIR.parent / "workshop4" / "cumulative_results.csv")
    rows = []
    for c in ("real", "real+vanilla", "real+wgan", "real+cwgan", "real+cwgan_danger", "tstr_wgan"):
        if c in aug["summary"]:
            a = aug["summary"][c]
            rows.append({"workshop": "W5", "model": f"LSTM (W2), {CUM_LABELS[c]}",
                         "supervision": {"real": "supervised (retrained, 3 seeds)",
                                         "tstr_wgan": "synthetic only (1 seed)"}.get(c, "real + synthetic (3 seeds)"),
                         "roc_auc": a["roc_auc_mean"], "pr_auc": a["pr_auc_mean"],
                         "precision": a["precision_mean"], "recall": a["recall_mean"], "f1": a["f1_mean"]})
    out = pd.concat([cum, pd.DataFrame(rows)], ignore_index=True)
    out.to_csv(RUNS_DIR / "cumulative_results.csv", index=False)
    lines = []
    for r in out.itertuples():
        lines.append(f"{r.workshop} & {r.model} & {r.supervision} & {r.roc_auc:.3f} & {r.pr_auc:.3f} & "
                     f"{r.precision:.3f} & {r.recall:.3f} & {r.f1:.3f} \\\\ \\hline")
    (GEN_DIR / "tab_cumulative.tex").write_text("\n".join(lines) + "\n")
    print("  wrote cumulative_results.csv and generated/tab_cumulative.tex")


def main() -> None:
    """Build every figure, table and macro of the Workshop 5 report."""
    q = load_json(RUNS_DIR / "quality_results.json")
    aug = load_json(RUNS_DIR / "augmentation_results.json")
    sel = load_json(RUNS_DIR / "selection.json")
    print("=" * 60)
    print("WORKSHOP 5 REPORT ASSETS")
    print("=" * 60)
    fig_training()
    fig_failure(q["reference"]["real_train"]["danger_share"])
    fig_augmentation(aug)
    M = write_tex(q, aug, sel)
    cumulative(aug)
    lines = ["% Auto-generated by src/w5/make_report_w5.py - do not edit by hand"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()]
    (GEN_DIR / "macros.tex").write_text("\n".join(lines) + "\n")
    print(f"  wrote generated/macros.tex ({len(M)} values) and the table rows")


if __name__ == "__main__":
    main()
