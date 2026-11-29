"""
make_report_w6.py - Figures, LaTeX tables and numbers of the Workshop 6 final report.

Machine Learning - Workshop 6 (Medical Domain Adaptation & Clinical Integration)

Everything is computed from the files written by ``transfer.py`` and
``evaluate_medical.py`` (nothing is typed by hand, except the qualitative
notes of the case review, which are the authors' own reading of the figures
and are marked as such in the report):

    runs/workshop6/figures/
        fig-w6-data.png          examples, preprocessing, resolution and augmentation
        fig-w6-training.png      AE pre-training, CNN / Row-LSTM validation AUC, X-ray WGAN-GP
        fig-w6-transfer.png      test AUC of every transfer strategy vs published baselines
        fig-w6-roc.png           ROC and PR curves with the operating points
        fig-w6-threshold.png     threshold sweep and prevalence-adjusted PPV / NPV
        fig-w6-calibration.png   reliability diagram and decision curve
        fig-w6-gradcam.png       15 reviewed test cases: image, Grad-CAM, occlusion
        fig-w6-xai-checks.png    deletion curves, randomisation check, border share
        fig-w6-failures.png      the five failure modes
        fig-w6-subgroups.png     hidden-stratification audit
        fig-w6-gan.png           real vs synthetic normal X-rays
    runs/workshop6/generated/
        macros.tex and tab_*.tex (table rows)

Usage
-----
    python src/w6/make_report_w6.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from w6.medical_metrics import choose_thresholds, confusion_metrics  # noqa: E402
from w6.medical_preprocessing import (FIG_DIR, GEN_DIR, RUNS_DIR, augment_batch,  # noqa: E402
                                      contrast_normalise, load_medical, load_raw)

PRED_DIR, LOG_DIR, EXPL_DIR = RUNS_DIR / "preds", RUNS_DIR / "logs", RUNS_DIR / "explanations"
SEEDS = (42, 7, 99)

# Palette shared with the earlier workshops
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID, GRAY, RED, PURPLE = "#0b0b0b", "#52514e", "#e4e3df", "#9a9993", "#c0392b", "#7b5ea7"
SOURCE_COLORS = {"W1": GRAY, "W2": ORANGE, "W4": BLUE, "W5": AQUA}
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": GRAY,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 220,
})

# Every transfer run of the report: prefix -> (source workshop, description, strategy, LaTeX key).
# A prefix without "_s<seed>" is a 3-seed design (mean +- std is reported).
RUNS = [
    ("w1_lr_r28", "W1", "Logistic regression on pixels (28 px)", "method reuse", "WoneLR"),
    ("w1_rf_r28", "W1", "Random forest on pixels (28 px)", "method reuse", "WoneRF"),
    ("w1_gb_r28", "W1", "Gradient boosting on pixels (28 px)", "method reuse", "WoneGB"),
    ("rowlstm_scratch_r64_s42", "W2", "Row-LSTM, random initialisation", "architecture reuse", "RowScratch"),
    ("rowlstm_w2_finetune_r64_s42", "W2", "Row-LSTM, W2 weights fine-tuned", "hybrid", "RowFinetune"),
    ("rowlstm_w2_frozen_r64_s42", "W2", "Row-LSTM, W2 weights frozen", "feature reuse", "RowFrozen"),
    ("rowlstm_random_frozen_r64_s42", "W2", "Row-LSTM, random weights frozen", "control", "RowRandom"),
    ("cnn_scratch_r64", "W2", "CNN, W2 recipe, from scratch", "method reuse", "Scratch"),
    ("cnn_ae_frozen_r64_s42", "W4", "CNN, AE encoder frozen", "feature reuse", "AEFrozen"),
    ("cnn_ae_r64", "W4", "CNN, AE encoder fine-tuned", "hybrid", "AE"),
    ("anomaly_ae_r64", "W4", "AE anomaly score (normal X-rays only)", "unsupervised", "Anomaly"),
    ("cnn_ae_r64_balgan_s42", "W5", "CNN, AE init. + WGAN-GP normals", "synthetic data", "Balgan"),
]
# Ablations of the main design (all seed 42, compared with cnn_ae_r64_s42)
ABLATIONS = [
    ("cnn_ae_r64_s42", "Full model (AE init., medical prep. and aug., class weights)", "Full"),
    ("cnn_scratch_r64_s42", "(1) No domain transfer: random initialisation", "Scratch"),
    ("cnn_ae_frozen_r64_s42", "(1b) Transferred encoder frozen (feature reuse only)", "AEFrozen"),
    ("cnn_ae_r64_noprep_s42", "(2) No medical preprocessing (no contrast stretch / CLAHE)", "Noprep"),
    ("cnn_ae_r64_balnone_s42", "(3) No class balancing (plain BCE)", "Balnone"),
    ("cnn_ae_r64_balgan_s42", "(3b) Balancing with W5-style synthetic normals", "Balgan"),
    ("cnn_ae_r64_auggeneric_s42", "(4) Generic augmentation (flips, $\\pm30^\\circ$)", "Auggeneric"),
    ("cnn_scratch_r28_s42", "(5a) Resolution 28 px (from scratch; $\\Delta$ vs.\\ 64 px from scratch)", "Rtwentyeight"),
    ("cnn_scratch_r128_s42", "(5b) Resolution 128 px (from scratch; $\\Delta$ vs.\\ 64 px from scratch)", "Ronetwentyeight"),
]
# Reference run of each ablation for the paired difference (default: the full model)
ABL_REF = {"cnn_scratch_r28_s42": "cnn_scratch_r64_s42", "cnn_scratch_r128_s42": "cnn_scratch_r64_s42"}
OP_KEYS = {"default": "Def", "youden": "You", "screening": "Scr", "confirmatory": "Conf"}
OP_LABELS = {"default": "Default ($t=0.5$)", "youden": "Youden (balanced)",
             "screening": "Screening (sens.\\ $\\geq 0.95$ on val.)",
             "confirmatory": "Confirmatory (spec.\\ $\\geq 0.90$ on val.)"}

# Qualitative review of the 15 cases (fig-w6-gradcam.png), written by the authors after
# looking at the figure. They are NOT expert annotations (no radiologist was available).
CASE_NOTES = {
    1: "Called positive only because the validation threshold is very low (0.03). Map on the right upper zone and clavicle, occlusion at the image edge: weak, partly non-anatomical evidence.",
    2: "Hazy lower zones; Grad-CAM over both bases and the cardiac border. Plausible location; occlusion points to the mediastinum.",
    3: "Grad-CAM forms a band across both lower zones (plausible); occlusion sits on the spine and mediastinum (not plausible).",
    4: "Unusual, tightly cropped and rotated film. Map over the right lung field; the framing itself is atypical.",
    5: "Dense bilateral lower-zone opacity, visible even at 64 px. The map covers it: the clearest correct case.",
    6: "Clear lungs. Evidence for `normal' is spread over both lung fields, not on a single structure.",
    7: "Clear lungs; diffuse bilateral map, occlusion on the right paracardiac region. Consistent with case 6.",
    8: "Map on the right upper and mid zone. Plausible region, but no specific normal structure is highlighted.",
    9: "Probability (0.03) just above the threshold. Map on the right mid zone; an uncertain case near the threshold.",
    10: "Small radiograph inside a large black frame. Grad-CAM falls on the empty border: decided by acquisition format, not anatomy.",
    11: "Bright film with a prominent cardiac and mediastinal silhouette. The map is on that silhouette; we see no opacity.",
    12: "Map on the left base and heart border. We cannot see an opacity; possibly the normal cardiac shadow.",
    13: "Missed. Map on both upper zones, occlusion at the bottom edge. Any opacity is not visible to us at 64 px.",
    14: "Missed. Map spread over both mid and upper zones; the findings may be too subtle at this resolution.",
    15: "Missed. Map on the upper zones and right base. The model's `normal' evidence resembles that of cases 6--8.",
}
# Harm and detection of each failure mode (clinical reasoning, see Section X of the report)
FAILURE_TEXT = {
    "confident miss": ("Delayed antibiotics; deterioration of a sick child sent home.",
                       "Clinical findings (fever, tachypnoea, crackles, SpO$_2$) contradict a normal read; second read."),
    "confident false alarm": ("Unnecessary antibiotics and follow-up; resistance; parental anxiety.",
                              "Radiologist overrules; Grad-CAM over a normal area prompts scrutiny."),
    "non-anatomical attention": ("Decision driven by labels, devices or borders: unsafe on new sites.",
                                 "Saliency outside the lungs is visible in the overlay; reject such reads."),
    "acquisition quality": ("Under- or over-exposed films produce unreliable calls.",
                            "Image-quality check before inference; repeat the film."),
    "borderline decision": ("Coin-flip call near the threshold; harm depends on the side.",
                            "Report the probability and an ``uncertain'' band instead of a hard label."),
}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def save(fig: plt.Figure, name: str) -> None:
    """Save a figure in ``runs/workshop6/figures``."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved figures/{name}")


def fmt(x, d: int = 3) -> str:
    """Number for LaTeX (``--`` when missing)."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    return f"{x:.{d}f}"


def pct(x, d: int = 1) -> str:
    """Percentage for LaTeX (value in [0, 1])."""
    return "--" if x is None or not np.isfinite(x) else f"{100 * x:.{d}f}"


class Macros(dict):
    """LaTeX macros: names may only contain letters."""

    def __setitem__(self, key: str, value) -> None:
        assert key.isalpha(), f"invalid macro name {key}"
        super().__setitem__(key, str(value))


def load_preds() -> dict:
    """Every prediction file: name -> dict(y_val, p_val, y_test, p_test, meta)."""
    out = {}
    for f in sorted(PRED_DIR.glob("*.npz")):
        d = np.load(f)
        out[f.stem] = {**{k: d[k] for k in d.files}, "meta": json.loads(f.with_suffix(".json").read_text())}
    return out


def run_names(prefix: str, R: dict) -> list:
    """Run names of a prefix: itself, or the three seeds of a design."""
    if prefix in R["runs"]:
        return [prefix]
    return [f"{prefix}_s{s}" for s in SEEDS if f"{prefix}_s{s}" in R["runs"]]


def stat(R: dict, names: list, getter) -> tuple:
    """Mean and std of a metric over runs."""
    v = [getter(R["runs"][n]) for n in names]
    return float(np.mean(v)), float(np.std(v)) if len(v) > 1 else float("nan")


def show(ax, img, title: str = "", cmap="gray", **kw) -> None:
    """Image panel without axes."""
    ax.imshow(img, cmap=cmap, **kw)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=6.5, pad=2)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def fig_data(data) -> None:
    """Examples, preprocessing, resolutions and the two augmentation policies."""
    raw = data.raw["train"]
    y = data.y["train"].numpy()
    rng = np.random.default_rng(3)
    idx = np.r_[rng.choice(np.flatnonzero(y == 0), 4, replace=False),
                rng.choice(np.flatnonzero(y == 1), 4, replace=False)]
    proc = contrast_normalise(raw[idx])
    fig, ax = plt.subplots(4, 8, figsize=(7.2, 4.0))
    for k, i in enumerate(idx):
        lab = "normal" if y[i] == 0 else "pneumonia"
        show(ax[0, k], raw[i], lab, vmin=0, vmax=255)
        show(ax[1, k], proc[k], vmin=0, vmax=1)
    ax[0, 0].set_ylabel("raw", fontsize=7)
    ax[1, 0].set_ylabel("CLAHE", fontsize=7)
    i = idx[0]
    raws = {r: load_raw(r)["train"][0][i] for r in (28, 64, 128)}
    for k, r in enumerate((28, 64, 128)):
        show(ax[2, k], raws[r], f"{r} x {r} px", vmin=0, vmax=255)
    ax[2, 3].axis("off")
    x = data.X["train"][idx[4]:idx[4] + 1].repeat(4, 1, 1, 1)
    g = torch.Generator().manual_seed(0)
    med = data.to_display(augment_batch(x, "medical", g))[:, 0]
    gen = data.to_display(augment_batch(x, "generic", g))[:, 0]
    for k in range(4):
        show(ax[2, 4 + k], med[k], "medical aug." if k == 0 else "", vmin=0, vmax=1)
        show(ax[3, 4 + k], gen[k], "generic aug." if k == 0 else "", vmin=0, vmax=1)
    for a_ in ax.ravel():                       # keep row labels visible on image panels
        a_.yaxis.label.set_color(INK2)
    for k in range(4):
        ax[3, k].axis("off")
    ax[3, 0].text(0, 0.5, "Medical augmentation: rotation $\\pm10^\\circ$, shift 6 %,\nscale 0.92-1.08, "
                  "contrast / brightness $\\pm10$ %, no flips.\nGeneric augmentation: rotation $\\pm30^\\circ$,\n"
                  "scale 0.8-1.2, horizontal flips (heart on the wrong side).",
                  transform=ax[3, 0].transAxes, fontsize=6.3, va="center", color=INK2)
    fig.subplots_adjust(wspace=0.05, hspace=0.25)
    save(fig, "fig-w6-data.png")


def fig_training(R: dict) -> None:
    """Pre-training, supervised training and X-ray GAN curves."""
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.0))
    f = LOG_DIR / "ae_pretrain_r64.csv"
    if f.exists():
        d = pd.read_csv(f)
        ax[0].plot(d.epoch, d.train_mse, color=BLUE, label="train")
        ax[0].plot(d.epoch, d.val_mse, color=ORANGE, label="validation")
        ax[0].legend(frameon=False)
    ax[0].set_title("(a) AE pre-training (W4)"); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("MSE")
    for prefix, col, lab in (("cnn_ae_r64", BLUE, "AE init."), ("cnn_scratch_r64", GRAY, "scratch")):
        for k, s in enumerate(SEEDS):
            f = LOG_DIR / f"{prefix}_s{s}.csv"
            if f.exists():
                d = pd.read_csv(f)
                ax[1].plot(d.epoch, d.val_auc, color=col, alpha=1 - 0.3 * k, label=lab if k == 0 else None)
    ax[1].set_title("(b) CNN validation AUC"); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("AUC")
    ax[1].set_ylim(0.9, 1.0); ax[1].legend(frameon=False)
    for v, col in (("w2_frozen", ORANGE), ("random_frozen", GRAY), ("w2_finetune", RED), ("scratch", INK2)):
        f = LOG_DIR / f"rowlstm_{v}_r64_s42.csv"
        if f.exists():
            d = pd.read_csv(f)
            ax[2].plot(d.epoch, d.val_auc, color=col, label=v.replace("_", " "))
    ax[2].set_title("(c) Row-LSTM validation AUC (W2)"); ax[2].set_xlabel("epoch")
    ax[2].set_ylim(0.66, 1.0)                                  # room for the legend below the curves
    ax[2].legend(frameon=False, fontsize=5.5, ncol=2, loc="lower right")
    f = LOG_DIR / "xray_wgan_normal.csv"
    if f.exists():
        d = pd.read_csv(f)
        ax[3].plot(d.epoch, d.w_dist, color=AQUA, label="Wasserstein est.")
        ax[3].plot(d.epoch, d.gp, color=YELLOW, label="gradient penalty")
        ax[3].legend(frameon=False, fontsize=5.5)
    ax[3].set_title("(d) X-ray WGAN-GP (W5)"); ax[3].set_xlabel("epoch")
    for a in ax:
        a.grid(color=GRID, linewidth=0.5)
    fig.tight_layout()
    save(fig, "fig-w6-training.png")


def fig_transfer(R: dict) -> None:
    """Test AUC of every transfer strategy, grouped by source workshop."""
    rows = []
    for prefix, src, label, strat, _ in RUNS:
        names = run_names(prefix, R)
        if names:
            vals = [R["runs"][n]["test_auc"] for n in names]
            rows.append((src, label, strat, vals))
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    for i, (src, label, strat, vals) in enumerate(rows):
        ax.barh(i, np.mean(vals), color=SOURCE_COLORS[src], height=0.62, alpha=0.85)
        if len(vals) > 1:
            ax.scatter(vals, [i] * len(vals), color=INK, s=7, zorder=3)
        ax.text(max(max(vals), 0.5) + 0.004, i, f"{np.mean(vals):.3f}", va="center", fontsize=6.5,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.3), zorder=4)
    ax.set_yticks(range(len(rows)), [f"{r[0]}: {r[1]}" for r in rows])
    ax.invert_yaxis()
    for auc, lab, ls in ((0.944, "ResNet-18, 28 px", ":"), (0.962, "ResNet-50, 224 px", "--"),
                         (0.991, "Google AutoML Vision", "-.")):
        ax.axvline(auc, color=RED, linestyle=ls, linewidth=0.9, label=f"MedMNIST v2: {lab} ({auc})")
    ax.set_xlim(0.5, 1.02)
    ax.set_xlabel("test ROC-AUC (624 images); dots: individual seeds")
    ax.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.4, -0.16), ncol=3)
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    save(fig, "fig-w6-transfer.png")


def fig_roc(R: dict, P: dict) -> None:
    """ROC and precision-recall curves of the selected model and key comparators."""
    sel = R["selected"]["run"]
    comp = [(sel, "selected CNN (AE init.)", BLUE, 1.6),
            ("cnn_scratch_r64_s42", "CNN from scratch", GRAY, 1.0),
            ("rowlstm_w2_frozen_r64_s42", "Row-LSTM, W2 frozen", ORANGE, 1.0),
            ("w1_gb_r28", "W1 gradient boosting", INK2, 1.0),
            ("anomaly_ae_r64", "AE anomaly score", PURPLE, 1.0)]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for name, lab, col, lw in comp:
        if name not in P:
            continue
        y, p = P[name]["y_test"], P[name]["p_test"]
        fpr, tpr, _ = roc_curve(y, p)
        ax[0].plot(fpr, tpr, color=col, linewidth=lw, label=f"{lab} ({roc_auc_score(y, p):.3f})")
        pr, rc, _ = precision_recall_curve(y, p)
        ax[1].plot(rc, pr, color=col, linewidth=lw, label=lab)
    rep = R["selected"]["report"]
    markers = {"default": "o", "youden": "s", "screening": "^", "confirmatory": "D"}
    for op, mk in markers.items():
        m = rep[op]
        ax[0].scatter(1 - m["specificity"], m["sensitivity"], marker=mk, color=RED, s=22, zorder=4,
                      label=f"{op} (t={m['threshold']:.2f})")
        ax[1].scatter(m["sensitivity"], m["ppv"], marker=mk, color=RED, s=22, zorder=4)
    ax[0].plot([0, 1], [0, 1], color=GRID, linestyle="--")
    ax[0].set_xlabel("1 - specificity"); ax[0].set_ylabel("sensitivity"); ax[0].set_title("(a) ROC (test)")
    ax[0].legend(frameon=False, fontsize=5.5, loc="lower right")
    ax[1].axhline(rep["threshold_free"]["prevalence"], color=GRID, linestyle="--")
    ax[1].set_xlabel("sensitivity (recall)"); ax[1].set_ylabel("PPV (precision)")
    ax[1].set_title("(b) Precision-recall (test)"); ax[1].set_ylim(0.55, 1.01)
    for a in ax:
        a.grid(color=GRID, linewidth=0.5)
    fig.tight_layout()
    save(fig, "fig-w6-roc.png")


def fig_threshold(R: dict) -> None:
    """Threshold sweep on test and PPV / NPV as a function of prevalence."""
    s = R["selected"]
    sw = s["sweep"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for k, col in (("sensitivity", RED), ("specificity", BLUE), ("ppv", ORANGE), ("npv", AQUA)):
        ax[0].plot(sw["threshold"], sw[k], color=col, label=k.upper() if len(k) == 3 else k)
    for op, ls in (("youden", "--"), ("screening", ":"), ("confirmatory", "-.")):
        ax[0].axvline(s["thresholds"][op], color=INK2, linestyle=ls, linewidth=0.8, label=f"{op} threshold")
    ax[0].set_xlabel("decision threshold"); ax[0].set_ylabel("value on the test set")
    ax[0].set_title("(a) Operating characteristics vs threshold"); ax[0].legend(frameon=False, fontsize=5.5)
    q = np.linspace(0.01, 0.99, 99)
    for op, col in (("youden", BLUE), ("screening", RED), ("confirmatory", PURPLE)):
        m = s["report"][op]
        se, sp = m["sensitivity"], m["specificity"]
        ppv = se * q / (se * q + (1 - sp) * (1 - q))
        npv = sp * (1 - q) / (sp * (1 - q) + (1 - se) * q)
        ax[1].plot(q, ppv, color=col, label=f"PPV, {op}")
        ax[1].plot(q, npv, color=col, linestyle="--", label=f"NPV, {op}")
    for v, lab in ((s["report"]["threshold_free"]["prevalence"], "test"), (0.742, "train")):
        ax[1].axvline(v, color=GRAY, linewidth=0.7)
        ax[1].text(v, 0.45, lab, fontsize=6, color=INK2, rotation=90, va="bottom", ha="right")
    ax[1].set_xlabel("prevalence of pneumonia"); ax[1].set_ylabel("predictive value")
    ax[1].set_title("(b) PPV / NPV under other prevalences (Bayes)")
    ax[1].legend(frameon=False, fontsize=5.2, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 0.01))
    for a in ax:
        a.grid(color=GRID, linewidth=0.5)
    fig.tight_layout()
    save(fig, "fig-w6-threshold.png")


def fig_calibration(R: dict) -> None:
    """Reliability diagram (before / after temperature scaling) and decision curve."""
    s = R["selected"]
    rel = s["reliability"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    ax[0].plot([0, 1], [0, 1], color=GRID, linestyle="--")
    ax[0].plot(rel["mean_p"], rel["freq"], "o-", color=BLUE, markersize=3,
               label=f"uncalibrated (ECE {s['report']['threshold_free']['ece']:.3f})")
    ax[0].plot(rel["mean_p_cal"], rel["freq_cal"], "s-", color=ORANGE, markersize=3,
               label=f"temperature T={s['temperature']:.2f} (ECE {s['ece_calibrated']:.3f})")
    ax[0].set_xlabel("predicted probability of pneumonia"); ax[0].set_ylabel("observed frequency")
    ax[0].set_title("(a) Reliability (test)"); ax[0].legend(frameon=False, fontsize=6)
    dc = s["decision_curve"]
    ax[1].plot(dc["pt"], dc["model"], color=BLUE, label="selected model")
    ax[1].plot(dc["pt"], dc["treat_all"], color=GRAY, label="treat all")
    ax[1].axhline(0, color=INK2, linewidth=0.8, label="treat none")
    ax[1].set_ylim(-0.1, max(dc["model"]) + 0.05)
    ax[1].set_xlabel("threshold probability $p_t$"); ax[1].set_ylabel("net benefit")
    ax[1].set_title("(b) Decision curve (test)"); ax[1].legend(frameon=False, fontsize=6)
    for a in ax:
        a.grid(color=GRID, linewidth=0.5)
    fig.tight_layout()
    save(fig, "fig-w6-calibration.png")


def overlay(ax, img, heat, title=""):
    """Grey image with a semi-transparent heat map."""
    show(ax, img, title, vmin=0, vmax=1)
    ax.imshow(heat, cmap="jet", alpha=0.42, vmin=0, vmax=1)


def fig_gradcam(R: dict, data, E) -> None:
    """15 reviewed cases: image, Grad-CAM and occlusion (3 cases per row)."""
    cases = R["explanations"]["cases"]
    cams, occ = E["cams"].astype(np.float32), E["occlusion_cases"]
    disp = data.to_display(data.X["test"])[:, 0]
    rows = int(np.ceil(len(cases) / 3))
    fig, ax = plt.subplots(rows, 9, figsize=(7.2, 1.12 * rows + 0.4))
    ax = np.atleast_2d(ax)
    fig.subplots_adjust(wspace=0.03, hspace=0.42, left=0.01, right=0.99, top=0.95, bottom=0.01)
    for k, c in enumerate(cases):
        r, col = k // 3, 3 * (k % 3)
        i = c["index"]
        lab = "pneumonia" if c["label"] == 1 else "normal"
        show(ax[r, col], disp[i], vmin=0, vmax=1)
        overlay(ax[r, col + 1], disp[i], cams[i])
        overlay(ax[r, col + 2], disp[i], occ[k])
        if r == 0:
            for j, t in enumerate(("image", "Grad-CAM", "occlusion")):
                ax[r, col + j].text(0.5, -0.08, t, transform=ax[r, col + j].transAxes, ha="center",
                                    va="top", fontsize=5.5, color=INK2)
        b0, b2 = ax[r, col].get_position(), ax[r, col + 2].get_position()
        col_c = {"TP": AQUA, "TN": BLUE, "FP": ORANGE, "FN": RED}[c["outcome"]]
        fig.text((b0.x0 + b2.x1) / 2, b0.y1 + 0.006, f"#{k + 1}  {c['outcome']}  (truth: {lab}, p = {c['prob']:.2f})",
                 ha="center", va="bottom", fontsize=6.5, color=col_c, fontweight="bold")
    for k in range(len(cases), rows * 3):
        for j in range(3):
            ax[k // 3, 3 * (k % 3) + j].axis("off")
    save(fig, "fig-w6-gradcam.png")


def fig_xai_checks(R: dict) -> None:
    """Faithfulness (deletion), sanity (randomisation) and anatomical-plausibility proxy."""
    e = R["explanations"]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3))
    x = np.linspace(0, 1, len(e["deletion_curve_gradcam"]))
    ax[0].plot(x, e["deletion_curve_gradcam"], color=BLUE, label=f"Grad-CAM order (AUC {e['deletion_auc_gradcam']:.3f})")
    ax[0].plot(x, e["deletion_curve_random"], color=GRAY, label=f"random order (AUC {e['deletion_auc_random']:.3f})")
    ax[0].set_xlabel("share of pixels removed (blurred)"); ax[0].set_ylabel("predicted-class probability")
    ax[0].set_title("(a) Deletion curves (200 test images)")
    ax[0].legend(frameon=False, fontsize=6, loc="center right", bbox_to_anchor=(1.0, 0.42))
    rho = np.asarray(e.get("randomisation_spearman", []), dtype=float)
    if rho.size:
        ax[1].hist(rho[np.isfinite(rho)], bins=20, color=PURPLE, alpha=0.8)
    ax[1].axvline(e["randomisation_spearman_mean"], color=INK, linestyle="--",
                  label=f"mean rho = {e['randomisation_spearman_mean']:.2f}")
    ax[1].set_xlabel("Spearman rho (trained vs randomised)"); ax[1].set_ylabel("images")
    ax[1].set_title("(b) Model-randomisation check"); ax[1].legend(frameon=False, fontsize=6)
    bf = e["border_fraction_mean"]
    keys = [k for k in ("TP", "TN", "FP", "FN") if k in bf]
    ax[2].bar(keys, [bf[k] for k in keys], color=[AQUA, BLUE, ORANGE, RED][:len(keys)])
    ax[2].axhline(e["border_area_share"], color=INK, linestyle="--", linewidth=0.9,
                  label=f"area of the band ({e['border_area_share']:.2f})")
    ax[2].set_ylabel("Grad-CAM share in border band"); ax[2].set_ylim(0, 1)
    ax[2].set_title("(c) Attention outside the thorax"); ax[2].legend(frameon=False, fontsize=6)
    for a in ax:
        a.grid(color=GRID, linewidth=0.5)
    fig.tight_layout()
    save(fig, "fig-w6-xai-checks.png")


def fig_failures(R: dict, data, E) -> None:
    """One concrete test case per failure mode (image and Grad-CAM)."""
    fails = R["failures"]
    cams = E["cams"].astype(np.float32)
    disp = data.to_display(data.X["test"])[:, 0]
    fig, ax = plt.subplots(2, len(fails), figsize=(7.2, 3.2))
    ax = np.atleast_2d(ax).reshape(2, -1)
    for k, f in enumerate(fails):
        i = f["index"]
        lab = "pneumonia" if f["label"] == 1 else "normal"
        show(ax[0, k], disp[i], f"{chr(65 + k)}: {f['mode']}\ntruth {lab}, p={f['prob']:.2f}", vmin=0, vmax=1)
        overlay(ax[1, k], disp[i], cams[i], f"border share {f['border_fraction']:.2f}")
    fig.subplots_adjust(wspace=0.06, hspace=0.3)
    save(fig, "fig-w6-failures.png")


def fig_subgroups(R: dict) -> None:
    """AUC, sensitivity and specificity inside each stratum (three families of strata)."""
    sg = R["subgroups"]
    fams = [("exposure", "(a) Exposure terciles"), ("contrast", "(b) Contrast terciles"),
            ("latent", "(c) Clusters of the model's features")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True,
                             gridspec_kw={"width_ratios": [3, 3, 4]})
    for ax, (fam, title) in zip(axes, fams):
        rows = sg[fam]
        x = np.arange(len(rows))
        for k, (m, col) in enumerate((("auc", INK2), ("sensitivity", RED), ("specificity", BLUE))):
            v = [r[m] if np.isfinite(r[m]) else 0.0 for r in rows]
            ax.bar(x + (k - 1) * 0.27, v, width=0.26, color=col, label=m if fam == "exposure" else None)
            for xi, (vi, r) in enumerate(zip(v, rows)):         # make zero / undefined bars visible
                if vi < 0.05:
                    ax.text(xi + (k - 1) * 0.27, 0.02, "n/a" if not np.isfinite(r[m]) else f"{vi:.2f}",
                            rotation=90, ha="center", va="bottom", fontsize=5.2, color=col)
        ax.set_xticks(x, [f"{r['stratum'].split()[-1]}\nn={r['n']}\n{100 * r['prevalence']:.0f}% pn." for r in rows],
                      fontsize=5.8)
        ax.set_title(title, fontsize=7.5)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", color=GRID, linewidth=0.5)
    axes[0].set_ylabel("test value (Youden threshold)")
    fig.legend(frameon=False, ncol=3, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    save(fig, "fig-w6-subgroups.png")


def fig_gan(data) -> None:
    """Real normal X-rays versus samples of the X-ray WGAN-GP (W5 transfer)."""
    files = sorted((RUNS_DIR / "gan_samples").glob("epoch_*.npz"))
    if not files:
        return
    last = np.load(files[-1])["samples"][:, 0]
    first = np.load(files[0])["samples"][:, 0]
    real = data.to_display(data.X["train"][data.y["train"] == 0][:8])[:, 0]
    fig, ax = plt.subplots(3, 8, figsize=(7.2, 2.9))
    for k in range(8):
        show(ax[0, k], real[k], "real normal" if k == 0 else "", vmin=0, vmax=1)
        show(ax[1, k], last[k], f"synthetic, epoch {files[-1].stem.split('_')[1].lstrip('0')}" if k == 0 else "",
             vmin=0, vmax=1)
        show(ax[2, k], first[k], "synthetic, epoch 1" if k == 0 else "", vmin=0, vmax=1)
    fig.subplots_adjust(wspace=0.04, hspace=0.2)
    save(fig, "fig-w6-gan.png")


# --------------------------------------------------------------------------- #
# Tables and macros
# --------------------------------------------------------------------------- #
def tables(R: dict, data) -> Macros:
    """Write every table and return the macros."""
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    M = Macros()
    # ---- data ---------------------------------------------------------------
    for split, key in (("train", "Train"), ("val", "Val"), ("test", "Test")):
        y = data.y[split].numpy()
        M[f"n{key}"] = f"{len(y):,}".replace(",", "{,}")
        M[f"prev{key}"] = pct(y.mean())
        M[f"nNormal{key}"] = f"{int((y == 0).sum()):,}".replace(",", "{,}")
        M[f"nPneu{key}"] = f"{int((y == 1).sum()):,}".replace(",", "{,}")

    # ---- transfer table -----------------------------------------------------
    rows = []
    for prefix, src, label, strat, key in RUNS:
        names = run_names(prefix, R)
        if not names:
            continue
        g = lambda f: stat(R, names, f)  # noqa: E731
        va, _ = g(lambda r: r["val_auc"])
        ta, ts = g(lambda r: r["test_auc"])
        pa, _ = g(lambda r: r["test_pr_auc"])
        se, _ = g(lambda r: r["youden"]["sensitivity"])
        sp, _ = g(lambda r: r["youden"]["specificity"])
        ac, _ = g(lambda r: r["default"]["accuracy"])
        ec, _ = g(lambda r: r["ece"])
        auc = f"${ta:.3f} \\pm {ts:.3f}$" if len(names) > 1 else f"{ta:.3f}"
        rows.append(f"{src} & {label} & {strat} & {len(names)} & {va:.3f} & {auc} & {pa:.3f} & "
                    f"{se:.3f} & {sp:.3f} & {ac:.3f} & {ec:.3f} \\\\ \\hline")
        M[f"auc{key}"] = f"{ta:.3f}"
        M[f"valauc{key}"] = f"{va:.3f}"
        M[f"acc{key}"] = f"{ac:.3f}"
        M[f"sens{key}"] = f"{se:.3f}"
        M[f"spec{key}"] = f"{sp:.3f}"
        if len(names) > 1:
            M[f"aucstd{key}"] = f"{ts:.3f}"
    (GEN_DIR / "tab_transfer.tex").write_text("\n".join(rows) + "\n")

    # ---- ablations ------------------------------------------------------------
    rows = []
    base = R["runs"].get("cnn_ae_r64_s42")
    for name, label, key in ABLATIONS:
        r = R["runs"].get(name)
        if r is None:
            continue
        ref = R["runs"].get(ABL_REF.get(name, "cnn_ae_r64_s42"), base)
        d = "--" if name == "cnn_ae_r64_s42" else f"{r['test_auc'] - ref['test_auc']:+.3f}"
        rows.append(f"{label} & {r['test_auc']:.3f} & {d} & {r['youden']['sensitivity']:.3f} & "
                    f"{r['youden']['specificity']:.3f} & {r['default']['accuracy']:.3f} & {r['ece']:.3f} \\\\ \\hline")
        M[f"abl{key}"] = f"{r['test_auc']:.3f}"
        M[f"abl{key}Delta"] = d
        M[f"abl{key}Acc"] = f"{r['default']['accuracy']:.3f}"
        M[f"abl{key}Sens"] = f"{r['youden']['sensitivity']:.3f}"
        M[f"abl{key}Spec"] = f"{r['youden']['specificity']:.3f}"
        M[f"abl{key}SensDef"] = f"{r['default']['sensitivity']:.3f}"
        M[f"abl{key}SpecDef"] = f"{r['default']['specificity']:.3f}"
        M[f"abl{key}ECE"] = f"{r['ece']:.3f}"
    (GEN_DIR / "tab_ablation.tex").write_text("\n".join(rows) + "\n")

    # ---- designs (3 seeds) and selection -------------------------------------
    for d, key in (("cnn_ae_r64", "AE"), ("cnn_scratch_r64", "Scratch")):
        st = R["designs"].get(d, {})
        if st:
            M[f"design{key}Val"] = f"{st['val_auc_mean']:.4f}"
            M[f"design{key}Test"] = f"{st['test_auc_mean']:.3f}"
            M[f"design{key}TestStd"] = f"{st['test_auc_std']:.3f}"
    s = R["selected"]
    M["selRun"] = s["run"].replace("_", "\\_")
    M["selSeed"] = s["run"].rsplit("_s", 1)[1]
    M["selDesign"] = "autoencoder pre-training" if "ae" in s["design"] else "training from scratch"
    t = s["report"]["threshold_free"]
    M["selAUC"], M["selAUClo"], M["selAUChi"] = fmt(t["auc"]), fmt(t["auc_ci"][0]), fmt(t["auc_ci"][1])
    M["selPR"], M["selPRlo"], M["selPRhi"] = fmt(t["pr_auc"]), fmt(t["pr_auc_ci"][0]), fmt(t["pr_auc_ci"][1])
    M["selECE"], M["selBrier"] = fmt(t["ece"]), fmt(t["brier"])
    M["selECEcal"], M["selBriercal"], M["selTemp"] = fmt(s["ece_calibrated"]), fmt(s["brier_calibrated"]), \
        fmt(s["temperature"], 2)
    M["selValAUC"] = fmt(R["runs"][s["run"]]["val_auc"], 4)
    rows = []
    for op, key in OP_KEYS.items():
        m = s["report"][op]
        ci = lambda k: f"[{m[k + '_ci'][0]:.3f}, {m[k + '_ci'][1]:.3f}]"  # noqa: E731
        rows.append(f"{OP_LABELS[op]} & {m['threshold']:.3f} & {m['sensitivity']:.3f} {ci('sensitivity')} & "
                    f"{m['specificity']:.3f} {ci('specificity')} & {m['ppv']:.3f} {ci('ppv')} & "
                    f"{m['npv']:.3f} {ci('npv')} & {m['f1']:.3f} & {m['accuracy']:.3f} & "
                    f"{m['fn']} & {m['fp']} \\\\ \\hline")
        for k, lab in (("sensitivity", "Sens"), ("specificity", "Spec"), ("ppv", "PPV"), ("npv", "NPV"),
                       ("f1", "Fone"), ("accuracy", "Acc")):
            M[f"{key}{lab}"] = fmt(m[k])
            M[f"{key}{lab}lo"], M[f"{key}{lab}hi"] = fmt(m[k + "_ci"][0]), fmt(m[k + "_ci"][1])
        M[f"{key}Thr"] = fmt(m["threshold"])
        M[f"{key}FN"], M[f"{key}FP"], M[f"{key}TP"], M[f"{key}TN"] = m["fn"], m["fp"], m["tp"], m["tn"]
    (GEN_DIR / "tab_operating.tex").write_text("\n".join(rows) + "\n")

    # ---- simulated local re-validation (thresholds chosen on half of the test set) ----
    loc = s.get("local")
    if loc:
        rows = []
        for op, key in (("youden", "You"), ("screening", "Scr"), ("confirmatory", "Conf")):
            m = loc[op]
            cell = lambda k: f"{m[k]['mean']:.3f} [{m[k]['lo']:.2f}, {m[k]['hi']:.2f}]"  # noqa: E731
            rows.append(f"{OP_LABELS[op]} & {cell('threshold')} & {cell('sensitivity')} & {cell('specificity')} & "
                        f"{cell('ppv')} & {cell('npv')} \\\\ \\hline")
            for k, lab in (("threshold", "Thr"), ("sensitivity", "Sens"), ("specificity", "Spec"), ("ppv", "PPV"),
                           ("npv", "NPV"), ("accuracy", "Acc")):
                M[f"loc{key}{lab}"] = fmt(m[k]["mean"])
        (GEN_DIR / "tab_local.tex").write_text("\n".join(rows) + "\n")
        M["locECEbefore"], M["locECEafter"] = fmt(loc["ece_before"]["mean"]), fmt(loc["ece_after"]["mean"])
        M["locTemp"], M["locReps"] = fmt(loc["temperature"]["mean"], 2), loc["reps"]

    # ---- prevalence ------------------------------------------------------------
    rows = []
    prev = s["prevalence"]
    for k, q in enumerate(prev["youden"]):
        cells = []
        for op in ("youden", "screening", "confirmatory"):
            e = prev[op][k]
            cells += [fmt(e["ppv"]), fmt(e["npv"])]
        lab = f"{100 * q['prevalence']:.1f}" + (" (test)" if abs(q["prevalence"] - t["prevalence"]) < 1e-9 else
                                                " (train)" if abs(q["prevalence"] - 0.742) < 1e-9 else "")
        rows.append(f"{lab} & " + " & ".join(cells) + " \\\\ \\hline")
    (GEN_DIR / "tab_prevalence.tex").write_text("\n".join(rows) + "\n")
    for op, key in OP_KEYS.items():
        if op in prev:
            for e in prev[op]:
                if abs(e["prevalence"] - 0.05) < 1e-9:
                    M[f"{key}PPVfive"], M[f"{key}NPVfive"] = fmt(e["ppv"]), fmt(e["npv"])
                if abs(e["prevalence"] - 0.20) < 1e-9:
                    M[f"{key}PPVtwenty"], M[f"{key}NPVtwenty"] = fmt(e["ppv"]), fmt(e["npv"])
    dc = s["decision_curve"]
    for target, key in ((0.1, "Ten"), (0.3, "Thirty"), (0.5, "Fifty")):
        i = int(np.argmin(np.abs(np.asarray(dc["pt"]) - target)))
        M[f"nb{key}"], M[f"nbAll{key}"] = fmt(dc["model"][i]), fmt(dc["treat_all"][i])

    # ---- master comparison (medical) ----------------------------------------
    rows = []
    for p in R["published"]:
        rows.append(f"{p['method']} & {p['source']} & {fmt(p['auc'])} & {fmt(p['acc'])} & -- & -- & -- & -- \\\\ \\hline")
    for prefix, src, label, strat, key in RUNS:
        names = run_names(prefix, R)
        if not names:
            continue
        g = lambda f: stat(R, names, f)[0]  # noqa: E731
        bold = prefix == s["design"]
        cell = lambda v: f"\\textbf{{{v:.3f}}}" if bold else f"{v:.3f}"  # noqa: E731
        rows.append(f"{label} (ours) & {src} transfer & {cell(g(lambda r: r['test_auc']))} & "
                    f"{cell(g(lambda r: r['default']['accuracy']))} & {fmt(g(lambda r: r['default']['sensitivity']))} & "
                    f"{fmt(g(lambda r: r['default']['specificity']))} & {fmt(g(lambda r: r['default']['ppv']))} & "
                    f"{fmt(g(lambda r: r['default']['npv']))} \\\\ \\hline")
    (GEN_DIR / "tab_master.tex").write_text("\n".join(rows) + "\n")

    # ---- original-domain results (W1-W5, CartPole) ----------------------------
    f = RUNS_DIR.parent / "workshop5" / "cumulative_results.csv"
    if f.exists():
        cum = pd.read_csv(f)
        lines = [f"{r.workshop} & {r.model} & {r.roc_auc:.3f} & {r.pr_auc:.3f} & {r.recall:.3f} & {r.f1:.3f} \\\\ \\hline"
                 for r in cum.itertuples()]
        (GEN_DIR / "tab_original.tex").write_text("\n".join(lines) + "\n")

    # ---- subgroups -------------------------------------------------------------
    sg = R["subgroups"]
    rows = []
    for fam in ("exposure", "contrast", "latent"):
        for r in sg[fam]:
            rows.append(f"{r['stratum']} & {r['n']} & {pct(r['prevalence'])} & {fmt(r['auc'])} & "
                        f"{fmt(r['sensitivity'])} & {fmt(r['specificity'])} & {fmt(r['ppv'])} & {fmt(r['npv'])} \\\\ \\hline")
    (GEN_DIR / "tab_subgroups.tex").write_text("\n".join(rows) + "\n")
    allr = sg["exposure"] + sg["contrast"] + sg["latent"]
    for m, key in (("auc", "AUC"), ("sensitivity", "Sens"), ("specificity", "Spec")):
        v = [r[m] for r in allr if np.isfinite(r[m])]
        M[f"sub{key}Min"], M[f"sub{key}Max"] = fmt(min(v)), fmt(max(v))
        lo = min((r for r in allr if np.isfinite(r[m])), key=lambda r: r[m])
        M[f"sub{key}MinName"] = lo["stratum"]
    for fam in ("exposure", "contrast"):
        for r in sg[fam]:
            lvl = r["stratum"].split()[1]
            M[f"{fam}{lvl.capitalize()}Spec"] = fmt(r["specificity"])
            M[f"{fam}{lvl.capitalize()}Sens"] = fmt(r["sensitivity"])
            M[f"{fam}{lvl.capitalize()}AUC"] = fmt(r["auc"])
            M[f"{fam}{lvl.capitalize()}Prev"] = pct(r["prevalence"])
    tp = sg.get("train_cluster_prevalence", [])
    for k, r in enumerate(sg["latent"]):
        c = "ABCD"[k]
        if k < len(tp):
            M[f"cluster{c}TrainPrev"] = pct(tp[k])
        M[f"cluster{c}Normals"] = int(round(r["n"] * (1 - r["prevalence"])))
        M[f"cluster{c}Pneu"] = int(round(r["n"] * r["prevalence"]))
        M[f"cluster{c}N"], M[f"cluster{c}Prev"] = r["n"], pct(r["prevalence"])
        M[f"cluster{c}AUC"], M[f"cluster{c}Sens"], M[f"cluster{c}Spec"] = fmt(r["auc"]), fmt(r["sensitivity"]), \
            fmt(r["specificity"])

    # ---- explanations ----------------------------------------------------------
    e = R["explanations"]
    M["delGradcam"], M["delRandom"] = fmt(e["deletion_auc_gradcam"]), fmt(e["deletion_auc_random"])
    M["delBetter"] = pct(e["deletion_gradcam_better_share"], 0)
    M["delOcc"], M["delOccRandom"] = fmt(e["deletion_auc_occlusion_cases"]), fmt(e["deletion_auc_random_cases"])
    M["randRho"] = fmt(e["randomisation_spearman_mean"], 2)
    M["borderAll"], M["borderArea"] = fmt(e["border_fraction_all"], 2), fmt(e["border_area_share"], 2)
    for k, v in e["border_fraction_mean"].items():
        M[f"border{k}"] = fmt(v, 2)
    M["camOcc"] = fmt(e["gradcam_occlusion_corr_mean"], 2)
    rows = []
    for k, c in enumerate(e["cases"]):
        note = CASE_NOTES.get(k + 1, "")
        rows.append(f"{k + 1} & {c['outcome']} & {'pneumonia' if c['label'] else 'normal'} & {c['prob']:.3f} & "
                    f"{c['border_fraction']:.2f} & {c['gradcam_occlusion_corr']:.2f} & {note} \\\\ \\hline")
    (GEN_DIR / "tab_cases.tex").write_text("\n".join(rows) + "\n")

    # ---- failure modes ---------------------------------------------------------
    rows = []
    for k, f in enumerate(R["failures"]):
        harm, catch = FAILURE_TEXT.get(f["mode"], ("", ""))
        rows.append(f"{chr(65 + k)} & {f['mode']} & {'pneumonia' if f['label'] else 'normal'} & {f['prob']:.3f} & "
                    f"{f['border_fraction']:.2f} & {harm} & {catch} \\\\ \\hline")
        M[f"fail{chr(65 + k)}Prob"] = fmt(f["prob"])
        M[f"fail{chr(65 + k)}Border"] = fmt(f["border_fraction"], 2)
    (GEN_DIR / "tab_failures.tex").write_text("\n".join(rows) + "\n")

    # ---- GAN --------------------------------------------------------------------
    gq = R.get("gan")
    if gq:
        M["ganFD"], M["ganFDfloor"] = fmt(gq["fd_synthetic_vs_test_normal"], 2), fmt(gq["fd_train_vs_test_normal"], 2)
        M["ganNormal"], M["ganMeanP"] = pct(gq["share_called_normal"]), fmt(gq["mean_p_pneumonia"])
        if "share_below_half" in gq:
            M["ganBelowHalf"], M["ganMedianP"] = pct(gq["share_below_half"]), fmt(gq["median_p_pneumonia"])
        M["ganContrast"], M["ganContrastReal"] = fmt(gq["contrast_syn"]), fmt(gq["contrast_real"])
    ck = Path(RUNS_DIR.parents[1] / "checkpoints" / "workshop6" / "xray_wgan_normal.pt")
    if ck.exists():
        c = torch.load(ck, map_location="cpu", weights_only=False)
        M["ganEpochs"], M["ganUpdates"] = c["epochs"], f"{c['g_updates']:,}".replace(",", "{,}")
    for name, key in (("cnn_ae_r64_s42", "Main"), ("cnn_ae_r64_balgan_s42", "Balgan")):
        f = PRED_DIR / f"{name}.json"
        if f.exists():
            meta = json.loads(f.read_text())
            M[f"nTrain{key}"] = f"{meta['n_train']:,}".replace(",", "{,}")
            M[f"params{key}"] = f"{meta['params']:,}".replace(",", "{,}")
            M[f"time{key}"] = f"{meta['train_time_s'] / 60:.0f}"
    return M


def main() -> None:
    """Build every figure, table and macro of the Workshop 6 report."""
    R = json.loads((RUNS_DIR / "medical_results.json").read_text())
    P = load_preds()
    data = load_medical(64)
    E = np.load(EXPL_DIR / "selected_model.npz")
    print("=" * 60)
    print("WORKSHOP 6 REPORT ASSETS")
    print("=" * 60)
    fig_data(data)
    fig_training(R)
    fig_transfer(R)
    fig_roc(R, P)
    fig_threshold(R)
    fig_calibration(R)
    fig_gradcam(R, data, E)
    fig_xai_checks(R)
    fig_failures(R, data, E)
    fig_subgroups(R)
    fig_gan(data)
    M = tables(R, data)
    lines = ["% Auto-generated by src/w6/make_report_w6.py - do not edit by hand"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()]
    (GEN_DIR / "macros.tex").write_text("\n".join(lines) + "\n")
    print(f"  wrote generated/macros.tex ({len(M)} values) and the table rows")


if __name__ == "__main__":
    main()
