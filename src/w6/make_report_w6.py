"""
make_report_w6.py - Figures, LaTeX tables and number macros for the W6 final report.

Machine Learning - Workshop 6 (Medical Robotics Control Adaptation, Team 5)

Reads the result files written by the other W6 scripts:
    runs/workshop6/medical_results.json   (evaluate_medical.py)
    runs/workshop6/explanations.json      (interpretability.py)
    runs/workshop6/stress_results.json    (adversarial.py --stress)
    runs/workshop6/logs/*.csv, preds/*.json, checkpoints/workshop6/*.pt
and writes
    runs/workshop6/figures/*.png          (report figures)
    runs/workshop6/generated/*.tex        (table rows + macros.tex)

Every number quoted in ``reports/workshop6/group5_medical_final_report.tex`` comes from
``generated/macros.tex``, so the report can always be regenerated from the
checkpoints and code.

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
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from w1.dataset import ROOT_DIR  # noqa: E402
from w6.balance_env import DIFFICULTY, VecBalanceSim, sample_cohort  # noqa: E402
from w6.medical_preprocessing import (CALIB_STEPS, CP_COLS, OnlinePreprocessor, load_cohort,  # noqa: E402
                                      load_split, load_trials, usable_rows)

RUNS_DIR = ROOT_DIR / "runs" / "workshop6"
FIG_DIR, GEN_DIR = RUNS_DIR / "figures", RUNS_DIR / "generated"
PRED_DIR, LOG_DIR = RUNS_DIR / "preds", RUNS_DIR / "logs"
CKPT_DIR = ROOT_DIR / "checkpoints" / "workshop6"
SEEDS = (42, 7, 99)

# Palette shared with the earlier workshops
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID, GRAY, RED, PURPLE = "#0b0b0b", "#52514e", "#e4e3df", "#9a9993", "#c0392b", "#7b5ea7"
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": GRAY,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 220,
})
CH_LABEL = {"x": "COP", "x_dot": "COP vel.", "theta": "sway", "theta_dot": "sway vel.", "action": "assist"}

# Fall-warning methods of the master table: name -> (source, label, strategy)
PRED_ROWS = [
    ("heur_tilt", "Clinical", "Sway-angle threshold", "no learning"),
    ("heur_velocity", "Clinical", "Sway-velocity threshold (Wu)", "no learning"),
    ("heur_xcom", "Clinical", "XcoM / margin of stability (Hof)", "no learning"),
    ("w1_lr_zeroshot", "W1", "Logistic regression", "zero-shot"),
    ("w1_rf_zeroshot", "W1", "Random forest", "zero-shot"),
    ("w1_gb_zeroshot", "W1", "Gradient boosting", "zero-shot"),
    ("w1_lr_retrained", "W1", "Logistic regression", "method reuse"),
    ("w1_rf_retrained", "W1", "Random forest", "method reuse"),
    ("w1_gb_retrained", "W1", "Gradient boosting", "method reuse"),
    ("w4_vae_zeroshot", "W4", "$\\beta$-VAE monitor", "zero-shot"),
    ("w4_vae_finetune", "W4", "$\\beta$-VAE monitor", "fine-tuned"),
    ("w4_vae_scratch", "W4", "$\\beta$-VAE monitor", "scratch"),
    ("lstm_zeroshot", "W2", "LSTM", "zero-shot"),
    ("lstm_frozen_s42", "W2", "LSTM", "frozen encoder"),
    ("lstm_scratch", "W2", "LSTM", "scratch"),
    ("lstm_finetune", "W2", "LSTM (main design)", "fine-tuned"),
    ("lstm_finetune_balgan_s42", "W2+W5", "LSTM + cWGAN-GP pre-falls", "fine-tuned"),
]
CTRL_ROWS = [
    ("none", "--", "No assistance", "--"),
    ("gravity", "Published", "Gravity compensation", "no learning"),
    ("pd", "Published", "PD assist, tuned (pure damping)", "no learning"),
    ("dqn2_zeroshot", "W3", "DQN, 2 actions", "zero-shot"),
    ("dqn2_scratch_s42", "W3", "DQN, 2 actions", "scratch"),
    ("dqn2_finetune_s42", "W3", "DQN, 2 actions", "fine-tuned"),
    ("dqn5_frozen1_s42", "W3", "DQN, 5 actions", "first layer frozen"),
    ("dqn5_scratch", "W3", "DQN, 5 actions", "scratch"),
    ("dqn5_finetune", "W3", "DQN, 5 actions", "fine-tuned (new head)"),
    ("ppo_scratch", "Team 5", "PPO actor-critic", "scratch"),
    ("risk_gated_pd", "W2+PD", "Risk-gated PD (assist-as-needed)", "hybrid"),
]


# Qualitative reading of the 12 explained test windows (written after inspecting
# fig_ig_cases.png; the numbers in the table itself are generated).
CASE_NOTES = {
    1: "Backward fall 0.5 s ahead; XcoM already past the heel limit; attribution on sway velocity in the last steps: Hof's condition, learned.",
    2: "Late phase of a backward fall; risk saturated; sway velocity dominates.",
    3: "Insole dropout (80 \\% of the window): attribution moves to the sway channels and the frozen COP is ignored, so the model is robust to the dropout.",
    4: "Forward fall of a weak patient: attribution on sway \\emph{position} (a slow drift towards the toes) more than on velocity.",
    5: "Missed only by the threshold: risk 0.94 at the first labelled step; the alarm comes a step later.",
    6: "Strong platform push (2.8 m/s$^2$): the velocity signal is ambiguous while the platform moves; the risk rises late (short lead).",
    7: "Start of a slow backward fall: XcoM still inside the limit; neither the model nor the XcoM rule flags it yet.",
    8: "Strongest perturbation plus a 45 \\% insole dropout; XcoM reaches the toe limit but the patient recovers: a genuine near-fall.",
    9: "Labelled negative, but the fall comes 0.56 s later: an early warning, not an error.",
    10: "Same as 9: fall 0.62 s later, just outside the 0.5 s label.",
    11: "Moderate push recovered; negative attribution on COP: the ankle is already correcting.",
    12: "Large push recovered; strong negative attribution on COP velocity (fast corrective response).",
}
CASE_NOTES_ES = {
    1: "Ca\\'ida hacia atr\\'as 0.5 s antes; el XcoM ya pas\\'o el l\\'imite del tal\\'on; atribuci\\'on en la velocidad de balanceo en los \\'ultimos pasos: la condici\\'on de Hof, aprendida.",
    2: "Fase final de una ca\\'ida hacia atr\\'as; riesgo saturado; domina la velocidad de balanceo.",
    3: "P\\'erdida de la plantilla (80 \\% de la ventana): la atribuci\\'on pasa a los canales de balanceo y se ignora el COP congelado; el modelo es robusto a la p\\'erdida.",
    4: "Ca\\'ida hacia adelante de un paciente d\\'ebil: atribuci\\'on en la \\emph{posici\\'on} del balanceo (deriva lenta hacia la punta) m\\'as que en la velocidad.",
    5: "Fallado solo por el umbral: riesgo 0.94 en el primer paso etiquetado; la alarma llega un paso despu\\'es.",
    6: "Empuje fuerte de la plataforma (2.8 m/s$^2$): la se\\~nal de velocidad es ambigua mientras la plataforma se mueve; el riesgo sube tarde (poca anticipaci\\'on).",
    7: "Inicio de una ca\\'ida lenta hacia atr\\'as: el XcoM sigue dentro del l\\'imite; ni el modelo ni la regla del XcoM la marcan todav\\'ia.",
    8: "La perturbaci\\'on m\\'as fuerte m\\'as un 45 \\% de p\\'erdida de la plantilla; el XcoM llega al l\\'imite de la punta pero el paciente se recupera: una casi-ca\\'ida real.",
    9: "Etiquetada como negativa, pero la ca\\'ida llega 0.56 s despu\\'es: un aviso temprano, no un error.",
    10: "Igual que la 9: ca\\'ida 0.62 s despu\\'es, justo fuera de la etiqueta de 0.5 s.",
    11: "Empuje moderado recuperado; atribuci\\'on negativa en el COP: el tobillo ya est\\'a corrigiendo.",
    12: "Empuje grande recuperado; fuerte atribuci\\'on negativa en la velocidad del COP (respuesta correctiva r\\'apida).",
}
ES_SIDES = {"bwd": "atr\\'as", "fwd": "adel."}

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


def big(n) -> str:
    """Integer with a LaTeX thousands separator."""
    return f"{int(n):,}".replace(",", "{,}")


class Macros(dict):
    """LaTeX macros: names may only contain letters."""

    def __setitem__(self, key: str, value) -> None:
        assert key.isalpha(), f"invalid macro name {key}"
        super().__setitem__(key, str(value))


DIGIT_WORDS = dict(zip("0123456789", ("Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven",
                                         "Eight", "Nine")))


def mkey(name: str) -> str:
    """Run name -> letters-only macro stem (digits spelled out, unique per run).

    Example: ``dqn5_finetune_s42`` -> ``DqnFiveFinetuneSFourTwo``.
    """
    return "".join(DIGIT_WORDS.get(ch, ch) for ch in name.title() if ch.isalnum())


def seed_names(prefix: str, pool) -> list:
    """Names of the 3 seeds of a design that exist in ``pool``."""
    return [f"{prefix}_s{s}" for s in SEEDS if f"{prefix}_s{s}" in pool]


def agg(pool: dict, prefix: str, getter):
    """Mean and std of a metric over the seeds of a design (or the run itself)."""
    names = seed_names(prefix, pool) or ([prefix] if prefix in pool else [])
    v = [getter(pool[n]) for n in names]
    v = [x for x in v if x is not None and np.isfinite(x)]
    if not v:
        return None, None, 0
    return float(np.mean(v)), float(np.std(v)), len(v)


def ms(m, s, n, d=3) -> str:
    """'mean $\\pm$ std' when there are seeds, plain value otherwise."""
    if m is None:
        return "--"
    return f"{m:.{d}f}$\\pm${s:.{d}f}" if n > 1 else f"{m:.{d}f}"


# --------------------------------------------------------------------------- #
# Data figures
# --------------------------------------------------------------------------- #
def fig_mapping() -> None:
    """Schematic: CartPole vs. standing patient with an ankle exoskeleton."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    ax = axes[0]
    ax.add_patch(Rectangle((-0.5, 0), 1.0, 0.25, fc="#e8eef7", ec=BLUE))
    ax.plot([0, 0.35], [0.25, 1.6], color=ORANGE, lw=4)
    ax.plot([-1.6, 1.6], [0, 0], color=GRAY, lw=1)
    ax.add_patch(FancyArrowPatch((-1.2, 0.12), (-0.55, 0.12), arrowstyle="-|>", mutation_scale=10, color=INK2))
    ax.text(-1.25, 0.25, "push $\\pm$10 N", fontsize=7, color=INK2)
    ax.text(0.40, 1.35, "$\\theta$  (fail if $|\\theta|>12^\\circ$)", fontsize=7, color=ORANGE)
    ax.text(-0.45, -0.25, "cart $x$  (fail if $|x|>2.4$ m)", fontsize=7, color=BLUE)
    ax.set_title("CartPole (W1-W5)")
    ax.set_xlim(-1.7, 1.7), ax.set_ylim(-0.4, 1.8), ax.axis("off")
    ax = axes[1]
    ax.add_patch(Rectangle((-0.25, 0), 1.0, 0.08, fc="#d9d9d4", ec=GRAY))      # foot
    ax.plot([0, 0.2], [0.08, 1.65], color=ORANGE, lw=5)                       # body
    ax.plot(0.2, 1.72, "o", ms=12, color=ORANGE)
    ax.plot(0.13, 1.05, "o", ms=6, color=INK)
    ax.text(0.20, 1.02, "COM", fontsize=7)
    ax.add_patch(Rectangle((-0.06, 0.08), 0.12, 0.45, fc="none", ec=PURPLE, lw=1.5))
    ax.text(-0.95, 0.42, "ankle exoskeleton\n$|\\tau_{exo}|\\leq$50 N m", fontsize=7, color=PURPLE)
    ax.plot([-1.6, 1.6], [0, 0], color=GRAY, lw=1)
    ax.annotate("", xy=(0.36, -0.05), xytext=(0.05, -0.05), arrowprops=dict(arrowstyle="->", color=BLUE))
    ax.text(-0.05, -0.27, "COP $x_{cop}$  (heel $\\to$ toes)", fontsize=7, color=BLUE)
    ax.text(0.32, 1.38, "sway $\\theta$  (fall if COM\nleaves the foot)", fontsize=7, color=ORANGE)
    ax.add_patch(FancyArrowPatch((-1.4, -0.12), (-0.5, -0.12), arrowstyle="<|-|>", mutation_scale=10, color=INK2))
    ax.text(-1.55, -0.33, "platform perturbation", fontsize=7, color=INK2)
    ax.set_title("Standing patient (W6)")
    ax.set_xlim(-1.7, 1.7), ax.set_ylim(-0.4, 1.9), ax.axis("off")
    fig.tight_layout()
    save(fig, "fig_mapping.png")


def fig_data() -> None:
    """Example fall trial, fall rate by impairment x difficulty, fall direction."""
    d, tri, coh = load_split("test"), load_trials(), load_cohort()
    t_all = tri[tri.split == "test"]
    ep = int(t_all[(t_all.fell) & (t_all.difficulty == "medium")].episode.iloc[3])
    m = d["episode"] == ep
    t = d["t_idx"][m] * 0.02
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3), gridspec_kw=dict(width_ratios=[1.6, 1, 1]))
    ax = axes[0]
    ax.plot(t, d["cp"][m, 2] / 0.2095, color=ORANGE, lw=1.1, label="sway (fraction of limit)")
    ax.plot(t, d["cp"][m, 0] / 2.4, color=BLUE, lw=0.8, alpha=0.8, label="COP (fraction of limit)")
    ax.plot(t, d["accel"][m] / 3, color=GRAY, lw=0.8, label="platform accel. / 3 m s$^{-2}$")
    lab = d["label"][m] == 1
    ax.axvspan(t[lab][0], t[-1] + 0.02, color=RED, alpha=0.15, label="label 1 (fall in 0.5 s)")
    ax.axvspan(0, CALIB_STEPS * 0.02, color=GRID, alpha=0.6, label="calibration")
    ax.axhline(-1, color=RED, lw=0.6, ls=":")
    ax.axhline(1, color=RED, lw=0.6, ls=":")
    ax.set_xlabel("time (s)"), ax.set_ylim(-1.3, 1.3)
    side = "forward" if int(t_all.set_index("episode").loc[ep, "fall_side"]) == 1 else "backward"
    ax.set_title(f"(a) Test trial ending in a {side} fall")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), fontsize=5.8, ncol=3, frameon=False)
    t_none = tri[tri.policy == "none"].merge(coh[["pid", "impairment"]], on="pid")
    tab = t_none.groupby(["impairment", "difficulty"]).fell.mean().unstack()[list(DIFFICULTY)]
    ax = axes[1]
    x = np.arange(len(tab))
    for k, (dl, c) in enumerate(zip(DIFFICULTY, (AQUA, YELLOW, RED))):
        ax.bar(x + (k - 1) * 0.26, tab[dl], 0.26, color=c, label=dl)
    ax.set_xticks(x, tab.index, rotation=20), ax.set_ylabel("fall rate (no assistance)")
    ax.set_ylim(0, 1.25)
    ax.set_title("(b) Falls by impairment")
    ax.legend(frameon=False, title="difficulty", title_fontsize=6, ncol=3, loc="upper left", fontsize=6)
    ax = axes[2]
    f = tri[tri.fell].merge(coh[["pid", "impairment"]], on="pid")
    share = f.groupby("impairment").fall_side.apply(lambda s: np.mean(s == -1))
    ax.bar(share.index, share, color=PURPLE)
    ax.set_ylim(0, 1), ax.set_ylabel("share of falls that are backward")
    ax.tick_params(axis="x", rotation=20), ax.set_title("(c) Fall direction")
    fig.tight_layout()
    save(fig, "fig_data.png")


def fig_preprocessing() -> dict:
    """Raw vs. processed signals of one consumer-grade trial; estimation error.

    Returns:
        dict: RMS errors of the sway estimate with and without preprocessing.
    """
    coh = sample_cohort(24, seed=31)
    coh = coh[coh.device == "consumer"].reset_index(drop=True).iloc[:8]
    sim = VecBalanceSim(coh, seed=5, difficulty=np.array(["medium"] * len(coh)))
    prep = OnlinePreprocessor(coh)
    T = 400
    rec = {k: [] for k in ("enc", "cop", "theta_true", "cop_true", "th_est", "cop_est", "xref")}
    while sim.k < T * 4 and not sim.done:
        o = sim.step(np.zeros(len(coh)))
        ob = prep.update(o)
        rec["enc"].append(o["enc"][:, -1]), rec["cop"].append(o["cop"][:, -1])
        rec["theta_true"].append(o["theta"]), rec["cop_true"].append(o["x_cop"])
        rec["th_est"].append(np.arcsin(np.clip(ob["x_com"] / coh.h.to_numpy(), -1, 1)))
        rec["cop_est"].append(ob["cop"])
    R = {k: np.array(v) for k, v in rec.items() if v}
    i = 0
    t = np.arange(len(R["enc"])) * 0.02
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2))
    ax = axes[0]
    ax.plot(t, np.degrees(R["enc"][:, i]), color=GRAY, lw=0.8, label="raw encoder")
    ax.plot(t, np.degrees(R["th_est"][:, i]), color=ORANGE, lw=1.0, label="processed")
    ax.plot(t, np.degrees(R["theta_true"][:, i]), color=INK, lw=0.6, ls="--", label="true sway")
    ax.axvspan(0, CALIB_STEPS * 0.02, color=GRID, alpha=0.6)
    ax.set_xlabel("time (s)"), ax.set_ylabel("sway angle (deg)"), ax.set_title("(a) Encoder offset")
    ax.legend(frameon=False, fontsize=6)
    ax = axes[1]
    ax.plot(t, R["cop"][:, i] * 100, color=GRAY, lw=0.8, label="raw insole COP")
    ax.plot(t, R["cop_est"][:, i] * 100, color=BLUE, lw=1.0, label="processed")
    ax.plot(t, R["cop_true"][:, i] * 100, color=INK, lw=0.6, ls="--", label="true COP")
    ax.set_xlabel("time (s)"), ax.set_ylabel("COP (cm)"), ax.set_title("(b) Insole dropouts")
    ax.legend(frameon=False, fontsize=6)
    ax = axes[2]
    after = slice(CALIB_STEPS, None)
    e_raw = np.degrees(np.sqrt(np.mean((R["enc"][after] - R["theta_true"][after]) ** 2)))
    e_pro = np.degrees(np.sqrt(np.mean((R["th_est"][after] - R["theta_true"][after]) ** 2)))
    c_raw = 100 * np.sqrt(np.mean((R["cop"][after] - R["cop_true"][after]) ** 2))
    c_pro = 100 * np.sqrt(np.mean((R["cop_est"][after] - R["cop_true"][after]) ** 2))
    ax.bar([0, 1], [e_raw, e_pro], color=[GRAY, ORANGE], width=0.6)
    ax2 = ax.twinx()
    ax2.bar([2.5, 3.5], [c_raw, c_pro], color=[GRAY, BLUE], width=0.6)
    ax.set_xticks([0, 1, 2.5, 3.5], ["sway\nraw", "sway\nproc.", "COP\nraw", "COP\nproc."])
    ax.set_ylabel("RMS error (deg)"), ax2.set_ylabel("RMS error (cm)")
    ax2.spines["right"].set_visible(True)
    ax.set_title("(c) Error, 8 consumer-grade trials")
    fig.tight_layout()
    save(fig, "fig_preprocessing.png")
    return dict(sway_raw=e_raw, sway_proc=e_pro, cop_raw=c_raw, cop_proc=c_pro)


# --------------------------------------------------------------------------- #
# Fall-warning figures
# --------------------------------------------------------------------------- #
def fig_transfer(P: dict) -> None:
    """Test AUPRC and warned-fall share of every fall-warning method."""
    rows = [(n, s, lab, st) for n, s, lab, st in PRED_ROWS]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    color = {"Clinical": GRAY, "W1": YELLOW, "W4": BLUE, "W2": ORANGE, "W2+W5": AQUA}
    labels = [f"{s}: {lab} ({st})" for n, s, lab, st in rows]
    y = np.arange(len(rows))
    for ax, (key, title) in zip(axes, ((lambda r: r["auprc"], "test AUPRC"),
                                       (lambda r: r["thr_f1"]["useful_sensitivity"],
                                        "falls warned $\\geq$200 ms ahead"))):
        for k, (n, s, lab, st) in enumerate(rows):
            m, sd, cnt = agg(P, n, key)
            if m is None:
                continue
            ax.barh(k, m, xerr=sd if cnt > 1 else None, color=color[s], height=0.7,
                    error_kw=dict(lw=0.8, capsize=2))
            ax.text(m + 0.01, k, f"{m:.3f}", va="center", fontsize=6)
        ax.set_xlim(0, 1.12), ax.set_xlabel(title)
    axes[0].set_yticks(y, labels, fontsize=6.3)
    axes[0].invert_yaxis()
    fig.tight_layout()
    save(fig, "fig_transfer.png")


def fig_training() -> None:
    """Validation AUPRC per epoch: transfer vs. scratch (full and 10 % data)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
    for ax, suffix, title in ((axes[0], "", "(a) 160 training patients"),
                              (axes[1], "_p10", "(b) 16 training patients (10 %)")):
        fams = [("lstm_finetune", ORANGE, "W2 weights, fine-tuned"), ("lstm_scratch", GRAY, "random initialisation")]
        if suffix:
            fams.append(("lstm_finetune_p10_lr4", BLUE, "W2 weights, lr $10^{-4}$"))
        for fam, c, lab in fams:
            for k, s in enumerate(SEEDS):
                f = LOG_DIR / (f"{fam}{suffix}_s{s}.csv" if "p10" not in fam else f"{fam}_s{s}.csv")
                if f.exists():
                    h = pd.read_csv(f)
                    ax.plot(h.epoch, h.val_auprc, color=c, lw=1, marker="o", ms=2,
                            label=lab if k == 0 else None)
        if suffix == "":
            f = LOG_DIR / "lstm_frozen_s42.csv"
            if f.exists():
                h = pd.read_csv(f)
                ax.plot(h.epoch, h.val_auprc, color=BLUE, lw=1, marker="s", ms=2, label="W2 encoder frozen")
        ax.set_xlabel("epoch"), ax.set_title(title)
        ax.legend(frameon=False, loc="lower right")
    axes[0].set_ylabel("validation AUPRC")
    fig.tight_layout()
    save(fig, "fig_training.png")


def fig_roc_pr(P: dict, y: np.ndarray) -> None:
    """ROC and precision-recall curves of key methods (test)."""
    sel = [("lstm_finetune_s42", ORANGE, "LSTM fine-tuned (W2)"), ("lstm_scratch_s42", GRAY, "LSTM scratch"),
           ("lstm_zeroshot", YELLOW, "LSTM zero-shot"), ("w1_rf_retrained", PURPLE, "W1 random forest"),
           ("w4_vae_finetune", BLUE, "W4 VAE monitor"), ("heur_xcom", INK, "XcoM heuristic")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for n, c, lab in sel:
        if n not in P:
            continue
        p = P[n]["p_test"]
        fpr, tpr, _ = roc_curve(y, p)
        pr, rc, _ = precision_recall_curve(y, p)
        axes[0].plot(fpr, tpr, color=c, lw=1, label=lab)
        axes[1].plot(rc, pr, color=c, lw=1, label=lab)
    axes[0].set_xscale("log"), axes[0].set_xlim(1e-4, 1)
    axes[0].set_xlabel("1 - specificity (log)"), axes[0].set_ylabel("sensitivity"), axes[0].set_title("(a) ROC")
    axes[1].set_xlabel("sensitivity (recall)"), axes[1].set_ylabel("PPV (precision)"), axes[1].set_title("(b) PR")
    axes[1].axhline(y.mean(), color=GRAY, lw=0.6, ls=":")
    axes[0].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    save(fig, "fig_roc_pr.png")


def fig_threshold(main: dict, ops: dict) -> None:
    """Window- and event-level metrics across thresholds (main model)."""
    sw = pd.DataFrame(main["sweep"])
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
    ax = axes[0]
    for k, c in (("sensitivity", ORANGE), ("specificity", BLUE), ("ppv", PURPLE), ("npv", AQUA)):
        ax.plot(sw.threshold, sw[k], color=c, marker="o", ms=2.5, lw=1, label=k.upper() if len(k) == 3 else k)
    ax.set_xlabel("decision threshold"), ax.set_title("(a) Window level"), ax.legend(frameon=False)
    ax = axes[1]
    ax.plot(sw.threshold, sw.fall_sensitivity, color=ORANGE, marker="o", ms=2.5, lw=1, label="falls warned")
    ax.plot(sw.threshold, sw.useful_sensitivity, color=RED, marker="o", ms=2.5, lw=1, label="warned $\\geq$200 ms")
    ax.set_xlabel("decision threshold"), ax.set_ylabel("share of falls")
    ax2 = ax.twinx()
    ax2.plot(sw.threshold, sw.false_alarms_per_hour, color=GRAY, marker="s", ms=2.5, lw=1, label="false alarms / h")
    ax2.set_yscale("log"), ax2.set_ylabel("false alarms per hour (log)")
    ax2.spines["right"].set_visible(True)
    for name, thr in ops.items():
        ax.axvline(thr, color=INK2, lw=0.6, ls="--")
        ax.text(thr, 0.35, name, rotation=90, fontsize=6, color=INK2, ha="right",
                transform=ax.get_xaxis_transform())
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="lower left", fontsize=6)
    ax.set_title("(b) Event level")
    fig.tight_layout()
    save(fig, "fig_threshold.png")


def fig_calibration(main: dict) -> None:
    """Reliability diagram (raw and Platt-recalibrated) and decision curve."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
    ax = axes[0]
    for key, c, lab in (("calibration", ORANGE, "as trained (weighted loss)"),
                        ("calibration_platt", BLUE, "Platt-recalibrated on val")):
        cal = main[key]
        ax.plot(cal["mean_p"], cal["frac_pos"], color=c, marker="o", ms=2.5, lw=1,
                label=f"{lab}, ECE {cal['ece']:.3f}")
    ax.plot([0, 1], [0, 1], color=GRAY, ls=":", lw=0.8)
    ax.set_xlabel("predicted probability"), ax.set_ylabel("observed frequency")
    ax.set_title("(a) Calibration"), ax.legend(frameon=False, fontsize=6)
    ax = axes[1]
    for key, c, lab in (("decision_curve", ORANGE, "model (as trained)"), ("decision_curve_platt", BLUE, "model (Platt)")):
        dc = main[key]
        ax.plot(dc["threshold"], dc["model"], color=c, lw=1.2, label=lab)
    dc = main["decision_curve"]
    ax.plot(dc["threshold"], dc["treat_all"], color=GRAY, lw=0.8, ls="--", label="alarm always")
    ax.axhline(0, color=INK, lw=0.6, label="alarm never")
    ax.set_ylim(-0.005, max(dc["model"]) * 1.3)
    ax.set_xlabel("threshold probability $p_t$"), ax.set_ylabel("net benefit"), ax.set_title("(b) Decision curve")
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    save(fig, "fig_calibration.png")


def fig_ig_cases(E: dict) -> None:
    """Twelve test cases: inputs and integrated-gradient attributions."""
    cases = E["predictor"]["cases"]
    n = len(cases)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows * 2, cols, figsize=(7.2, 1.55 * rows * 2 / 1.25),
                             gridspec_kw=dict(height_ratios=[1, 0.8] * rows))
    vmax = np.percentile([np.abs(np.array(c["attribution"])).max() for c in cases], 80)
    for k, c in enumerate(cases):
        r, col = 2 * (k // cols), k % cols
        W = np.array(c["window"])
        A = np.array(c["attribution"])
        ax = axes[r, col]
        tt = np.arange(16) * 0.02 - 0.30
        ax.plot(tt, W[:, 2] / 0.2095, color=ORANGE, lw=1, label="sway")
        ax.plot(tt, W[:, 3] / 3.0, color=PURPLE, lw=0.8, label="sway vel./3")
        ax.plot(tt, W[:, 0] / 2.4, color=BLUE, lw=0.7, label="COP")
        ax.set_ylim(-1.3, 1.3), ax.set_xticks([])
        stf = "" if c["steps_to_fall"] is None else f", fall in {c['steps_to_fall'] * 0.02:.2f} s"
        ax.set_title(f"{k + 1}. {c['kind']}  p={c['prob']:.2f}{stf}", fontsize=6.3)
        if k == 0:
            ax.legend(fontsize=5, frameon=False, loc="lower left", ncol=3)
        ax = axes[r + 1, col]
        ax.imshow(A.T, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax, extent=[-0.31, 0.01, 4.5, -0.5])
        ax.set_yticks(range(5), [CH_LABEL[c_] for c_ in CP_COLS], fontsize=5.5)
        ax.set_xticks([-0.3, -0.15, 0], ["-0.30", "-0.15", "0 s"], fontsize=5.5)
    for k in range(n, rows * cols):
        axes[2 * (k // cols), k % cols].axis("off")
        axes[2 * (k // cols) + 1, k % cols].axis("off")
    fig.tight_layout(h_pad=0.3)
    save(fig, "fig_ig_cases.png")


def fig_xai_global(E: dict) -> None:
    """Channel shares, recency profile and faithfulness checks."""
    p = E["predictor"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2))
    ax = axes[0]
    x = np.arange(5)
    ax.bar(x - 0.2, p["channel_share_pos"], 0.4, color=ORANGE, label="pre-fall windows")
    ax.bar(x + 0.2, p["channel_share_neg"], 0.4, color=GRAY, label="safe windows")
    ax.set_xticks(x, [CH_LABEL[c] for c in CP_COLS], rotation=20), ax.set_ylabel("share of |attribution|")
    ax.set_title("(a) Which channels"), ax.legend(frameon=False, fontsize=6)
    ax = axes[1]
    tt = np.arange(16) * 0.02 - 0.30
    ax.plot(tt, p["time_profile_pos"], color=ORANGE, marker="o", ms=2.5, label="pre-fall")
    ax.plot(tt, p["time_profile_neg"], color=GRAY, marker="o", ms=2.5, label="safe")
    ax.set_xlabel("time in window (s)"), ax.set_ylabel("share of |attribution|"), ax.set_title("(b) When")
    ax.legend(frameon=False, fontsize=6)
    ax = axes[2]
    vals = [p["deletion_drop_top"], p["deletion_drop_random"]] + list(p["occlusion_drop_pos"])
    labs = [f"top-{p['deletion_k']}\ncells", f"random\n{p['deletion_k']} cells"] + \
           [f"occl.\n{CH_LABEL[c]}" for c in CP_COLS]
    ax.bar(range(len(vals)), vals, color=[RED, GRAY] + [BLUE] * 5)
    ax.set_xticks(range(len(vals)), labs, fontsize=5.5), ax.set_ylabel("mean drop of fall risk")
    ax.set_title("(c) Faithfulness")
    fig.tight_layout()
    save(fig, "fig_xai_global.png")


# --------------------------------------------------------------------------- #
# Controller figures
# --------------------------------------------------------------------------- #
def ctrl_metric(C: dict, prefix: str, key: str):
    """Mean / std of a controller summary metric over seeds."""
    return agg(C, prefix, lambda r: r["summary"][key])


def fig_controllers(C: dict) -> None:
    """Fall rate, assistance and torque rate of every controller."""
    rows = [r for r in CTRL_ROWS if agg(C, r[0], lambda q: q["summary"]["fall_rate"])[0] is not None]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
    col = {"--": GRAY, "Published": INK2, "W3": ORANGE, "Team 5": PURPLE, "W2+PD": AQUA}
    y = np.arange(len(rows))
    for ax, (key, title, d) in zip(axes, (("fall_rate", "fall rate per trial", 3),
                                          ("mean_abs_torque", "mean |assist torque| (N m)", 1),
                                          ("rms_torque_rate", "RMS torque rate (N m/s)", 0))):
        for k, (n, s, lab, st) in enumerate(rows):
            m, sd, cnt = ctrl_metric(C, n, key)
            ax.barh(k, m, xerr=sd if cnt > 1 else None, color=col[s], height=0.7,
                    error_kw=dict(lw=0.8, capsize=2))
            xt = (m + sd) if cnt > 1 else m          # label to the right of the error bar
            if key == "rms_torque_rate":
                xt *= 1.05
            ax.text(xt, k, f" {m:.{d}f}", va="center", fontsize=6)
        ax.set_xlabel(title)
        if key == "rms_torque_rate":
            ax.set_xscale("log")
    axes[0].set_yticks(y, [f"{lab} ({st})" if st != "--" else lab for n, s, lab, st in rows], fontsize=6.3)
    axes[0].invert_yaxis()
    fig.tight_layout()
    save(fig, "fig_controllers.png")


def fig_trajectories(T: dict) -> None:
    """Sway and assist torque of two test patients under several controllers."""
    names = [n for n in ("none", "pd", "dqn2_zeroshot", "dqn5_finetune_s42", "ppo_scratch_s42") if n in T]
    lab = {"none": "no assist", "pd": "PD", "dqn2_zeroshot": "DQN zero-shot", "dqn5_finetune_s42": "DQN-5 fine-tuned",
           "ppo_scratch_s42": "PPO"}
    col = {"none": GRAY, "pd": INK, "dqn2_zeroshot": YELLOW, "dqn5_finetune_s42": ORANGE, "ppo_scratch_s42": PURPLE}
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 3.6), sharex=True)
    for i in range(2):
        for n in names:
            th = np.array(T[n]["theta"][i])
            cmd = np.array(T[n]["cmd"][i])
            L = int(T[n]["n_steps"][i])
            t = np.arange(L) * 0.02
            axes[0, i].plot(t, np.degrees(th[:L]), color=col[n], lw=0.9,
                            label=lab[n] + (" (fell)" if T[n]["fell"][i] else ""))
            axes[1, i].plot(t, cmd[:L], color=col[n], lw=0.7)
        axes[0, i].set_ylim(-5, 16)
        acc = np.array(T[names[0]]["accel"][i])
        ax3 = axes[0, i].twinx()
        ax3.fill_between(np.arange(len(acc)) * 0.02, acc, color=GRID, alpha=0.8, step="mid")
        ax3.set_yticks([])
        ax3.set_zorder(-1)
        axes[0, i].patch.set_visible(False)
        p = T["patients"][i]
        axes[0, i].set_title(f"Patient {p['pid']}: {p['sex']}, {p['age']:.0f} y, {p['impairment']} "
                             f"(severity {p['severity']:.2f}), {p['mass']:.0f} kg", fontsize=7)
        axes[0, i].legend(frameon=False, fontsize=5.5, loc="upper right", ncol=2)
        axes[1, i].set_xlabel("time (s)")
    axes[0, 0].set_ylabel("sway angle (deg)"), axes[1, 0].set_ylabel("assist torque (N m)")
    fig.tight_layout()
    save(fig, "fig_trajectories.png")


def fig_policy_maps(E: dict) -> None:
    """Assist torque over the (sway, sway velocity) plane."""
    c = E["controllers"]
    names = [n for n in ("pd", "dqn2_zeroshot", "dqn5_finetune_s42", "ppo_scratch_s42") if n in c]
    title = {"pd": "PD (tuned)", "dqn2_zeroshot": "DQN zero-shot (W3)", "dqn5_finetune_s42": "DQN-5 fine-tuned",
             "ppo_scratch_s42": "PPO actor-critic"}
    fig, axes = plt.subplots(1, len(names), figsize=(7.2, 2.0), sharey=True)
    th, om = np.array(c["theta"]), np.array(c["theta_dot"])
    for ax, n in zip(np.atleast_1d(axes), names):
        im = ax.imshow(np.array(c[n]), origin="lower", aspect="auto", cmap="RdBu_r", vmin=-50, vmax=50,
                       extent=[th[0] / 0.2095, th[-1] / 0.2095, om[0], om[-1]])
        ax.set_title(title[n], fontsize=7)
        ax.set_xlabel("sway / limit")
    np.atleast_1d(axes)[0].set_ylabel("sway velocity (CartPole units)")
    fig.colorbar(im, ax=axes, shrink=0.8, label="torque (N m)")
    save(fig, "fig_policy_maps.png")


def fig_rl_training() -> None:
    """Validation fall rate during RL training (transfer vs. scratch, PPO)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
    for fam, c, lab in (("dqn5_finetune", ORANGE, "DQN-5, W3 weights"), ("dqn5_scratch", GRAY, "DQN-5, scratch"),
                        ("ppo_scratch", PURPLE, "PPO, scratch")):
        for k, s in enumerate(SEEDS):
            f = LOG_DIR / f"{fam}_s{s}.csv"
            if not f.exists():
                continue
            h = pd.read_csv(f).dropna(subset=["val_fall_rate"])
            x = h["episode"] if "episode" in h else h["update"]
            axes[0].plot(x, h.val_fall_rate, color=c, lw=1, marker="o", ms=2, label=lab if k == 0 else None)
            axes[1].plot(x, h.val_abs_tau, color=c, lw=1, marker="o", ms=2, label=lab if k == 0 else None)
    for n, c, lab in (("dqn2_finetune_s42", YELLOW, "DQN-2, W3 weights"), ("dqn2_scratch_s42", INK2, "DQN-2, scratch")):
        f = LOG_DIR / f"{n}.csv"
        if f.exists():
            h = pd.read_csv(f).dropna(subset=["val_fall_rate"])
            axes[0].plot(h.episode, h.val_fall_rate, color=c, lw=0.8, ls="--", label=lab)
            axes[1].plot(h.episode, h.val_abs_tau, color=c, lw=0.8, ls="--", label=lab)
    axes[0].set_xlabel("training episode (16 patients each)"), axes[0].set_ylabel("validation fall rate")
    axes[1].set_xlabel("training episode (16 patients each)"), axes[1].set_ylabel("validation mean |torque| (N m)")
    axes[0].legend(frameon=False, fontsize=6)
    axes[0].set_title("(a) Safety"), axes[1].set_title("(b) Assistance used")
    fig.tight_layout()
    save(fig, "fig_rl_training.png")


def fig_subgroups(sub: list, C: dict) -> None:
    """Fairness: predictor and controller performance per subgroup."""
    S = pd.DataFrame(sub)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw=dict(width_ratios=[1.5, 1.5, 1.2]))
    S["lab"] = S.group.str.replace("_group", "").str.replace("age", "age") + ": " + S.level
    x = np.arange(len(S))
    axes[0].bar(x, S.useful_sensitivity, color=ORANGE)
    axes[0].set_xticks(x, S.lab, rotation=75, fontsize=5.5), axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("falls warned $\\geq$200 ms"), axes[0].set_title("(a) Predictor: useful warnings")
    axes[1].bar(x, S.false_alarms_per_hour, color=GRAY)
    axes[1].set_xticks(x, S.lab, rotation=75, fontsize=5.5)
    axes[1].set_ylabel("false alarms per hour"), axes[1].set_title("(b) Predictor: false alarms")
    ax = axes[2]
    names = [n for n in ("none", "pd", "dqn5_finetune_s42", "ppo_scratch_s42") if n in C]
    lab = {"none": "none", "pd": "PD", "dqn5_finetune_s42": "DQN-5 ft", "ppo_scratch_s42": "PPO"}
    col = {"none": GRAY, "pd": INK, "dqn5_finetune_s42": ORANGE, "ppo_scratch_s42": PURPLE}
    lv = ["light", "medium", "heavy"]
    for k, n in enumerate(names):
        ax.bar(np.arange(3) + (k - 1.5) * 0.2, [C[n]["subgroups"]["mass_group"][q] for q in lv], 0.2,
               color=col[n], label=lab[n])
    ax.set_xticks(range(3), lv), ax.set_ylabel("fall rate"), ax.set_title("(c) Controllers by body mass")
    ax.set_ylim(0, 0.6)
    ax.legend(frameon=False, fontsize=6, ncol=2, loc="upper left")
    fig.tight_layout()
    save(fig, "fig_subgroups.png")


def fig_gan(stress: dict) -> None:
    """W5 transfer: pre-fall window GAN and adversarial perturbations."""
    import torch
    from w6.adversarial import load_window_generator, perturbation_library, sample_windows
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.1))
    ax = axes[0]
    for init, c, lab in (("w5", ORANGE, "critic from W5"), ("scratch", GRAY, "random init")):
        f = LOG_DIR / f"gan_prefall_{init}.csv"
        if f.exists():
            h = pd.read_csv(f)
            ax.plot(h.g_step, h.fd_prefall, color=c, marker="o", ms=2, lw=1, label=lab)
    ax.set_yscale("log"), ax.set_xlabel("generator steps"), ax.set_ylabel("FD to real pre-fall windows")
    ax.set_title("(a) cWGAN-GP of pre-falls"), ax.legend(frameon=False, fontsize=5.5)
    ax = axes[1]
    d = load_split("val")
    r = usable_rows(d)
    pos = r[d["label"][r] == 1][::40][:25]
    for j in pos:
        ax.plot(np.arange(16) * 0.02, d["cp"][j - 15:j + 1, 2] / 0.2095, color=BLUE, lw=0.5, alpha=0.6)
    f = CKPT_DIR / "gan_prefall_w5init.pt"
    if f.exists():
        g, lo, hi = load_window_generator(f)
        S = sample_windows(g, lo, hi, 25, label=1, seed=3)
        for w in S:
            ax.plot(np.arange(16) * 0.02, w[:, 2] / 0.2095, color=ORANGE, lw=0.5, alpha=0.7)
    ax.plot([], [], color=BLUE, label="real"), ax.plot([], [], color=ORANGE, label="synthetic")
    ax.set_xlabel("time (s)"), ax.set_ylabel("sway (fraction of limit)"), ax.set_title("(b) Pre-fall windows")
    ax.legend(frameon=False, fontsize=5.5)
    ax = axes[2]
    lib = perturbation_library(12, seed=5)
    tt = np.arange(16) / 25
    for w in lib:
        ax.plot(tt, w, color=GRAY, lw=0.6)
    for n, c in (("pd", INK), ("dqn5_finetune_s42", ORANGE), ("ppo_scratch_s42", PURPLE)):
        if n in stress:
            ax.plot(tt, stress[n]["gan_wave"], color=c, lw=1.4, label=f"GAN adversary vs {n.split('_')[0].upper()}")
    if "pd" in stress:
        ax.plot(tt, stress["pd"]["raw_wave"], color=RED, lw=1, ls="--", label="raw adversary vs PD")
    ax.set_xlabel("time (s)"), ax.set_ylabel("platform accel. (m s$^{-2}$)"), ax.set_title("(c) Perturbations")
    ax.set_ylim(-3.2, 5.5)
    ax.legend(frameon=False, fontsize=4.8, loc="upper left")
    ax = axes[3]
    names = [n for n in ("none", "pd", "dqn2_zeroshot", "dqn5_finetune_s42", "ppo_scratch_s42", "risk_gated_pd")
             if n in stress]
    short = {"none": "none", "pd": "PD", "dqn2_zeroshot": "DQN-0", "dqn5_finetune_s42": "DQN-5",
             "ppo_scratch_s42": "PPO", "risk_gated_pd": "gated", "gravity": "GC"}
    x = np.arange(len(names))
    ax.bar(x - 0.27, [stress[n]["random_fall_rate"] for n in names], 0.27, color=GRAY, label="random")
    ax.bar(x, [stress[n]["gan_adv_fall_rate"] for n in names], 0.27, color=ORANGE, label="GAN adversary")
    ax.bar(x + 0.27, [stress[n]["raw_adv_fall_rate"] for n in names], 0.27, color=RED, label="raw adversary")
    ax.set_xticks(x, [short[n] for n in names], rotation=60, fontsize=6)
    ax.set_ylabel("test fall rate (1 perturbation)"), ax.set_ylim(0, 1.25)
    ax.set_title("(d) Stress test"), ax.legend(frameon=False, fontsize=5, loc="upper right")
    fig.tight_layout()
    save(fig, "fig_gan.png")


# --------------------------------------------------------------------------- #
# Tables and macros
# --------------------------------------------------------------------------- #
def tables(R: dict, E: dict, stress: dict, pre: dict) -> Macros:
    """Write the LaTeX tables and return the macros."""
    M = Macros()
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    tri, coh = load_trials(), load_cohort()
    # ---- dataset ---------------------------------------------------------------
    rows = []
    for name in ("train", "val", "test"):
        d = load_split(name)
        u = usable_rows(d)
        t = tri[tri.split == name]
        rows.append(f"{name} & {int((coh.split == name).sum())} & {len(t)} & {pct(t.fell.mean())} & "
                    f"{pct((t.fall_side[t.fell] == -1).mean())} & {len(u) * 0.02 / 60:.0f} & {big(len(u))} & "
                    f"{pct(d['label'][u].mean(), 2)} \\\\ \\hline")
        key = name.capitalize()
        M[f"nPat{key}"], M[f"nTri{key}"] = int((coh.split == name).sum()), len(t)
        M[f"nWin{key}"], M[f"posRate{key}"] = big(len(u)), pct(d["label"][u].mean(), 2)
        M[f"fallRate{key}"] = pct(t.fell.mean())
        M[f"minutes{key}"] = f"{len(u) * 0.02 / 60:.0f}"
    (GEN_DIR / "tab_dataset.tex").write_text("\n".join(rows) + "\n")
    M["backwardShare"] = pct((tri.fall_side[tri.fell] == -1).mean())
    M["nPatAll"], M["nTriAll"] = len(coh), len(tri)
    t_none = tri[tri.policy == "none"].merge(coh[["pid", "impairment"]], on="pid")
    for imp in ("none", "sensory", "delay", "weakness"):
        M[f"noAssistFall{imp.capitalize()}"] = pct(t_none[t_none.impairment == imp].fell.mean())
    for k, v in pre.items():
        M["pre" + "".join(w.capitalize() for w in k.split("_"))] = fmt(v, 2)

    # ---- predictors (master table) -----------------------------------------------
    P = R["predictors"]["models"]
    rows = []
    best_auprc = max(agg(P, n, lambda r: r["auprc"])[0] or 0 for n, *_ in PRED_ROWS)
    for n, s, lab, st in PRED_ROWS:
        m_auroc = agg(P, n, lambda r: r["auroc"])
        m_auprc = agg(P, n, lambda r: r["auprc"])
        if m_auroc[0] is None:
            continue
        g = lambda key, op="thr_f1": agg(P, n, lambda r: r[op][key])  # noqa: E731
        bold = abs(m_auprc[0] - best_auprc) < 1e-9
        auprc = ms(*m_auprc)
        if bold:
            auprc = f"\\textbf{{{auprc}}}"
        rows.append(
            f"{s} & {lab} & {st} & {ms(*m_auroc)} & {auprc} & {fmt(g('sensitivity')[0])} & "
            f"{fmt(g('specificity')[0])} & {fmt(g('ppv')[0])} & {fmt(g('npv')[0], 4)} & "
            f"{fmt(g('sensitivity', 'thr_sens90')[0])} & {fmt(g('specificity', 'thr_sens90')[0])} & "
            f"{fmt(g('ppv', 'thr_sens90')[0])} & {fmt(g('useful_sensitivity')[0])} & "
            f"{fmt(g('lead_median_s')[0], 2)} & {fmt(g('false_alarms_per_hour')[0], 0)} \\\\ \\hline")
        key = mkey(n)
        M[f"{key}AUROC"], M[f"{key}AUPRC"] = fmt(m_auroc[0]), fmt(m_auprc[0])
        M[f"{key}AUPRCsd"] = fmt(m_auprc[1])
        for k2, k3 in (("sensitivity", "Sens"), ("specificity", "Spec"), ("ppv", "PPV"), ("npv", "NPV"),
                       ("fall_sensitivity", "Fall"), ("useful_sensitivity", "Useful"),
                       ("lead_median_s", "Lead"), ("false_alarms_per_hour", "FA")):
            v = g(k2)[0]
            M[f"{key}{k3}"] = fmt(v, 0 if k3 == "FA" else (2 if k3 == "Lead" else 3))
            v9 = g(k2, "thr_sens90")[0]
            M[f"{key}{k3}Hi"] = fmt(v9, 0 if k3 == "FA" else (2 if k3 == "Lead" else 3))
    # per-run macros of the models discussed individually in the text
    for n in ("lstm_finetune_s42", "lstm_scratch_s42"):
        r, key = P[n], mkey(n)
        M[f"{key}AUROC"], M[f"{key}AUPRC"] = fmt(r["auroc"]), fmt(r["auprc"])
        for k2, k3 in (("sensitivity", "Sens"), ("specificity", "Spec"), ("ppv", "PPV"), ("npv", "NPV"),
                       ("fall_sensitivity", "Fall"), ("useful_sensitivity", "Useful"),
                       ("lead_median_s", "Lead"), ("false_alarms_per_hour", "FA")):
            d_ = 0 if k3 == "FA" else (2 if k3 == "Lead" else (4 if k3 == "Spec" else 3))
            M[f"{key}{k3}"] = fmt(r["thr_f1"][k2], d_)
            M[f"{key}{k3}Hi"] = fmt(r["thr_sens90"][k2], d_)
    # published pre-impact detectors (kept in the generated file: a \multicolumn right
    # after \input inside a tabular triggers "Misplaced \omit")
    rows += [
        "\\multicolumn{15}{l}{\\emph{Published pre-impact detectors (simulated falls vs.\\ daily activities; "
        "not the same task):}} \\\\",
        "Lit. & Threshold detectors \\cite{hu2016} & -- & -- & -- & 0.95--1.00 & 0.92--1.00 & -- & -- & -- & -- "
        "& -- & -- & 0.07--0.75 & -- \\\\",
        "Lit. & ML detectors (SVM, HMM, ANN) \\cite{hu2016} & -- & -- & -- & 0.80--1.00 & 0.86--1.00 & -- & -- & "
        "-- & -- & -- & -- & 0.04--0.40 & -- \\\\",
        "Lit. & VA / TF thresholds on SisFall \\cite{ahn2019} & -- & -- & -- & 1.00 & 0.78--0.84 & -- & -- & -- & "
        "-- & -- & -- & 0.40--0.43 & -- \\\\ \\hline"]
    (GEN_DIR / "tab_predictors.tex").write_text("\n".join(rows) + "\n")
    for n in ("lstm_finetune_s42", "lstm_scratch_s42", "lstm_zeroshot", "w1_rf_retrained", "heur_xcom"):
        lo_hi = R["predictors"]["main"].get("bootstrap_auprc", {}).get(n)
        if lo_hi:
            key = mkey(n)
            M[f"{key}CIlo"], M[f"{key}CIhi"] = fmt(lo_hi[0]), fmt(lo_hi[1])
    main_meta = P["lstm_finetune_s42"]["meta"]
    M["thrFone"], M["thrSensHi"] = fmt(main_meta["thr_f1"]), fmt(main_meta["thr_sens90"])
    M["mainParams"] = big(main_meta["params"])
    M["mainTrainTime"] = f"{main_meta['train_time_s'] / 60:.1f}"
    M["mainNtrain"] = big(main_meta["n_train"])
    M["mainEpoch"] = main_meta.get("best_epoch", "--")
    M["zeroThrWtwo"] = fmt(P["lstm_zeroshot"]["meta"].get("thr_w2"))
    cal = R["predictors"]["main"]
    M["eceRaw"], M["ecePlatt"] = fmt(cal["calibration"]["ece"]), fmt(cal["calibration_platt"]["ece"])
    M["brierRaw"], M["brierPlatt"] = fmt(cal["calibration"]["brier"], 4), fmt(cal["calibration_platt"]["brier"], 4)
    # threshold sweep table
    sw = cal["sweep"]
    rows = [f"{s['threshold']:.2f} & {fmt(s['sensitivity'])} & {fmt(s['specificity'], 4)} & {fmt(s['ppv'])} & "
            f"{fmt(s['npv'], 4)} & {fmt(s['fall_sensitivity'])} & {fmt(s['useful_sensitivity'])} & "
            f"{fmt(s['lead_median_s'], 2)} & {fmt(s['false_alarms_per_hour'], 0)} \\\\ \\hline" for s in sw]
    (GEN_DIR / "tab_sweep.tex").write_text("\n".join(rows) + "\n")
    # decision curve: threshold range where the model beats both defaults
    dc = cal["decision_curve_platt"]
    better = [t for t, m_, a in zip(dc["threshold"], dc["model"], dc["treat_all"]) if m_ > max(a, 0)]
    M["dcaLo"], M["dcaHi"] = (fmt(min(better), 2), fmt(max(better), 2)) if better else ("--", "--")
    # seeds
    sd = R["predictors"]["seeds"]
    for fam, key in (("lstm_finetune", "Ft"), ("lstm_scratch", "Sc")):
        if fam in sd:
            M[f"seed{key}AUPRC"] = f"{sd[fam]['auprc'][0]:.3f}"
            M[f"seed{key}AUPRCsd"] = f"{sd[fam]['auprc'][1]:.3f}"
            M[f"seed{key}Useful"] = f"{sd[fam]['useful_sensitivity'][0]:.3f}"
            M[f"seed{key}FA"] = f"{sd[fam]['false_alarms_per_hour'][0]:.0f}"

    # ---- ablations ----------------------------------------------------------------
    def row(n):
        r = P.get(n)
        return None if r is None else (r["auprc"], r["thr_f1"]["useful_sensitivity"],
                                       r["thr_f1"]["false_alarms_per_hour"], r["thr_f1"]["lead_median_s"])
    base = row("lstm_finetune_s42")
    abl = [("A0", "Main design (W2 fine-tuned, preprocessing, class weights, physiological aug.)",
            "lstm_finetune_s42"),
           ("A1a", "Transfer $\\rightarrow$ random initialisation", "lstm_scratch_s42"),
           ("A1b", "Transfer $\\rightarrow$ frozen W2 encoder (head only)", "lstm_frozen_s42"),
           ("A1c", "Transfer $\\rightarrow$ zero-shot (no medical training)", "lstm_zeroshot"),
           ("A1d", "10\\,\\% of patients, W2 fine-tuned", "lstm_finetune_p10_s42"),
           ("A1e", "10\\,\\% of patients, random initialisation", "lstm_scratch_p10_s42"),
           ("A1f", "10\\,\\% of patients, W2 fine-tuned with lr $10^{-4}$", "lstm_finetune_p10_lr4_s42"),
           ("A2a", "Medical preprocessing $\\rightarrow$ raw sensors (W2 init)", "lstm_finetune_raw_s42"),
           ("A2b", "Medical preprocessing $\\rightarrow$ raw sensors (scratch)", "lstm_scratch_raw_s42"),
           ("A3a", "Class weights $\\rightarrow$ no balancing", "lstm_finetune_balnone_s42"),
           ("A3b", "Class weights $\\rightarrow$ cWGAN-GP synthetic pre-falls (W5 critic)", "lstm_finetune_balgan_s42"),
           ("A4a", "Physiological aug. $\\rightarrow$ none", "lstm_finetune_augnone_s42"),
           ("A4b", "Physiological aug. $\\rightarrow$ generic (sign flip + noise)", "lstm_finetune_auggeneric_s42")]
    rows = []
    for tag, lab, n in abl:
        r = row(n)
        if r is None:
            continue
        dlt = "--" if n == "lstm_finetune_s42" else f"{r[0] - base[0]:+.3f}"
        rows.append(f"{tag} & {lab} & {r[0]:.3f} & {dlt} & {fmt(r[1])} & {fmt(r[3], 2)} & {fmt(r[2], 0)} \\\\ \\hline")
        key = "abl" + mkey(tag)
        M[f"{key}AUPRC"], M[f"{key}Delta"] = fmt(r[0]), dlt
        M[f"{key}Useful"], M[f"{key}FA"] = fmt(r[1]), fmt(r[2], 0)
        M[f"{key}ECE"] = fmt(P[n].get("ece"))
    (GEN_DIR / "tab_ablation.tex").write_text("\n".join(rows) + "\n")
    # low-data seeds
    for fam, key in (("lstm_finetune_p10", "LowFt"), ("lstm_scratch_p10", "LowSc"), ("lstm_finetune_p10_lr4", "LowFtLr")):
        m_, s_, c_ = agg(P, fam, lambda r: r["auprc"])
        M[f"{key}AUPRC"], M[f"{key}AUPRCsd"] = fmt(m_), fmt(s_)
        m_, s_, c_ = agg(P, fam, lambda r: r["thr_f1"]["useful_sensitivity"])
        M[f"{key}Useful"] = fmt(m_)

    # jumpstart: validation AUPRC after the first epoch (transfer-learning metric)
    for fam, key in (("lstm_finetune", "JumpFt"), ("lstm_scratch", "JumpSc"), ("lstm_finetune_p10", "JumpFtLow"),
                     ("lstm_scratch_p10", "JumpScLow"), ("lstm_finetune_p10_lr4", "JumpFtLrLow")):
        v = [pd.read_csv(LOG_DIR / f"{fam}_s{s_}.csv").val_auprc.iloc[0] for s_ in SEEDS
             if (LOG_DIR / f"{fam}_s{s_}.csv").exists()]
        b = [int(pd.read_csv(LOG_DIR / f"{fam}_s{s_}.csv").val_auprc.idxmax()) + 1 for s_ in SEEDS
             if (LOG_DIR / f"{fam}_s{s_}.csv").exists()]
        if v:
            M[key], M[f"{key}Epoch"] = fmt(float(np.mean(v))), f"{np.mean(b):.0f}"

    # ---- subgroups (predictor) -------------------------------------------------------
    rows = []
    for s in R["predictors"]["subgroups"]:
        g = s["group"].replace("_group", "").replace("_", " ")
        rows.append(f"{g} & {s['level']} & {s['patients']} & {s['n_falls']} & {fmt(s['auprc'])} & "
                    f"{fmt(s['sensitivity'])} & {fmt(s['specificity'], 4)} & {fmt(s['ppv'])} & "
                    f"{fmt(s['useful_sensitivity'])} & {fmt(s['lead_median_s'], 2)} & "
                    f"{fmt(s['false_alarms_per_hour'], 0)} \\\\ \\hline")
        key = "sub" + "".join(w.capitalize() for w in (s["group"].split("_")[0] + " " + s["level"]).split())
        key = "".join(ch for ch in key if ch.isalpha())
        M[f"{key}Useful"], M[f"{key}FA"] = fmt(s["useful_sensitivity"]), fmt(s["false_alarms_per_hour"], 0)
        M[f"{key}AUPRC"], M[f"{key}Sens"] = fmt(s["auprc"]), fmt(s["sensitivity"])
        M[f"{key}Lead"] = fmt(s["lead_median_s"], 2)
    (GEN_DIR / "tab_subgroups.tex").write_text("\n".join(rows) + "\n")

    # ---- failure modes -------------------------------------------------------------
    fm = R["predictors"]["failure_modes"]
    M["fpDropout"], M["fpClean"] = pct(fm["fp_rate_dropout"], 2), pct(fm["fp_rate_clean"], 2)
    for k in ("forward", "backward"):
        M[f"{k}Falls"], M[f"{k}Warned"] = fm[f"{k}_falls"], fmt(fm[f"{k}_warned"])
        M[f"{k}Lead"] = fmt(fm[f"{k}_lead_median"], 2)
    for dlev in DIFFICULTY:
        M[f"lead{dlev.capitalize()}"] = fmt(fm[f"lead_median_{dlev}"], 2)
    M["shortLeadShare"] = pct(fm["short_lead_share"])
    M["alarmHighAssist"] = pct(fm["alarm_rate_high_assist_safe"], 2)
    M["alarmLowAssist"] = pct(fm["alarm_rate_low_assist_safe"], 2)

    # ---- controllers -------------------------------------------------------------------
    C = R["controllers"]["controllers"]
    rows = []
    best_fr = min(agg(C, n, lambda r: r["summary"]["fall_rate"])[0] or 9 for n, *_ in CTRL_ROWS)
    for n, s, lab, st in CTRL_ROWS:
        fr = ctrl_metric(C, n, "fall_rate")
        if fr[0] is None:
            continue
        g = lambda k: ctrl_metric(C, n, k)  # noqa: E731
        cell = ms(*fr)
        if abs(fr[0] - best_fr) < 1e-9:
            cell = f"\\textbf{{{cell}}}"
        hi = agg(C, n, lambda r: r["summary"]["fall_rate_by_difficulty"]["high"])
        rows.append(f"{s} & {lab} & {st} & {cell} & {fmt(hi[0])} & {fmt(g('falls_per_100_perts')[0], 1)} & "
                    f"{fmt(g('rms_sway_deg')[0], 2)} & {fmt(g('mean_abs_torque')[0], 1)} & "
                    f"{pct(g('assist_on_share')[0], 0)} & {pct(g('saturation_share')[0], 1)} & "
                    f"{fmt(g('rms_torque_rate')[0], 0)} \\\\ \\hline")
        key = "ctrl" + mkey(n)
        M[f"{key}Fall"], M[f"{key}Fallsd"] = fmt(fr[0]), fmt(fr[1])
        M[f"{key}FallHigh"] = fmt(hi[0])
        M[f"{key}Tau"], M[f"{key}Rate"] = fmt(g("mean_abs_torque")[0], 1), fmt(g("rms_torque_rate")[0], 0)
        M[f"{key}Sway"], M[f"{key}On"] = fmt(g("rms_sway_deg")[0], 2), pct(g("assist_on_share")[0], 0)
        M[f"{key}Sat"] = pct(g("saturation_share")[0], 1)
        for q in ("light", "medium", "heavy"):
            v = agg(C, n, lambda r: r["subgroups"]["mass_group"][q])[0]
            M[f"{key}Mass{q.capitalize()}"] = fmt(v)
        for q in ("F", "M"):
            M[f"{key}Sex{q}"] = fmt(agg(C, n, lambda r: r["subgroups"]["sex"][q])[0])
        for q in ("light", "heavy"):
            M[f"{key}Sat{q.capitalize()}"] = pct(agg(C, n, lambda r: r["summary"]["sat_by_mass"][q])[0], 1)
        for q in ("none", "sensory", "delay", "weakness"):
            M[f"{key}Imp{q.capitalize()}"] = fmt(agg(C, n, lambda r: r["subgroups"]["impairment"][q])[0])
        for q in ("young", "middle", "older"):
            M[f"{key}Age{q.capitalize()}"] = fmt(agg(C, n, lambda r: r["subgroups"]["age_group"][q])[0])
    (GEN_DIR / "tab_controllers.tex").write_text("\n".join(rows) + "\n")
    pv = R["controllers"]["paired_vs_pd"]
    for n, v in pv.items():
        key = "pair" + mkey(n)
        M[f"{key}"], M[f"{key}Lo"], M[f"{key}Hi"] = f"{v['mean']:+.3f}", f"{v['lo']:+.3f}", f"{v['hi']:+.3f}"
    pdt = json.loads((LOG_DIR / "pd_tuning.json").read_text())["best"]
    M["pdK"], M["pdD"] = fmt(pdt["k"], 2), fmt(pdt["d"], 2)
    for n in ("dqn5_finetune_s42", "dqn5_scratch_s42", "ppo_scratch_s42", "dqn2_finetune_s42"):
        f = CKPT_DIR / f"ctrl_{n}.pt"
        if f.exists():
            import torch
            meta = torch.load(f, map_location="cpu", weights_only=False)["meta"]
            key = "rl" + mkey(n)
            M[f"{key}Time"] = f"{meta['train_time_s'] / 60:.1f}"
    # validation fall rate after the first 5 and the last episodes (sample efficiency)
    for fam, key in (("dqn5_finetune", "Ft"), ("dqn5_scratch", "Sc"), ("ppo_scratch", "Ppo"),
                     ("dqn2_finetune", "TwoFt"), ("dqn2_scratch", "TwoSc")):
        first, last = [], []
        for s_ in SEEDS:
            f = LOG_DIR / f"{fam}_s{s_}.csv"
            if f.exists():
                h = pd.read_csv(f).dropna(subset=["val_fall_rate"])
                first.append(float(h.val_fall_rate.iloc[0]))
                last.append(float(h.val_fall_rate.min()))
        if first:
            M[f"valFirst{key}"], M[f"valBest{key}"] = fmt(float(np.mean(first))), fmt(float(np.mean(last)))
    # ---- original domain (CartPole) results -----------------------------------------
    f = ROOT_DIR / "runs" / "workshop5" / "cumulative_results.csv"
    cum = pd.read_csv(f)
    lines = [f"{r.workshop} & {r.model.replace('LSTM (W2), ', 'LSTM, ')} & {r.roc_auc:.3f} & {r.pr_auc:.3f} & {r.recall:.3f} & {r.f1:.3f} \\\\ \\hline"
             for r in cum.itertuples()]
    (GEN_DIR / "tab_original.tex").write_text("\n".join(lines) + "\n")
    w3 = json.loads((ROOT_DIR / "runs" / "workshop3" / "test_results.json").read_text())
    for cond in ("nominal", "noisy"):
        for p_ in w3["conditions"][cond]["policies"]:
            if p_["policy"].startswith("DQN"):
                M[f"wthreeDQN{cond.capitalize()}"] = f"{p_['mean_return']:.1f}"
                M[f"wthreeDQNSucc{cond.capitalize()}"] = pct(p_["success_rate"], 0)

    # ---- explanations ------------------------------------------------------------------
    p = E["predictor"]
    for k, c in enumerate(CP_COLS):
        name = "".join(ch for ch in c.title() if ch.isalpha())
        M[f"share{name}Pos"], M[f"share{name}Neg"] = pct(p["channel_share_pos"][k]), pct(p["channel_share_neg"][k])
        M[f"occ{name}"] = fmt(p["occlusion_drop_pos"][k])
    M["shareKinPos"] = pct(p["channel_share_pos"][2] + p["channel_share_pos"][3])
    M["recentShare"] = pct(p["recent_share_pos"])
    M["delTop"], M["delRandom"] = fmt(p["deletion_drop_top"]), fmt(p["deletion_drop_random"])
    M["delK"] = p["deletion_k"]
    M["randRho"] = fmt(p["randomisation_spearman"], 2)
    M["rhoXcomAll"] = fmt(p["spearman_risk_vs_xcom"], 2)
    M["rhoXcom"] = fmt(p["spearman_pos_vs_xcom"], 2)
    M["topOverlap"] = pct(p["top2_overlap_xcom"], 0)
    M["fpNearFall"], M["fpCount"] = pct(p["fp_near_fall_share"], 0), big(p["fp_count"])
    M["completeErr"] = fmt(p["completeness_error"], 3)
    rows = []
    for k, c in enumerate(p["cases"]):
        sh = c["channel_share"]
        top = CP_COLS[int(np.argmax(sh))]
        stf = "--" if c["steps_to_fall"] is None else f"{c['steps_to_fall'] * 0.02:.2f}"
        side = {1: "fwd", -1: "bwd", 0: "--"}[c["fall_side"]]
        rows.append(f"{k + 1} & {c['kind']} & {c['prob']:.3f} & {stf} & {side} & {CH_LABEL[top]} & "
                    f"{pct(sh[2] + sh[3], 0)} & {pct(sh[4], 0)} & {pct(c['missing'], 0)} & "
                    f"{c['accel']:.1f} & {c['xcom_last']:+.2f} & CASENOTE{k + 1} \\\\ \\hline")
        M[f"case{chr(65 + k)}Prob"] = fmt(c["prob"])
        M[f"case{chr(65 + k)}Kin"] = pct(sh[2] + sh[3], 0)
        M[f"case{chr(65 + k)}Assist"] = pct(sh[4], 0)
    raw = "\n".join(rows) + "\n"
    (GEN_DIR / "tab_cases_raw.tex").write_text(raw)
    for notes, fname, sides in ((CASE_NOTES, "tab_cases.tex", None), (CASE_NOTES_ES, "tab_cases_es.tex", ES_SIDES)):
        txt = raw
        for k in range(len(p["cases"]), 0, -1):
            txt = txt.replace(f"CASENOTE{k}", notes.get(k, ""))
        if sides:
            for a, b in sides.items():
                txt = txt.replace(f"& {a} &", f"& {b} &")
        (GEN_DIR / fname).write_text(txt)
    cc = E["controllers"]
    for n in ("pd", "gravity", "dqn2_zeroshot", "dqn5_finetune_s42", "dqn5_scratch_s42", "ppo_scratch_s42"):
        key = "gain" + mkey(n)
        if f"{n}_gain_theta" in cc:
            # (gains are reported for the continuous controllers only: the discrete DQN
            #  policies are piecewise constant, so they are described by their policy maps)
            if not n.startswith("dqn"):
                M[f"{key}Th"], M[f"{key}Om"] = fmt(cc[f"{n}_gain_theta"], 0), fmt(cc[f"{n}_gain_thetadot"], 1)
            ag = cc.get(f"{n}_sign_agreement_pd")
            M[f"{key}Agree"] = pct(ag, 0) if ag is not None else "--"

    # ---- GAN / stress --------------------------------------------------------------------
    import torch
    for init, key in (("w5init", "Wfive"), ("scratch", "Scratch")):
        f = CKPT_DIR / f"gan_prefall_{init}.pt"
        if f.exists():
            meta = torch.load(f, map_location="cpu", weights_only=False)["meta"]
            M[f"ganFD{key}"], M["ganFDfloor"] = fmt(meta["best_fd"], 2), fmt(meta["fd_floor"], 2)
            M[f"ganTime{key}"] = f"{meta['train_time_s'] / 60:.1f}"
            if key == "Wfive":
                M["prefallCopied"] = meta.get("critic_tensors_copied", 0)
    for init in ("w5", "scratch"):
        f = LOG_DIR / f"gan_prefall_{init}.csv"
        if f.exists():
            h = pd.read_csv(f)
            # (the critic initialisation cannot change the generator before its first update,
            #  so the comparison starts at the first logged check after it: 250 and 500 updates)
            M[f"ganFDfirst{'Wfive' if init == 'w5' else 'Scratch'}"] = fmt(float(h.fd_prefall.iloc[min(1, len(h) - 1)]), 2)
            M[f"ganFDmid{'Wfive' if init == 'w5' else 'Scratch'}"] = fmt(float(h.fd_prefall.iloc[min(2, len(h) - 1)]), 2)
    f = CKPT_DIR / "gan_perturbation.pt"
    if f.exists():
        meta = torch.load(f, map_location="cpu", weights_only=False)["meta"]
        M["pertCopied"] = meta["copied_layers"]
    # realism of an adversarial waveform = its critic score as a percentile among the critic scores of
    # 4,000 real library waveforms (the same ones that define critic_real_p10); the raw critic score of a
    # WGAN critic has no absolute scale, so only its rank among real waveforms is reported
    real_scores = None
    if stress and f.exists():
        from w6.adversarial import critic_realism, perturbation_library
        real_scores = np.sort(critic_realism(perturbation_library(20000, seed=42)[:4000]))

    def rank(score: float) -> float:
        """Percentile (0-100) of a critic score among the real library waveforms."""
        return 100.0 * float(np.searchsorted(real_scores, score)) / len(real_scores)

    def rank_txt(score: float) -> str:
        r = rank(score)
        return "$<$1" if r < 1 else f"{r:.0f}"

    rows, gan_ranks, raw_ranks = [], [], []
    short = {"none": "No assistance", "pd": "PD (tuned)", "gravity": "Gravity compensation",
             "dqn2_zeroshot": "DQN zero-shot (W3)", "dqn5_finetune_s42": "DQN-5 fine-tuned",
             "dqn5_scratch_s42": "DQN-5 scratch", "ppo_scratch_s42": "PPO actor-critic",
             "risk_gated_pd": "Risk-gated PD"}
    for n, lab in short.items():
        if n not in stress:
            continue
        s = stress[n]
        rows.append(f"{lab} & {fmt(s['random_fall_rate'])} & {fmt(s['random_worst_wave_fall_rate'])} & "
                    f"{fmt(s['gan_adv_fall_rate'])} & {fmt(s['raw_adv_fall_rate'])} & {rank_txt(s['gan_realism'])} & "
                    f"{rank_txt(s['raw_realism'])} \\\\ \\hline")
        gan_ranks.append(rank(s["gan_realism"]))
        raw_ranks.append(rank(s["raw_realism"]))
        key = "st" + mkey(n)
        M[f"{key}Rand"], M[f"{key}Gan"], M[f"{key}Raw"] = (fmt(s["random_fall_rate"]), fmt(s["gan_adv_fall_rate"]),
                                                         fmt(s["raw_adv_fall_rate"]))
        M[f"{key}Worst"] = fmt(s["random_worst_wave_fall_rate"])
    (GEN_DIR / "tab_stress.tex").write_text("\n".join(rows) + "\n")
    if stress:
        M["realLibrary"], M["realPten"] = fmt(stress["library_realism"], 2), fmt(stress["critic_real_p10"], 2)
        if gan_ranks:
            M["realGanPctMin"], M["realGanPctMax"] = f"{min(gan_ranks):.0f}", f"{max(gan_ranks):.0f}"
            M["realRawPctMax"] = f"{max(raw_ranks):.1f}"
    return M


def failure_tables(M: Macros) -> None:
    """Write the five-failure-mode table (English and Spanish) from the macros."""
    en = [
        ("A", "Late warning on violent perturbations",
         f"{M['shortLeadShare']}\\% of test falls warned $<$200 ms ahead; case 6: risk {M['caseFProb']} "
         "reached only 0.30 s before a backward fall during a 2.8 m/s$^2$ push",
         "The harness must arrest the fall; injury if it is slack",
         "Harness load-cell log; review every fall with lead $<$200 ms; lower the difficulty"),
        ("B", "False alarms during insole dropouts",
         f"alarm rate in safe windows {M['fpDropout']}\\% with dropout vs {M['fpClean']}\\% without; "
         f"consumer devices {M['subDeviceConsumerFA']} vs clinic {M['subDeviceClinicFA']} FA/h; case 8",
         "Alarm fatigue; needless harness tension and assist",
         "Dropout indicator on the display; insole check; per-device threshold"),
        ("C", "Bang-bang transferred policy (W3 zero-shot)",
         f"{M['ctrlDqnTwoZeroshotFall']} falls per trial vs {M['ctrlNoneFall']} unassisted; "
         f"mean $|\\tau|$ {M['ctrlDqnTwoZeroshotTau']} N m, rate {M['ctrlDqnTwoZeroshotRate']} N m/s "
         f"(PD: {M['ctrlPdRate']})",
         "Jolts and destabilises the patient; discomfort, possible injury",
         "Commissioning test in shadow mode; torque-rate watchdog"),
        ("D", "Destabilising published controller (gravity compensation)",
         f"{M['ctrlGravityFall']} falls per trial vs {M['ctrlNoneFall']} unassisted; saturation "
         f"{M['ctrlGravitySatHeavy']}\\% of the time in heavy vs {M['ctrlGravitySatLight']}\\% in light patients",
         "Actively pushes patients into falls",
         "Compare against unassisted trials before enabling; monitor the fall rate"),
        ("E", "Weak patients under-served by every assist",
         f"tuned PD: {M['ctrlPdImpWeakness']} falls per trial with weakness vs {M['ctrlPdImpNone']} without "
         f"impairment; DQN-5: {M['ctrlDqnFiveFinetuneImpWeakness']} vs {M['ctrlDqnFiveFinetuneImpNone']}",
         "The group that needs help most gains least (forward falls)",
         "Per-impairment reporting; add plantarflexion support (stiffness) for weakness"),
    ]
    es = [
        ("A", "Aviso tard\\'io ante perturbaciones violentas",
         f"{M['shortLeadShare']}\\% de las ca\\'idas de test avisadas con $<$200 ms; caso 6: riesgo {M['caseFProb']} "
         "alcanzado solo 0.30 s antes de una ca\\'ida hacia atr\\'as durante un empuje de 2.8 m/s$^2$",
         "El arn\\'es debe frenar la ca\\'ida; lesi\\'on si est\\'a flojo",
         "Registro de la celda de carga del arn\\'es; revisar cada ca\\'ida con anticipaci\\'on $<$200 ms; bajar la dificultad"),
        ("B", "Falsas alarmas durante p\\'erdidas de la plantilla",
         f"tasa de alarma en ventanas seguras {M['fpDropout']}\\% con p\\'erdida vs {M['fpClean']}\\% sin ella; "
         f"dispositivos de consumo {M['subDeviceConsumerFA']} vs cl\\'inicos {M['subDeviceClinicFA']} FA/h; caso 8",
         "Fatiga de alarmas; tensi\\'on del arn\\'es y asistencia innecesarias",
         "Indicador de p\\'erdida en la pantalla; revisar la plantilla; umbral por dispositivo"),
        ("C", "Pol\\'itica transferida bang-bang (W3 zero-shot)",
         f"{M['ctrlDqnTwoZeroshotFall']} ca\\'idas por ensayo vs {M['ctrlNoneFall']} sin asistencia; "
         f"$|\\tau|$ medio {M['ctrlDqnTwoZeroshotTau']} N m, tasa {M['ctrlDqnTwoZeroshotRate']} N m/s (PD: {M['ctrlPdRate']})",
         "Sacude y desestabiliza al paciente; molestia, posible lesi\\'on",
         "Prueba de puesta en marcha en modo sombra; vigilancia de la tasa de torque"),
        ("D", "Controlador publicado que desestabiliza (compensaci\\'on de gravedad)",
         f"{M['ctrlGravityFall']} ca\\'idas por ensayo vs {M['ctrlNoneFall']} sin asistencia; saturaci\\'on "
         f"{M['ctrlGravitySatHeavy']}\\% del tiempo en pacientes pesados vs {M['ctrlGravitySatLight']}\\% en livianos",
         "Empuja activamente a los pacientes a caer",
         "Comparar con ensayos sin asistencia antes de activarlo; vigilar la tasa de ca\\'idas"),
        ("E", "Pacientes d\\'ebiles peor atendidos por toda asistencia",
         f"PD ajustado: {M['ctrlPdImpWeakness']} ca\\'idas por ensayo con debilidad vs {M['ctrlPdImpNone']} sin "
         f"impedimento; DQN-5: {M['ctrlDqnFiveFinetuneImpWeakness']} vs {M['ctrlDqnFiveFinetuneImpNone']}",
         "El grupo que m\\'as necesita ayuda es el que menos gana (ca\\'idas hacia adelante)",
         "Reporte por impedimento; a\\~nadir soporte de plantarflexi\\'on (rigidez) para la debilidad"),
    ]
    for rows, name in ((en, "tab_failures.tex"), (es, "tab_failures_es.tex")):
        (GEN_DIR / name).write_text("\n".join(" & ".join(r) + " \\\\ \\hline" for r in rows) + "\n")


def main() -> None:
    """Build every figure, table and macro."""
    R = json.loads((RUNS_DIR / "medical_results.json").read_text())
    E = json.loads((RUNS_DIR / "explanations.json").read_text())
    f = RUNS_DIR / "stress_results.json"
    stress = json.loads(f.read_text()) if f.exists() else {}
    P = {}
    for fp in sorted(PRED_DIR.glob("*.npz")):
        d = np.load(fp)
        P[fp.stem] = dict(p_test=d["p_test"], p_val=d["p_val"])
    test = load_split("test")
    y = test["label"][usable_rows(test)]
    fig_mapping()
    fig_data()
    pre = fig_preprocessing()
    fig_transfer(R["predictors"]["models"])
    fig_training()
    fig_roc_pr(P, y)
    meta = R["predictors"]["models"]["lstm_finetune_s42"]["meta"]
    fig_threshold(R["predictors"]["main"], {"F1": meta["thr_f1"], "sens 0.90": meta["thr_sens90"]})
    fig_calibration(R["predictors"]["main"])
    fig_ig_cases(E)
    fig_xai_global(E)
    C = R["controllers"]["controllers"]
    fig_controllers(C)
    fig_trajectories(R["controllers"]["trajectories"])
    fig_policy_maps(E)
    fig_rl_training()
    fig_subgroups(R["predictors"]["subgroups"], C)
    if stress:
        fig_gan(stress)
    M = tables(R, E, stress, pre)
    failure_tables(M)
    (GEN_DIR / "macros.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())) + "\n")
    print(f"  wrote {len(M)} macros")


if __name__ == "__main__":
    main()
