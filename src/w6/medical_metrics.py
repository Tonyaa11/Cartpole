"""
medical_metrics.py - Clinical evaluation metrics for Workshop 6.

Machine Learning - Workshop 6 (Medical Domain Adaptation & Clinical Integration)

Accuracy and AUC-ROC alone are insufficient for a diagnostic aid, so every
model is described with:

* confusion-matrix metrics at a decision threshold: sensitivity (recall of
  pneumonia), specificity, PPV (precision), NPV, F1 and accuracy;
* operating points chosen on the VALIDATION set (never on test):
    - ``default``      threshold 0.5 on the predicted probability;
    - ``youden``       maximises sensitivity + specificity - 1 (Youden, 1950);
    - ``screening``    highest threshold with sensitivity >= 0.95 (rule-out /
                       triage use: missing pneumonia is the costly error);
    - ``confirmatory`` lowest threshold with specificity >= 0.90 (rule-in);
* threshold-free discrimination: AUC-ROC and PR-AUC;
* calibration: expected calibration error (ECE, 10 bins), Brier score and the
  reliability curve (Guo et al., 2017);
* clinical utility: decision-curve net benefit (Vickers & Elkin, 2006);
* prevalence sensitivity: PPV and NPV recomputed with Bayes' rule for other
  prevalences (the test set has 62.5 % pneumonia, train 74.2 %, and a clinical
  population would have far fewer positives);
* uncertainty: 95 % percentile bootstrap intervals (2,000 resamples, Efron &
  Tibshirani, 1993).
"""

from __future__ import annotations

from typing import Dict, Iterable

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

OPERATING_POINTS = ("default", "youden", "screening", "confirmatory")


def confusion_metrics(y: np.ndarray, p: np.ndarray, thr: float) -> Dict[str, float]:
    """Clinical metrics at one threshold.

    Args:
        y (np.ndarray): True labels (1 = pneumonia).
        p (np.ndarray): Predicted probabilities.
        thr (float): Decision threshold (predict pneumonia if p >= thr).

    Returns:
        Dict[str, float]: tp, fp, tn, fn and sensitivity, specificity, ppv,
        npv, f1, accuracy.
    """
    pred = p >= thr
    tp, fp = int(np.sum(pred & (y == 1))), int(np.sum(pred & (y == 0)))
    tn, fn = int(np.sum(~pred & (y == 0))), int(np.sum(~pred & (y == 1)))
    div = lambda a, b: float(a / b) if b else float("nan")  # noqa: E731
    sens, spec = div(tp, tp + fn), div(tn, tn + fp)
    ppv, npv = div(tp, tp + fp), div(tn, tn + fn)
    f1 = div(2 * tp, 2 * tp + fp + fn)
    return {"threshold": float(thr), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "sensitivity": sens, "specificity": spec, "ppv": ppv, "npv": npv,
            "f1": f1, "accuracy": div(tp + tn, len(y))}


def choose_thresholds(y_val: np.ndarray, p_val: np.ndarray) -> Dict[str, float]:
    """Operating points selected on the validation set.

    Args:
        y_val (np.ndarray): Validation labels.
        p_val (np.ndarray): Validation probabilities.

    Returns:
        Dict[str, float]: ``default``, ``youden``, ``screening``, ``confirmatory``.
    """
    fpr, tpr, thr = roc_curve(y_val, p_val)
    thr = np.clip(thr, 0.0, 1.0)
    youden = float(thr[np.argmax(tpr - fpr)])
    ok_sens = np.flatnonzero(tpr >= 0.95)          # roc_curve is ordered by decreasing threshold
    screening = float(thr[ok_sens[0]]) if ok_sens.size else float(thr[-1])
    ok_spec = np.flatnonzero(1 - fpr >= 0.90)
    confirmatory = float(thr[ok_spec[-1]]) if ok_spec.size else float(thr[0])
    return {"default": 0.5, "youden": youden, "screening": screening, "confirmatory": confirmatory}


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins.

    Args:
        y (np.ndarray): Labels.
        p (np.ndarray): Probabilities.
        bins (int): Number of bins.

    Returns:
        float: Weighted mean |observed frequency - mean predicted probability|.
    """
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def reliability_curve(y: np.ndarray, p: np.ndarray, bins: int = 10):
    """Mean predicted probability and observed frequency per bin.

    Args:
        y (np.ndarray): Labels.
        p (np.ndarray): Probabilities.
        bins (int): Number of equal-width bins.

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]: mean probability, observed
        frequency and count of every non-empty bin.
    """
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    mp, fr, n = [], [], []
    for b in range(bins):
        m = idx == b
        if m.any():
            mp.append(p[m].mean()); fr.append(y[m].mean()); n.append(int(m.sum()))
    return np.array(mp), np.array(fr), np.array(n)


def net_benefit(y: np.ndarray, p: np.ndarray, thresholds: Iterable[float]) -> np.ndarray:
    """Decision-curve net benefit (Vickers & Elkin, 2006).

    NB(pt) = TP/n - FP/n * pt / (1 - pt): the benefit of treating the
    patients flagged at threshold probability pt, in "true positives per
    patient", penalising false positives by the odds pt / (1 - pt) that a
    clinician accepts.

    Args:
        y (np.ndarray): Labels.
        p (np.ndarray): Probabilities.
        thresholds (Iterable[float]): Threshold probabilities in (0, 1).

    Returns:
        np.ndarray: Net benefit for each threshold.
    """
    n = len(y)
    out = []
    for pt in thresholds:
        pred = p >= pt
        tp, fp = np.sum(pred & (y == 1)), np.sum(pred & (y == 0))
        out.append(tp / n - fp / n * pt / (1 - pt))
    return np.array(out)


def ppv_npv_at_prevalence(sens: float, spec: float, prevalence: float) -> Dict[str, float]:
    """PPV and NPV for another disease prevalence (Bayes' rule).

    Args:
        sens (float): Sensitivity.
        spec (float): Specificity.
        prevalence (float): Share of patients with pneumonia.

    Returns:
        Dict[str, float]: ``ppv`` and ``npv``.
    """
    ppv = sens * prevalence / (sens * prevalence + (1 - spec) * (1 - prevalence))
    npv = spec * (1 - prevalence) / (spec * (1 - prevalence) + (1 - sens) * prevalence)
    return {"ppv": float(ppv), "npv": float(npv)}


def full_report(y: np.ndarray, p: np.ndarray, thresholds: Dict[str, float],
                n_boot: int = 2000, seed: int = 0) -> Dict[str, dict]:
    """Every clinical metric with 95 % bootstrap confidence intervals.

    Args:
        y (np.ndarray): Test labels.
        p (np.ndarray): Test probabilities.
        thresholds (Dict[str, float]): Operating points chosen on validation.
        n_boot (int): Bootstrap resamples.
        seed (int): Bootstrap seed.

    Returns:
        Dict[str, dict]: ``threshold_free`` (auc, pr_auc, ece, brier with CIs)
        and one entry per operating point (confusion metrics with CIs).
    """
    rng = np.random.default_rng(seed)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(n_boot)]

    def ci(fn):
        vals = []
        for i in idx:
            if 0 < y[i].sum() < len(i):
                vals.append(fn(y[i], p[i]))
        vals = np.array(vals, dtype=float)
        vals = vals[np.isfinite(vals)]
        return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

    out = {"threshold_free": {
        "auc": float(roc_auc_score(y, p)), "auc_ci": ci(roc_auc_score),
        "pr_auc": float(average_precision_score(y, p)), "pr_auc_ci": ci(average_precision_score),
        "ece": ece(y, p), "brier": float(np.mean((p - y) ** 2)),
        "prevalence": float(y.mean()), "n": int(len(y)),
    }}
    for name, thr in thresholds.items():
        m = confusion_metrics(y, p, thr)
        for k in ("sensitivity", "specificity", "ppv", "npv", "f1", "accuracy"):
            m[f"{k}_ci"] = ci(lambda yy, pp, k=k: confusion_metrics(yy, pp, thr)[k])
        out[name] = m
    return out


def threshold_sweep(y: np.ndarray, p: np.ndarray, thresholds: np.ndarray | None = None) -> Dict[str, list]:
    """Sensitivity, specificity, PPV and NPV over a grid of thresholds.

    Args:
        y (np.ndarray): Labels.
        p (np.ndarray): Probabilities.
        thresholds (np.ndarray | None): Grid (default 0.01 ... 0.99).

    Returns:
        Dict[str, list]: One list per metric, aligned with ``threshold``.
    """
    thresholds = np.linspace(0.01, 0.99, 99) if thresholds is None else thresholds
    rows = [confusion_metrics(y, p, t) for t in thresholds]
    return {k: [r[k] for r in rows] for k in ("threshold", "sensitivity", "specificity", "ppv", "npv", "f1")}
