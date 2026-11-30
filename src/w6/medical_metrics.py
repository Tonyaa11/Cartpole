"""
medical_metrics.py - Clinical evaluation metrics for fall prediction and balance assistance.

Machine Learning - Workshop 6 (Medical Robotics Control Adaptation, Team 5)

Fall-warning metrics (the "disease detection" analogue of the brief)
----------------------------------------------------------------------
* Window level: sensitivity, specificity, PPV, NPV, F1 and accuracy at a chosen
  threshold; AUROC and AUPRC (threshold-free); threshold sweeps so a clinician
  can pick the operating point that fits their risk tolerance.
* Event level (what a therapist experiences):
  - fall sensitivity: share of falls preceded by an alarm in the last 1.5 s;
  - useful-warning sensitivity: alarm at least 200 ms before the fall. This
    is enough for the exoskeleton or harness to react; pre-impact airbags need
    ~130 ms (Hu & Qu, 2016);
  - lead time: time from the first alarm to the fall (median, IQR);
  - false alarms per hour: alarm onsets outside the 1.5 s before a fall,
    divided by the safe standing time.
* Calibration: expected calibration error (ECE, 15 bins) and Brier score.
* Decision-curve analysis: net benefit NB(p_t) = TP/N - FP/N * p_t / (1 - p_t)
  (Vickers & Elkin, 2006), against "alarm always" and "alarm never".

Balance-assistance metrics (controllers)
----------------------------------------
fall rate per trial and per 100 perturbations, RMS sway, mean assist torque,
share of time the assist is on (assist-as-needed), torque saturation and RMS
torque rate ("jerk", a comfort / safety proxy).
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

STEP_S = 0.02            # 50 Hz
PRE_FALL_STEPS = 75      # 1.5 s look-back for event-level alarms
USEFUL_LEAD_S = 0.20     # minimum useful warning time (s)


# --------------------------------------------------------------------------- #
# Window-level metrics
# --------------------------------------------------------------------------- #
def confusion_at(y: np.ndarray, p: np.ndarray, thr: float) -> Dict[str, float]:
    """Clinical metrics at one decision threshold.

    Args:
        y (np.ndarray): Binary labels (1 = fall within the warning horizon).
        p (np.ndarray): Predicted probabilities.
        thr (float): Decision threshold (alarm if ``p >= thr``).

    Returns:
        Dict[str, float]: tp, fp, tn, fn, sensitivity, specificity, ppv, npv,
        f1, accuracy and the threshold.
    """
    yhat = p >= thr
    tp = float(np.sum(yhat & (y == 1)))
    fp = float(np.sum(yhat & (y == 0)))
    tn = float(np.sum(~yhat & (y == 0)))
    fn = float(np.sum(~yhat & (y == 1)))
    div = lambda a, b: a / b if b > 0 else float("nan")  # noqa: E731
    sens, spec = div(tp, tp + fn), div(tn, tn + fp)
    ppv, npv = div(tp, tp + fp), div(tn, tn + fn)
    f1 = div(2 * tp, 2 * tp + fp + fn)
    return dict(threshold=float(thr), tp=tp, fp=fp, tn=tn, fn=fn, sensitivity=sens,
                specificity=spec, ppv=ppv, npv=npv, f1=f1, accuracy=div(tp + tn, len(y)))


def auc_metrics(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    """Threshold-free discrimination metrics.

    Args:
        y (np.ndarray): Binary labels.
        p (np.ndarray): Scores or probabilities.

    Returns:
        Dict[str, float]: ``auroc`` and ``auprc`` (NaN if one class only).
    """
    if len(np.unique(y)) < 2:
        return dict(auroc=float("nan"), auprc=float("nan"))
    return dict(auroc=float(roc_auc_score(y, p)), auprc=float(average_precision_score(y, p)))


def threshold_for_sensitivity(y: np.ndarray, p: np.ndarray, target: float) -> float:
    """Highest threshold whose sensitivity is at least ``target``.

    Args:
        y (np.ndarray): Labels (validation set: thresholds are never tuned on test).
        p (np.ndarray): Probabilities.
        target (float): Required sensitivity (e.g. 0.95).

    Returns:
        float: Threshold.
    """
    pos = np.sort(p[y == 1])
    k = int(np.floor((1.0 - target) * len(pos)))
    return float(pos[min(k, len(pos) - 1)]) if len(pos) else 0.5


def threshold_f1(y: np.ndarray, p: np.ndarray, grid: Optional[Iterable[float]] = None) -> float:
    """Threshold maximising F1 (the W2 selection rule).

    Args:
        y (np.ndarray): Validation labels.
        p (np.ndarray): Validation probabilities.
        grid (Optional[Iterable[float]]): Candidate thresholds (quantiles if None).

    Returns:
        float: Best threshold.
    """
    grid = np.unique(np.quantile(p, np.linspace(0.80, 0.9995, 300))) if grid is None else grid
    best, thr = -1.0, 0.5
    for t in grid:
        f = confusion_at(y, p, t)["f1"]
        if np.isfinite(f) and f > best:
            best, thr = f, float(t)
    return thr


def threshold_sweep(y: np.ndarray, p: np.ndarray, thresholds: Iterable[float]) -> List[Dict]:
    """Sensitivity / specificity / PPV / NPV over a list of thresholds.

    Args:
        y (np.ndarray): Labels.
        p (np.ndarray): Probabilities.
        thresholds (Iterable[float]): Thresholds to evaluate.

    Returns:
        List[Dict]: One ``confusion_at`` dictionary per threshold.
    """
    return [confusion_at(y, p, t) for t in thresholds]


# --------------------------------------------------------------------------- #
# Event-level metrics
# --------------------------------------------------------------------------- #
def event_metrics(p: np.ndarray, episode: np.ndarray, t_idx: np.ndarray, fell: Dict[int, bool],
                  n_steps: Dict[int, int], thr: float) -> Dict[str, float]:
    """Fall-level sensitivity, lead time and false alarms per hour.

    Args:
        p (np.ndarray): Probabilities of the evaluated rows (stride 1, sorted by
            episode and time).
        episode (np.ndarray): Episode id per row.
        t_idx (np.ndarray): Step index per row.
        fell (Dict[int, bool]): Whether each episode ends with a fall.
        n_steps (Dict[int, int]): Length (steps) of each episode; for falls,
            the fall happens at step ``n_steps``.
        thr (float): Alarm threshold.

    Returns:
        Dict[str, float]: n_falls, fall_sensitivity, useful_sensitivity,
        median / IQR lead time (s), false alarms per hour, safe hours.
    """
    alarm = p >= thr
    leads, detected, useful = [], 0, 0
    fa, safe_steps, n_falls = 0, 0, 0
    bounds = np.flatnonzero(np.diff(episode)) + 1
    for s, e in zip(np.r_[0, bounds], np.r_[bounds, len(episode)]):
        ep = int(episode[s])
        a, t = alarm[s:e], t_idx[s:e]
        is_fall = bool(fell.get(ep, False))
        t_fall = int(n_steps.get(ep, t[-1] + 1))
        pre = (t >= t_fall - PRE_FALL_STEPS) if is_fall else np.zeros_like(a)
        # ---- false alarms: rising edges outside the pre-fall window ----------
        onset = a & ~np.r_[False, a[:-1]]
        fa += int(np.sum(onset & ~pre))
        safe_steps += int(np.sum(~pre))
        if is_fall:
            n_falls += 1
            hits = np.flatnonzero(a & pre)
            if hits.size:
                detected += 1
                lead = (t_fall - t[hits[0]]) * STEP_S
                leads.append(lead)
                useful += lead >= USEFUL_LEAD_S
    hours = safe_steps * STEP_S / 3600.0
    q = np.percentile(leads, [25, 50, 75]) if leads else [np.nan] * 3
    return dict(n_falls=n_falls, fall_sensitivity=detected / max(n_falls, 1),
                useful_sensitivity=useful / max(n_falls, 1), lead_median_s=float(q[1]),
                lead_q1_s=float(q[0]), lead_q3_s=float(q[2]),
                false_alarms_per_hour=fa / max(hours, 1e-9), safe_hours=hours)


# --------------------------------------------------------------------------- #
# Calibration and decision curves
# --------------------------------------------------------------------------- #
def calibration(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> Dict:
    """Expected calibration error, Brier score and reliability-diagram bins.

    Args:
        y (np.ndarray): Labels.
        p (np.ndarray): Probabilities.
        n_bins (int): Equal-width bins on [0, 1].

    Returns:
        Dict: ``ece``, ``brier`` and per-bin ``mean_p`` / ``frac_pos`` / ``count``.
    """
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)
    ece, mp, fp, cnt = 0.0, [], [], []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
            mp.append(float(p[m].mean()))
            fp.append(float(y[m].mean()))
            cnt.append(int(m.sum()))
    return dict(ece=float(ece), brier=float(np.mean((p - y) ** 2)), mean_p=mp, frac_pos=fp, count=cnt)


def net_benefit(y: np.ndarray, p: np.ndarray, thresholds: Iterable[float]) -> Dict[str, list]:
    """Decision-curve analysis (Vickers & Elkin, 2006).

    Args:
        y (np.ndarray): Labels.
        p (np.ndarray): Probabilities.
        thresholds (Iterable[float]): Threshold probabilities p_t.

    Returns:
        Dict[str, list]: ``threshold``, ``model``, ``treat_all`` net benefits
        ("treat none" is 0 by definition).
    """
    n, prev = len(y), float(np.mean(y))
    out = dict(threshold=[], model=[], treat_all=[])
    for t in thresholds:
        tp = np.sum((p >= t) & (y == 1)) / n
        fp = np.sum((p >= t) & (y == 0)) / n
        w = t / (1 - t)
        out["threshold"].append(float(t))
        out["model"].append(float(tp - fp * w))
        out["treat_all"].append(float(prev - (1 - prev) * w))
    return out


# --------------------------------------------------------------------------- #
# Balance-assistance (controller) metrics
# --------------------------------------------------------------------------- #
def control_summary(res: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Aggregate per-trial outcomes of a controller.

    Args:
        res (Dict[str, np.ndarray]): Concatenated outputs of
            ``medical_preprocessing.run_trials`` (one entry per trial).

    Returns:
        Dict[str, float]: fall rate, falls per 100 perturbations, backward
        share, RMS sway (deg), mean |torque| (N m), assist-on share,
        saturation share and RMS torque rate (N m/s).
    """
    fell = res["fell"].astype(bool)
    return dict(
        trials=int(len(fell)),
        fall_rate=float(fell.mean()),
        falls_per_100_perts=float(100 * fell.sum() / max(res["n_perts"].sum(), 1)),
        backward_share=float(np.mean(res["fall_side"][fell] == -1)) if fell.any() else float("nan"),
        rms_sway_deg=float(np.mean(res["rms_sway_deg"])),
        mean_abs_torque=float(np.mean(res["mean_abs_tau"])),
        assist_on_share=float(np.mean(res["assist_frac"])),
        saturation_share=float(np.mean(res["sat_frac"])),
        rms_torque_rate=float(np.mean(res["rms_jerk"])),
    )


def bootstrap_ci(values: np.ndarray, stat=np.mean, n_boot: int = 1000, seed: int = 0) -> tuple:
    """Percentile bootstrap 95 % confidence interval.

    Args:
        values (np.ndarray): Per-unit values (e.g. one per patient).
        stat: Statistic function.
        n_boot (int): Bootstrap resamples.
        seed (int): Seed.

    Returns:
        tuple: (low, high).
    """
    rng = np.random.RandomState(seed)
    v = np.asarray(values)
    boots = [stat(v[rng.randint(0, len(v), len(v))]) for _ in range(n_boot)]
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
