"""
evaluate_medical.py - Comprehensive clinical evaluation of the W6 medical robotics models.

Machine Learning - Workshop 6 (Medical Robotics Control Adaptation, Team 5)

What is evaluated (TEST cohort only, 100 virtual patients never used for
training, model selection or threshold choice)
--------------------------------------------------------------------------
1. Fall-warning models (``runs/workshop6/preds``): AUROC / AUPRC; sensitivity,
   specificity, PPV, NPV and F1 at two validation-chosen operating points (F1
   optimum and "safety-first" sensitivity >= 0.90); event-level fall
   sensitivity, useful warnings (>= 200 ms), lead time and false alarms per
   hour; calibration (ECE, Brier); threshold sweep and decision curve of the
   main model; patient-level bootstrap confidence intervals.
2. Fairness: the same metrics per subgroup (sex, age group, impairment, sensor
   grade, body-mass tertile).
3. Balance-assist controllers: 6 trials per patient with IDENTICAL
   perturbations for every controller (common random numbers). Outcomes:
   fall rate, falls per 100 perturbations, RMS sway, assist torque,
   assist-on time, saturation and torque rate, overall and per subgroup.
   Paired patient-level bootstrap of the difference against the tuned PD.
4. Failure-mode statistics used by the deployment assessment.

Usage
-----
    python src/w6/evaluate_medical.py              # everything
    python src/w6/evaluate_medical.py --part predictors
    python src/w6/evaluate_medical.py --part controllers
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from w1.dataset import ROOT_DIR  # noqa: E402
from w6.balance_env import DIFFICULTY, mass_tertile  # noqa: E402
from w6.medical_metrics import (auc_metrics, calibration, confusion_at, control_summary,  # noqa: E402
                                event_metrics, net_benefit, threshold_sweep)
from w6.medical_preprocessing import (load_cohort, load_split, load_trials, run_trials,  # noqa: E402
                                      usable_rows)

RUNS_DIR = ROOT_DIR / "runs" / "workshop6"
PRED_DIR = RUNS_DIR / "preds"
OUT_JSON = RUNS_DIR / "medical_results.json"
MAIN = "lstm_finetune_s42"
SUBGROUPS = ("sex", "age_group", "impairment", "device", "mass_group")
CONTROLLERS = ["none", "gravity", "pd", "dqn2_zeroshot", "dqn2_finetune_s42", "dqn2_scratch_s42",
               "dqn5_finetune_s42", "dqn5_finetune_s7", "dqn5_finetune_s99",
               "dqn5_scratch_s42", "dqn5_scratch_s7", "dqn5_scratch_s99", "dqn5_frozen1_s42",
               "ppo_scratch_s42", "ppo_scratch_s7", "ppo_scratch_s99", "risk_gated_pd"]
TEST_TRIALS = 6


def clean(o):
    """Make an object JSON-serialisable (NumPy scalars / NaN -> None)."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    return o


def cohort_with_groups() -> pd.DataFrame:
    """Cohort table plus the body-mass tertile (edges from the TRAIN cohort)."""
    coh = load_cohort()
    edges = tuple(np.quantile(coh.loc[coh.split == "train", "mass"], [1 / 3, 2 / 3]))
    coh["mass_group"] = mass_tertile(coh, edges)
    return coh


# --------------------------------------------------------------------------- #
# 1-2. Fall-warning models
# --------------------------------------------------------------------------- #
def load_preds() -> Dict[str, dict]:
    """All stored predictions with their metadata."""
    out = {}
    for f in sorted(PRED_DIR.glob("*.npz")):
        d = np.load(f)
        out[f.stem] = dict(p_val=d["p_val"], p_test=d["p_test"],
                           meta=json.loads(f.with_suffix(".json").read_text()))
    return out


def evaluate_predictors() -> dict:
    """Test-set clinical metrics of every fall-warning model.

    Returns:
        dict: Per model metrics, main-model sweeps, subgroup table, seeds summary.
    """
    test = load_split("test")
    rows = usable_rows(test)
    y = test["label"][rows]
    ep, t_idx, pid = test["episode"][rows], test["t_idx"][rows], test["pid"][rows]
    tri = load_trials()
    tri = tri[tri.split == "test"]
    fell = dict(zip(tri.episode, tri.fell))
    n_steps = dict(zip(tri.episode, tri.n_steps))
    coh = cohort_with_groups().set_index("pid")
    P = load_preds()
    res: Dict[str, dict] = {}
    for name, d in P.items():
        p, meta = d["p_test"], d["meta"]
        r = dict(meta=meta, **auc_metrics(y, p))
        for op in ("thr_f1", "thr_sens90"):
            thr = meta[op]
            r[op] = confusion_at(y, p, thr)
            r[op].update(event_metrics(p, ep, t_idx, fell, n_steps, thr))
        if name.startswith("lstm") or name.startswith("w1_"):
            cal = calibration(y, p)
            r["ece"], r["brier"] = cal["ece"], cal["brier"]
        res[name] = r
        print(f"  {name:32s} AUROC {r['auroc']:.4f} AUPRC {r['auprc']:.4f} "
              f"sens {r['thr_f1']['sensitivity']:.3f} spec {r['thr_f1']['specificity']:.4f} "
              f"PPV {r['thr_f1']['ppv']:.3f} | falls warned {r['thr_f1']['fall_sensitivity']:.3f} "
              f"lead {r['thr_f1']['lead_median_s']:.2f}s FA/h {r['thr_f1']['false_alarms_per_hour']:.1f}")

    # ---- seeds summary --------------------------------------------------------
    seeds = {}
    for fam in ("lstm_finetune", "lstm_scratch"):
        names = [n for n in res if n.startswith(fam + "_s")]
        if names:
            seeds[fam] = {k: (float(np.mean([res[n][k] for n in names])), float(np.std([res[n][k] for n in names])))
                          for k in ("auroc", "auprc")}
            for k in ("sensitivity", "specificity", "ppv", "fall_sensitivity", "useful_sensitivity",
                      "lead_median_s", "false_alarms_per_hour"):
                v = [res[n]["thr_f1"][k] for n in names]
                seeds[fam][k] = (float(np.mean(v)), float(np.std(v)))
            seeds[fam]["runs"] = names

    # ---- main model: sweeps, calibration, decision curve, bootstrap -----------
    main = {}
    if MAIN in P:
        p = P[MAIN]["p_test"]
        thr_grid = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]
        sweep = threshold_sweep(y, p, thr_grid)
        for s in sweep:
            s.update(event_metrics(p, ep, t_idx, fell, n_steps, s["threshold"]))
        main["sweep"] = sweep
        main["calibration"] = calibration(y, p)
        main["decision_curve"] = net_benefit(y, p, np.linspace(0.01, 0.6, 30))
        # decision curve of the recalibrated (Platt on validation) probabilities
        from sklearn.linear_model import LogisticRegression
        pv, yv = P[MAIN]["p_val"], load_split("val")["label"][usable_rows(load_split("val"))]
        lg = lambda q: np.log(np.clip(q, 1e-6, 1 - 1e-6) / (1 - np.clip(q, 1e-6, 1 - 1e-6)))  # noqa: E731
        platt = LogisticRegression().fit(lg(pv)[:, None], yv)
        pc = platt.predict_proba(lg(p)[:, None])[:, 1]
        main["calibration_platt"] = calibration(y, pc)
        main["decision_curve_platt"] = net_benefit(y, pc, np.linspace(0.01, 0.6, 30))
        # patient-level bootstrap of AUPRC / sensitivity for key models
        rng = np.random.RandomState(0)
        pids = np.unique(pid)
        idx_by_pid = {q: np.flatnonzero(pid == q) for q in pids}
        boot = {}
        for name in [MAIN, "lstm_scratch_s42", "lstm_zeroshot", "w1_rf_retrained", "heur_xcom"]:
            if name not in P:
                continue
            vals = []
            for _ in range(200):
                sel = np.concatenate([idx_by_pid[q] for q in rng.choice(pids, len(pids))])
                vals.append(auc_metrics(y[sel], P[name]["p_test"][sel])["auprc"])
            boot[name] = (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))
        main["bootstrap_auprc"] = boot

    # ---- subgroups (main model at its F1 threshold) ---------------------------
    sub: List[dict] = []
    if MAIN in P:
        p, thr = P[MAIN]["p_test"], P[MAIN]["meta"]["thr_f1"]
        for g in SUBGROUPS:
            vals = coh.loc[pid, g].to_numpy()
            for level in sorted(np.unique(vals)):
                m = vals == level
                e = event_metrics(p[m], ep[m], t_idx[m], fell, n_steps, thr)
                c = confusion_at(y[m], p[m], thr)
                sub.append(dict(group=g, level=str(level), patients=int(len(np.unique(pid[m]))),
                                prevalence=float(y[m].mean()), **auc_metrics(y[m], p[m]),
                                sensitivity=c["sensitivity"], specificity=c["specificity"], ppv=c["ppv"],
                                npv=c["npv"], fall_sensitivity=e["fall_sensitivity"],
                                useful_sensitivity=e["useful_sensitivity"], lead_median_s=e["lead_median_s"],
                                false_alarms_per_hour=e["false_alarms_per_hour"], n_falls=e["n_falls"]))

    # ---- failure-mode statistics of the main model ----------------------------
    fm = {}
    if MAIN in P:
        p, thr = P[MAIN]["p_test"], P[MAIN]["meta"]["thr_f1"]
        alarm = p >= thr
        miss = test["missing"][rows]
        neg = y == 0
        fm["fp_rate_dropout"] = float(alarm[neg & (miss > 0)].mean())
        fm["fp_rate_clean"] = float(alarm[neg & (miss == 0)].mean())
        side = dict(zip(tri.episode, tri.fall_side))
        diffs = dict(zip(tri.episode, tri.difficulty))
        per_fall = []
        for e_id in np.unique(ep[y == 1]):
            m = ep == e_id
            em = event_metrics(p[m], ep[m], t_idx[m], fell, n_steps, thr)
            per_fall.append(dict(episode=int(e_id), side=int(side[e_id]), difficulty=diffs[e_id],
                                 warned=em["fall_sensitivity"] > 0, lead=em["lead_median_s"],
                                 pid=int(e_id // 100)))
        pf = pd.DataFrame(per_fall)
        for s, lab in ((1, "forward"), (-1, "backward")):
            q = pf[pf.side == s]
            fm[f"{lab}_falls"] = int(len(q))
            fm[f"{lab}_warned"] = float(q.warned.mean()) if len(q) else None
            fm[f"{lab}_lead_median"] = float(q.lead.median()) if len(q) else None
        for dlev in DIFFICULTY:
            q = pf[pf.difficulty == dlev]
            fm[f"lead_median_{dlev}"] = float(q.lead.median()) if len(q) else None
        fm["missed_examples"] = pf[~pf.warned].head(5).to_dict("records")
        fm["short_lead_share"] = float(np.mean(pf.lead.fillna(0) < 0.2))
        pf.to_csv(RUNS_DIR / "per_fall_main.csv", index=False)
        # action-channel shortcut: risk when the assist torque is saturated
        cmd = np.abs(test["cmd"][rows])
        fm["alarm_rate_high_assist_safe"] = float(alarm[neg & (cmd > 20)].mean()) if np.any(neg & (cmd > 20)) else None
        fm["alarm_rate_low_assist_safe"] = float(alarm[neg & (cmd <= 20)].mean())
    return dict(models=res, seeds=seeds, main=main, subgroups=sub, failure_modes=fm)


# --------------------------------------------------------------------------- #
# 3. Controllers
# --------------------------------------------------------------------------- #
def evaluate_controllers() -> dict:
    """Closed-loop evaluation of every available controller on the test cohort.

    Returns:
        dict: Summary per controller, per-subgroup fall rates, paired
        differences vs PD and example trajectories.
    """
    from w6.controllers import CKPT_DIR, load_controller
    coh = cohort_with_groups()
    test = coh[coh.split == "test"].reset_index(drop=True)
    out, per_patient = {}, {}
    for name in CONTROLLERS:
        if (name.startswith(("dqn2_f", "dqn2_s", "dqn5", "ppo"))
                and not (CKPT_DIR / f"ctrl_{name}.pt").exists()):
            continue
        t0 = time.time()
        parts = []
        for tr in range(TEST_TRIALS):
            diff = np.array(list(DIFFICULTY))[(np.arange(len(test)) + tr) % 3]
            ctrl = load_controller(name, test)
            parts.append(run_trials(test, ctrl, seed=50_000 + tr, difficulty=diff, record=False))
        res = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        s = control_summary(res)
        fell = res["fell"].reshape(TEST_TRIALS, -1)
        per_patient[name] = fell.mean(0)
        groups = {}
        for g in ("sex", "age_group", "impairment", "mass_group", "device"):
            groups[g] = {str(lv): float(fell[:, (test[g] == lv).to_numpy()].mean()) for lv in sorted(test[g].unique())}
        # fall rate per difficulty level
        diff_all = np.concatenate([np.array(list(DIFFICULTY))[(np.arange(len(test)) + tr) % 3]
                                   for tr in range(TEST_TRIALS)])
        s["fall_rate_by_difficulty"] = {d: float(res["fell"][diff_all == d].mean()) for d in DIFFICULTY}
        # torque usage of heavy vs light patients
        mg = np.tile(test["mass_group"].to_numpy(), TEST_TRIALS)
        s["sat_by_mass"] = {lv: float(res["sat_frac"][mg == lv].mean()) for lv in ("light", "medium", "heavy")}
        out[name] = dict(summary=s, subgroups=groups, time_s=time.time() - t0)
        print(f"  {name:22s} falls {s['fall_rate']:.3f} sway {s['rms_sway_deg']:.2f} deg "
              f"|tau| {s['mean_abs_torque']:.1f} on {s['assist_on_share']:.2f} "
              f"rate {s['rms_torque_rate']:.0f} ({time.time() - t0:.0f}s)", flush=True)
    # ---- paired bootstrap vs PD -------------------------------------------------
    rng = np.random.RandomState(0)
    paired = {}
    if "pd" in per_patient:
        n = len(test)
        for name, v in per_patient.items():
            diff = v - per_patient["pd"]
            boots = [diff[rng.randint(0, n, n)].mean() for _ in range(2000)]
            paired[name] = dict(mean=float(diff.mean()), lo=float(np.percentile(boots, 2.5)),
                                hi=float(np.percentile(boots, 97.5)))
    # ---- example trajectories (two test patients) --------------------------------
    ex_ids = [int(test.index[(test.impairment == "delay") & (test.severity > 0.6)][0]),
              int(test.index[(test.impairment == "weakness") & (test.mass_group == "heavy")][0])]
    ex = test.iloc[ex_ids].reset_index(drop=True)
    traj = {}
    for name in ("none", "pd", "dqn2_zeroshot", "dqn5_finetune_s42", "ppo_scratch_s42", "risk_gated_pd"):
        if name not in out:
            continue
        r = run_trials(ex, load_controller(name, ex), seed=50_002, difficulty=np.array(["high", "high"]))
        traj[name] = dict(theta=r["theta"].tolist(), cmd=r["cmd"].tolist(), accel=r["accel"].tolist(),
                          fell=r["fell"].tolist(), n_steps=r["n_steps"].tolist())
    traj["patients"] = ex[["pid", "sex", "age", "impairment", "severity", "mass", "height"]].to_dict("records")
    return dict(controllers=out, paired_vs_pd=paired, trajectories=traj,
                per_patient={k: v.tolist() for k, v in per_patient.items()})


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description="Workshop 6 medical evaluation")
    ap.add_argument("--part", choices=["predictors", "controllers", "all"], default="all")
    args = ap.parse_args()
    R = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    if args.part in ("predictors", "all"):
        R["predictors"] = evaluate_predictors()
    if args.part in ("controllers", "all"):
        R["controllers"] = evaluate_controllers()
    OUT_JSON.write_text(json.dumps(clean(R), indent=1))
    print(f"saved {OUT_JSON}")


if __name__ == "__main__":
    main()
