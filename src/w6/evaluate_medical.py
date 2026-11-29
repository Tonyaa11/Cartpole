"""
evaluate_medical.py - Comprehensive clinical evaluation of every Workshop 6 model.

Machine Learning - Workshop 6 (Medical Domain Adaptation & Clinical Integration)

Inputs: the prediction files ``runs/workshop6/preds/<run>.npz`` written by
``transfer.py`` (validation and test probabilities of every run) and the
checkpoints in ``checkpoints/workshop6/``.

Protocol
--------
1. Model selection on VALIDATION only: the design (W4 autoencoder pre-training
   vs. training from scratch) with the higher mean validation AUC over the
   three seeds is chosen, then its seed with the highest validation AUC; it is
   copied to ``checkpoints/workshop6/medical_best.pt``.
2. Operating points from validation (``medical_metrics.choose_thresholds``).
3. Test metrics for every run; the selected model also gets 95 % bootstrap
   intervals, a threshold sweep, prevalence-adjusted PPV / NPV, calibration
   (with and without temperature scaling fitted on validation) and a decision
   curve.
4. Hidden-stratification audit: exposure and contrast terciles and four
   clusters of the model's own feature space (k-means fitted on train).
5. Explanations of the selected model (``interpretability.py``): Grad-CAM for
   the whole test set, 15 reviewed cases, occlusion maps, deletion curves and
   the randomisation sanity check.
6. Five concrete failure cases, one per failure mode.

Output: ``runs/workshop6/medical_results.json`` and
``runs/workshop6/explanations/*.npz`` (used by ``make_report_w6.py``).

Usage
-----
    python src/w6/evaluate_medical.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from sklearn.cluster import KMeans
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from w6.interpretability import (border_fraction, deletion_auc, gradcam, occlusion,  # noqa: E402
                                 randomisation_check, select_cases)
from w6.medical_metrics import (OPERATING_POINTS, choose_thresholds, confusion_metrics, ece,  # noqa: E402
                                full_report, net_benefit, ppv_npv_at_prevalence, reliability_curve,
                                threshold_sweep)
from w6.medical_preprocessing import CKPT_DIR, RUNS_DIR, load_medical, quality_strata  # noqa: E402
from w6.models import PneumoCNN  # noqa: E402

PRED_DIR = RUNS_DIR / "preds"
EXPL_DIR = RUNS_DIR / "explanations"
SEEDS = (42, 7, 99)

# Published PneumoniaMNIST benchmarks (Yang et al., 2023, Sci. Data 10:41, Table 3;
# same 624 test images) and the original study on the full-resolution images.
PUBLISHED = [
    {"method": "ResNet-18 (28 px)", "auc": 0.944, "acc": 0.854, "source": "MedMNIST v2"},
    {"method": "ResNet-18 (224 px)", "auc": 0.956, "acc": 0.864, "source": "MedMNIST v2"},
    {"method": "ResNet-50 (28 px)", "auc": 0.948, "acc": 0.854, "source": "MedMNIST v2"},
    {"method": "ResNet-50 (224 px)", "auc": 0.962, "acc": 0.884, "source": "MedMNIST v2"},
    {"method": "auto-sklearn", "auc": 0.942, "acc": 0.855, "source": "MedMNIST v2"},
    {"method": "AutoKeras", "auc": 0.947, "acc": 0.878, "source": "MedMNIST v2"},
    {"method": "Google AutoML Vision", "auc": 0.991, "acc": 0.946, "source": "MedMNIST v2"},
    {"method": "InceptionV3, ImageNet transfer (full res.)", "auc": None, "acc": 0.928, "source": "Kermany et al. 2018"},
]


def load_runs() -> dict:
    """Every prediction file with its metadata."""
    runs = {}
    for f in sorted(PRED_DIR.glob("*.npz")):
        d = np.load(f)
        runs[f.stem] = {"meta": json.loads(f.with_suffix(".json").read_text()),
                        **{k: d[k] for k in d.files}}
    return runs


def summarise(r: dict) -> dict:
    """Test metrics of one run at the four validation-chosen operating points."""
    thr = choose_thresholds(r["y_val"], r["p_val"])
    yt, pt = r["y_test"], r["p_test"]
    out = {"val_auc": float(roc_auc_score(r["y_val"], r["p_val"])), "test_auc": float(roc_auc_score(yt, pt)),
           "test_pr_auc": float(average_precision_score(yt, pt)), "ece": ece(yt, pt),
           "brier": float(np.mean((pt - yt) ** 2)), "thresholds": thr}
    for k in OPERATING_POINTS:
        out[k] = confusion_metrics(yt, pt, thr[k])
    return out


def temperature_scale(p_val: np.ndarray, y_val: np.ndarray, p_test: np.ndarray):
    """Temperature scaling (Guo et al., 2017) fitted on validation.

    Returns:
        Tuple[float, np.ndarray]: temperature and recalibrated test probabilities.
    """
    logit = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / np.clip(1 - p, 1e-7, 1))  # noqa: E731
    zv, zt = logit(p_val), logit(p_test)
    nll = lambda T: -np.mean(y_val * np.log(1 / (1 + np.exp(-zv / T)) + 1e-12)  # noqa: E731
                             + (1 - y_val) * np.log(1 - 1 / (1 + np.exp(-zv / T)) + 1e-12))
    T = float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)
    return T, 1 / (1 + np.exp(-zt / T))


def group_stats(runs: dict, prefix: str) -> dict:
    """Mean / std over the three seeds of a design (e.g. ``cnn_ae_r64``)."""
    rs = [summarise(runs[f"{prefix}_s{s}"]) for s in SEEDS if f"{prefix}_s{s}" in runs]
    if not rs:
        return {}
    keys = {"val_auc": lambda r: r["val_auc"], "test_auc": lambda r: r["test_auc"],
            "test_pr_auc": lambda r: r["test_pr_auc"], "ece": lambda r: r["ece"],
            "sens_youden": lambda r: r["youden"]["sensitivity"], "spec_youden": lambda r: r["youden"]["specificity"],
            "sens_screen": lambda r: r["screening"]["sensitivity"], "spec_screen": lambda r: r["screening"]["specificity"],
            "acc_default": lambda r: r["default"]["accuracy"]}
    return {"n_seeds": len(rs), **{f"{k}_mean": float(np.mean([f(r) for r in rs])) for k, f in keys.items()},
            **{f"{k}_std": float(np.std([f(r) for r in rs])) for k, f in keys.items()}}


def load_model(name: str) -> PneumoCNN:
    """Load a PneumoCNN checkpoint in eval mode."""
    m = PneumoCNN()
    m.load_state_dict(torch.load(CKPT_DIR / f"{name}.pt", map_location="cpu", weights_only=False)["model_state"])
    return m.eval()


@torch.no_grad()
def features(model: PneumoCNN, X: torch.Tensor) -> np.ndarray:
    """Pooled 128-D features (for the latent strata)."""
    return np.concatenate([model.features(X[i:i + 256]).numpy() for i in range(0, len(X), 256)])


def strata_metrics(y, p, thr, groups: np.ndarray, names) -> list:
    """AUC, sensitivity and specificity inside each stratum."""
    out = []
    for g, name in enumerate(names):
        m = groups == g
        if m.sum() < 10:
            continue
        cm = confusion_metrics(y[m], p[m], thr)
        auc = float(roc_auc_score(y[m], p[m])) if 0 < y[m].mean() < 1 else float("nan")
        out.append({"stratum": name, "n": int(m.sum()), "prevalence": float(y[m].mean()), "auc": auc,
                    "sensitivity": cm["sensitivity"], "specificity": cm["specificity"],
                    "ppv": cm["ppv"], "npv": cm["npv"]})
    return out


def failure_cases(y, p, thr, border, strata, cams_ok) -> list:
    """One concrete test case per failure mode (deterministic rules)."""
    err = np.flatnonzero((p >= thr) != (y == 1))
    used, out = set(), []

    def take(mode, desc, cand, key):
        cand = [i for i in cand if i not in used]
        if cand:
            i = int(max(cand, key=key))
            used.add(i)
            out.append({"mode": mode, "description": desc, "index": i, "label": int(y[i]), "prob": float(p[i]),
                        "border_fraction": float(border[i]), "exposure_tercile": int(strata["exposure"][i]),
                        "contrast_tercile": int(strata["contrast"][i])})
    fn = [i for i in err if y[i] == 1]
    fp = [i for i in err if y[i] == 0]
    take("confident miss", "pneumonia called normal with high confidence", fn, lambda i: -p[i])
    take("confident false alarm", "normal radiograph called pneumonia with high confidence", fp, lambda i: p[i])
    take("non-anatomical attention", "error whose Grad-CAM mass lies mostly outside the thorax (border band)",
         list(err), lambda i: border[i])
    take("acquisition quality", "error on a low-contrast radiograph (lowest contrast tercile)",
         [i for i in err if strata["contrast"][i] == 0], lambda i: abs(p[i] - thr))
    take("borderline decision", "error closest to the decision threshold (uncertain case)", list(err),
         lambda i: -abs(p[i] - thr))
    return out


def local_recalibration(y: np.ndarray, p: np.ndarray, reps: int = 100, seed: int = 0) -> dict:
    """Simulated LOCAL re-validation at the deployment site.

    The validation split comes from the same pool as the training images, while
    the test split was collected separately; thresholds and temperature chosen
    on validation may therefore not hold on test. Here the test set plays the
    role of a new site: it is split in two stratified halves, the operating
    points and the temperature are chosen on one half (the "local calibration
    set") and evaluated on the other, in both directions and over ``reps``
    random splits.

    Args:
        y (np.ndarray): Test labels.
        p (np.ndarray): Test probabilities.
        reps (int): Random splits.
        seed (int): Seed of the splits.

    Returns:
        dict: Mean and 95 % range of the metrics on the held-out halves, per
        operating point, and the ECE before / after local temperature scaling.
    """
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rec = {op: [] for op in ("youden", "screening", "confirmatory")}
    ece_b, ece_a, temps = [], [], []
    for _ in range(reps):
        a = np.r_[rng.choice(pos, len(pos) // 2, replace=False), rng.choice(neg, len(neg) // 2, replace=False)]
        b = np.setdiff1d(np.arange(len(y)), a)
        for cal, ev in ((a, b), (b, a)):
            thr = choose_thresholds(y[cal], p[cal])
            for op in rec:
                rec[op].append(confusion_metrics(y[ev], p[ev], thr[op]))
            T, p_ev = temperature_scale(p[cal], y[cal], p[ev])
            temps.append(T)
            ece_b.append(ece(y[ev], p[ev]))
            ece_a.append(ece(y[ev], p_ev))
    summ = lambda v: {"mean": float(np.mean(v)), "lo": float(np.percentile(v, 2.5)),  # noqa: E731
                      "hi": float(np.percentile(v, 97.5))}
    out = {op: {k: summ([m[k] for m in ms]) for k in ("threshold", "sensitivity", "specificity", "ppv", "npv",
                                                          "accuracy")} for op, ms in rec.items()}
    out.update({"ece_before": summ(ece_b), "ece_after": summ(ece_a), "temperature": summ(temps), "reps": reps})
    return out


@torch.no_grad()
def gan_quality(model: PneumoCNN, data, thr: float, n: int = 600) -> dict:
    """How realistic are the synthetic normal X-rays of ``transfer.py --step gan``?

    * Frechet distance in the selected classifier's 128-D feature space (FID
      analogue, as in Workshop 5) between synthetic normals and the real
      normal TEST images, next to the real-train vs real-test floor;
    * share of synthetic images the classifier calls normal (a usable
      synthetic normal should look normal to the model);
    * mean intensity and contrast of the synthetic images versus real normals.

    Args:
        model (PneumoCNN): Selected classifier.
        data (MedicalData): 64 px data.
        thr (float): Youden threshold of the selected model.
        n (int): Synthetic images drawn.

    Returns:
        dict: Quality summary.
    """
    from w5.w5_common import frechet_distance
    from w6.transfer import synthetic_normals
    syn = synthetic_normals(data, n)
    real_te = data.X["test"][data.y["test"] == 0]
    real_tr = data.X["train"][data.y["train"] == 0][:n]
    f_syn, f_te, f_tr = features(model, syn), features(model, real_te), features(model, real_tr)
    p_syn = torch.cat([torch.sigmoid(model(syn[i:i + 256])) for i in range(0, len(syn), 256)]).numpy()
    disp = lambda x: (x * data.std + data.mean).clamp(0, 1).numpy()  # noqa: E731
    return {"n": int(n), "fd_synthetic_vs_test_normal": frechet_distance(f_syn, f_te),
            "fd_train_vs_test_normal": frechet_distance(f_tr, f_te),
            "share_called_normal": float(np.mean(p_syn < thr)), "mean_p_pneumonia": float(p_syn.mean()),
            "share_below_half": float(np.mean(p_syn < 0.5)), "median_p_pneumonia": float(np.median(p_syn)),
            "intensity_mean_syn": float(disp(syn).mean()), "intensity_mean_real": float(disp(real_tr).mean()),
            "contrast_syn": float(disp(syn).reshape(n, -1).std(1).mean()),
            "contrast_real": float(disp(real_tr).reshape(len(real_tr), -1).std(1).mean())}


def main() -> None:
    """Run the full evaluation and save ``medical_results.json``."""
    torch.set_num_threads(2)
    runs = load_runs()
    print(f"{len(runs)} prediction files")
    results = {"runs": {k: {"meta": v["meta"], **summarise(v)} for k, v in runs.items()}}

    # ---- 1. selection (validation only) ------------------------------------
    designs = {d: group_stats(runs, d) for d in ("cnn_ae_r64", "cnn_scratch_r64")}
    results["designs"] = designs
    best_design = max((d for d in designs if designs[d]), key=lambda d: designs[d]["val_auc_mean"])
    cands = [f"{best_design}_s{s}" for s in SEEDS if f"{best_design}_s{s}" in runs]
    selected = max(cands, key=lambda k: results["runs"][k]["val_auc"])
    shutil.copyfile(CKPT_DIR / f"{selected}.pt", CKPT_DIR / "medical_best.pt")
    results["selected"] = {"run": selected, "design": best_design}
    print(f"selected design {best_design} -> {selected} (val AUC {results['runs'][selected]['val_auc']:.4f})")

    # ---- 2-3. clinical report of the selected model -------------------------
    r = runs[selected]
    yv, pv, yt, pt = r["y_val"], r["p_val"], r["y_test"].astype(int), r["p_test"]
    thr = choose_thresholds(yv, pv)
    rep = full_report(yt, pt, thr)
    T, pt_cal = temperature_scale(pv, yv, pt)
    mp, fr, cnt = reliability_curve(yt, pt)
    mpc, frc, cntc = reliability_curve(yt, pt_cal)
    grid = np.linspace(0.05, 0.95, 91)
    prev = [0.05, 0.10, 0.20, 0.30, 0.50, float(yt.mean()), 0.742]
    results["selected"].update({
        "thresholds": thr, "report": rep, "sweep": threshold_sweep(yt, pt),
        "temperature": T, "ece_calibrated": ece(yt, pt_cal), "brier_calibrated": float(np.mean((pt_cal - yt) ** 2)),
        "local": local_recalibration(yt, pt),
        "reliability": {"mean_p": mp.tolist(), "freq": fr.tolist(), "n": cnt.tolist(),
                        "mean_p_cal": mpc.tolist(), "freq_cal": frc.tolist(), "n_cal": cntc.tolist()},
        "decision_curve": {"pt": grid.tolist(), "model": net_benefit(yt, pt, grid).tolist(),
                           "treat_all": net_benefit(yt, np.ones_like(pt), grid).tolist()},
        "prevalence": {op: [{"prevalence": q, **ppv_npv_at_prevalence(rep[op]["sensitivity"],
                                                                      rep[op]["specificity"], q)} for q in prev]
                       for op in ("youden", "screening", "confirmatory")},
    })

    # ---- 4. hidden stratification ------------------------------------------
    data = load_medical(64)
    strata = quality_strata(data.raw["train"], data.raw["test"])
    model = load_model(selected)
    km = KMeans(n_clusters=4, n_init=10, random_state=0).fit(features(model, data.X["train"]))
    clusters = km.predict(features(model, data.X["test"]))
    terc = ["low", "medium", "high"]
    results["subgroups"] = {
        "exposure": strata_metrics(yt, pt, thr["youden"], strata["exposure"], [f"exposure {t}" for t in terc]),
        "contrast": strata_metrics(yt, pt, thr["youden"], strata["contrast"], [f"contrast {t}" for t in terc]),
        "latent": strata_metrics(yt, pt, thr["youden"], clusters, [f"cluster {c}" for c in range(4)]),
        "train_cluster_prevalence": [float(data.y["train"][km.labels_ == c].float().mean()) for c in range(4)],
    }

    # ---- 5. explanations ----------------------------------------------------
    Xt = data.X["test"]
    cams = gradcam(model, Xt)
    border = border_fraction(cams)
    cases = select_cases(yt, pt, thr["youden"])
    ci = np.array([c["index"] for c in cases])
    occ = occlusion(model, Xt[ci])
    rng = np.random.default_rng(0)
    sub = np.sort(rng.choice(len(Xt), 200, replace=False))
    dele = deletion_auc(model, Xt[sub], cams[sub])
    dele_cases = deletion_auc(model, Xt[ci], occ)
    rand_corr = randomisation_check(model, Xt[sub])
    agree = [float(np.corrcoef(cams[i].ravel(), occ[k].ravel())[0, 1]) for k, i in enumerate(ci)]
    for k, c in enumerate(cases):
        c.update({"border_fraction": float(border[c["index"]]), "gradcam_occlusion_corr": agree[k]})
    pred = pt >= thr["youden"]
    results["explanations"] = {
        "cases": cases,
        "border_fraction_mean": {o: float(border[m].mean()) for o, m in
                                 (("TP", pred & (yt == 1)), ("TN", ~pred & (yt == 0)),
                                  ("FP", pred & (yt == 0)), ("FN", ~pred & (yt == 1))) if m.any()},
        "border_fraction_all": float(border.mean()),
        "border_band": 0.12, "border_area_share": float(1 - (1 - 2 * 0.12) ** 2),
        "deletion_auc_gradcam": float(dele["saliency_auc"].mean()),
        "deletion_auc_random": float(dele["random_auc"].mean()),
        "deletion_gradcam_better_share": float(np.mean(dele["saliency_auc"] < dele["random_auc"])),
        "deletion_curve_gradcam": dele["saliency_curve"].tolist(),
        "deletion_curve_random": dele["random_curve"].tolist(),
        "deletion_auc_occlusion_cases": float(dele_cases["saliency_auc"].mean()),
        "deletion_auc_random_cases": float(dele_cases["random_auc"].mean()),
        "randomisation_spearman_mean": float(np.nanmean(rand_corr)),
        "randomisation_spearman": [float(v) for v in rand_corr],
        "gradcam_occlusion_corr_mean": float(np.mean(agree)),
    }
    EXPL_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(EXPL_DIR / "selected_model.npz", cams=cams.astype(np.float16), occlusion_cases=occ,
                        case_index=ci, border=border, p_test=pt, y_test=yt, clusters=clusters,
                        exposure=strata["exposure"], contrast=strata["contrast"])

    # ---- 6. failure modes ---------------------------------------------------
    results["failures"] = failure_cases(yt, pt, thr["youden"], border, strata, cams)

    # ---- 7. quality of the W5-style synthetic normal X-rays ------------------
    if (CKPT_DIR / "xray_wgan_normal.pt").exists():
        results["gan"] = gan_quality(model, data, thr["youden"])
    results["published"] = PUBLISHED
    (RUNS_DIR / "medical_results.json").write_text(json.dumps(results, indent=2))

    t = rep["threshold_free"]
    print(f"test AUC {t['auc']:.4f} [{t['auc_ci'][0]:.3f}, {t['auc_ci'][1]:.3f}] | ECE {t['ece']:.3f} "
          f"-> {results['selected']['ece_calibrated']:.3f} after T = {T:.2f}")
    for op in OPERATING_POINTS:
        m = rep[op]
        print(f"  {op:12s} thr {m['threshold']:.3f} | sens {m['sensitivity']:.3f} spec {m['specificity']:.3f} "
              f"PPV {m['ppv']:.3f} NPV {m['npv']:.3f}")
    e = results["explanations"]
    print(f"Grad-CAM deletion AUC {e['deletion_auc_gradcam']:.3f} vs random {e['deletion_auc_random']:.3f} | "
          f"randomisation rho {e['randomisation_spearman_mean']:.3f} | border share {e['border_fraction_all']:.3f} "
          f"(area {e['border_area_share']:.3f})")
    print(f"saved {RUNS_DIR / 'medical_results.json'}")


if __name__ == "__main__":
    main()
