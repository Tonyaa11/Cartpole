"""
augment_and_retrain.py - Data-augmentation experiment with the Workshop 2 LSTM.

Machine Learning - Workshop 5 (Generative Adversarial Networks)

The Workshop 2 model (2-layer LSTM, 64 hidden units, window 16) is retrained
from scratch on different training sets and evaluated on the SAME real
validation / test windows of ``data/splits.json``:

    real           real training windows only (the Workshop 2 baseline, retrained)
    real+vanilla   + 5,000 windows of the selected vanilla GAN      (brief, condition b)
    real+wgan      + 5,000 windows of the selected WGAN-GP          (brief, condition c)
    real+cwgan     + 5,000 windows of the conditional WGAN-GP       (optional cGAN)
    real+cwgan_danger  + 1,500 "danger" windows of the cWGAN-GP: targeted
                   oversampling of the minority class (it roughly doubles it)

and, as a quality metric of the generators (Train on Synthetic, Test on Real,
Esteban et al., 2017):

    tstr_<model>   20,000 synthetic windows only, no real training data

Fair comparison
---------------
* identical architecture and hyper-parameters as Workshop 2 (taken from the
  Workshop 2 checkpoint and ``src/w2/train_lstm.py``): AdamW lr 1e-3, weight
  decay 1e-4, cosine schedule over 40 epochs, batch 256, gradient clipping 1.0,
  dropout 0.2, early stopping with patience 8 on the validation F1;
* the positive-class weight is recomputed from each training set (as W2 does);
* the decision threshold is the best-F1 threshold on the REAL validation set;
* three training seeds (42, 7, 99) per condition; the synthetic set of a
  condition is drawn once (fixed seed) and shared by the three seeds, so the
  spread across seeds is training noise only.

Outputs: ``runs/workshop5/augmentation_results.json``, one log per run in
``runs/workshop5/augment_logs/`` and the best model of each run in
``checkpoints/workshop5/augment/``.

Usage
-----
    python src/w5/augment_and_retrain.py                  # every condition, 3 seeds
    python src/w5/augment_and_retrain.py --conditions real real+wgan --seeds 42
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from w2.model import build_model  # noqa: E402
from w2.train_lstm import (best_f1_threshold, evaluate_loader, make_loaders,  # noqa: E402
                           positive_weight, set_global_seed, train_one_epoch)
from w5.evaluate_gan import sample  # noqa: E402
from w5.w5_common import (CKPT_DIR, GAN_SEEDS, RUNS_DIR, W2_CKPT, from_gan_space,  # noqa: E402
                          load_json, load_w5_data, save_json, to_w2_space)

# Workshop 2 recipe (src/w2/train_lstm.py defaults, used for model_best.pt)
EPOCHS, PATIENCE, BATCH, LR, WEIGHT_DECAY, GRAD_CLIP = 40, 8, 256, 1e-3, 1e-4, 1.0
N_AUG, N_DANGER, N_TSTR = 5000, 1500, 20000
SYNTH_SEED = 777            # noise seed of the augmentation sets (not the eval seed)

CONDITIONS = {
    #  name                model    n samples  danger_only  keep real data
    "real":              (None,     0,         False,       True),
    "real+vanilla":      ("vanilla", N_AUG,    False,       True),
    "real+wgan":         ("wgan",   N_AUG,     False,       True),
    "real+cwgan":        ("cwgan",  N_AUG,     False,       True),
    "real+cwgan_danger": ("cwgan",  N_DANGER,  True,        True),
    "tstr_vanilla":      ("vanilla", N_TSTR,   False,       False),
    "tstr_wgan":         ("wgan",   N_TSTR,    False,       False),
    "tstr_cwgan":        ("cwgan",  N_TSTR,    False,       False),
}


def synthetic_set(model: str, n: int, danger_only: bool, data) -> tuple:
    """Draw ``n`` windows from the selected generator, in Workshop 2 input space.

    Args:
        model (str): ``vanilla``, ``wgan`` or ``cwgan``.
        n (int): Number of windows.
        danger_only (bool): Ask the conditional generator for "danger" windows only.
        data (W5Data): Data (scaling statistics).

    Returns:
        tuple: (X, lengths, y) ready to be appended to the W2 training partition.
    """
    G = sample(CKPT_DIR / f"gan_{model}_best.pt", n=n, seed=SYNTH_SEED, danger_only=danger_only)
    X, y = from_gan_space(G, data.lo, data.hi)
    return to_w2_space(X, data), np.full(n, 16, dtype=np.int64), y.astype(np.float32)


def metrics(y: np.ndarray, p: np.ndarray, thr: float) -> Dict[str, float]:
    """Test metrics at a fixed threshold (the Workshop 1/2 protocol).

    Args:
        y (np.ndarray): True labels.
        p (np.ndarray): Predicted probabilities.
        thr (float): Threshold chosen on validation.

    Returns:
        Dict[str, float]: F1, precision, recall, ROC-AUC and PR-AUC.
    """
    pred = (p >= thr).astype(int)
    return {"f1": float(f1_score(y, pred, zero_division=0)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p))}


def run(condition: str, seed: int, data, cache: dict) -> dict:
    """Train the Workshop 2 LSTM on one training set with one seed.

    Args:
        condition (str): Key of ``CONDITIONS``.
        seed (int): Training seed.
        data (W5Data): Real partitions and scalers.
        cache (dict): Synthetic sets already drawn (shared by the seeds).

    Returns:
        dict: Validation / test metrics of the best epoch and training details.
    """
    model_name, n, danger_only, keep_real = CONDITIONS[condition]
    X_tr, L_tr, y_tr = data.parts["train"]
    if model_name is not None:
        key = (model_name, n, danger_only)
        if key not in cache:
            cache[key] = synthetic_set(model_name, n, danger_only, data)
        Xs, Ls, ys = cache[key]
        if keep_real:
            X_tr, L_tr, y_tr = (np.concatenate([X_tr, Xs]), np.concatenate([L_tr, Ls]),
                                np.concatenate([y_tr, ys]))
        else:
            X_tr, L_tr, y_tr = Xs, Ls, ys
    parts = {"train": (X_tr.astype(np.float32), L_tr, y_tr.astype(np.float32)),
             "val": data.parts["val"], "test": data.parts["test"]}

    set_global_seed(seed)
    ckpt = torch.load(W2_CKPT, map_location="cpu", weights_only=False)
    model = build_model(ckpt["model_cfg"])                      # same architecture as W2
    loaders = make_loaders(parts, BATCH, seed=seed)
    criterion = nn.BCEWithLogitsLoss(pos_weight=positive_weight(parts["train"][2]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR * 0.01)
    device = torch.device("cpu")

    name = f"{condition}_s{seed}"
    log_dir = RUNS_DIR / "augment_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    (CKPT_DIR / "augment").mkdir(parents=True, exist_ok=True)
    rows, best, wait = [], {"val_f1": -1.0}, 0
    t_start = time.time()
    for epoch in range(1, EPOCHS + 1):
        loss = train_one_epoch(model, loaders["train"], criterion, optimizer, device, GRAD_CLIP)
        scheduler.step()
        yv, pv, _ = evaluate_loader(model, loaders["val"], criterion, device)
        thr = best_f1_threshold(yv, pv)
        f1v = float(f1_score(yv, pv >= thr, zero_division=0))
        rows.append({"epoch": epoch, "train_loss": loss, "val_f1": f1v, "threshold": thr})
        if f1v > best["val_f1"]:
            best = {"val_f1": f1v, "epoch": epoch, "threshold": thr,
                    "val_roc_auc": float(roc_auc_score(yv, pv))}
            torch.save({"model_state": model.state_dict(), "model_cfg": ckpt["model_cfg"],
                        "threshold": thr, "condition": condition, "seed": seed, "epoch": epoch},
                       CKPT_DIR / "augment" / f"{name}.pt")
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    with open(log_dir / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # test with the best epoch and its validation threshold
    state = torch.load(CKPT_DIR / "augment" / f"{name}.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_state"])
    yt, pt, _ = evaluate_loader(model, loaders["test"], criterion, device)
    out = {"condition": condition, "seed": seed, "best_epoch": best["epoch"],
           "epochs_run": len(rows), "threshold": best["threshold"], "val_f1": best["val_f1"],
           "val_roc_auc": best["val_roc_auc"], "test": metrics(yt, pt, best["threshold"]),
           "n_train": int(len(y_tr)), "n_synthetic": int(n),
           "train_positive_share": float(y_tr.mean()), "train_time_s": time.time() - t_start}
    print(f"  {name:24s} n_train {out['n_train']:6d} (pos {100 * out['train_positive_share']:.1f}%) | "
          f"best ep {best['epoch']:2d} | val F1 {best['val_f1']:.3f} | test F1 {out['test']['f1']:.3f} "
          f"P {out['test']['precision']:.3f} R {out['test']['recall']:.3f} PR-AUC {out['test']['pr_auc']:.3f} | "
          f"{out['train_time_s']:.0f}s", flush=True)
    return out


def summarise(runs: List[dict]) -> Dict[str, dict]:
    """Mean / std over seeds and the paired difference with the real-only baseline.

    Args:
        runs (List[dict]): Output of ``run`` for every condition and seed.

    Returns:
        Dict[str, dict]: Per-condition statistics.
    """
    keys = ("f1", "precision", "recall", "roc_auc", "pr_auc")
    base = {r["seed"]: r["test"] for r in runs if r["condition"] == "real"}
    out = {}
    for cond in dict.fromkeys(r["condition"] for r in runs):
        rs = [r for r in runs if r["condition"] == cond]
        s = {f"{k}_mean": float(np.mean([r["test"][k] for r in rs])) for k in keys}
        s.update({f"{k}_std": float(np.std([r["test"][k] for r in rs])) for k in keys})
        paired = [r["test"]["f1"] - base[r["seed"]]["f1"] for r in rs if r["seed"] in base]
        s["delta_f1_vs_real_mean"] = float(np.mean(paired)) if paired else float("nan")
        s["delta_f1_vs_real_per_seed"] = paired
        s["seeds"] = [r["seed"] for r in rs]
        s["n_train"] = rs[0]["n_train"]
        s["train_positive_share"] = rs[0]["train_positive_share"]
        out[cond] = s
    return out


def main() -> None:
    """Run the requested conditions and save the results."""
    p = argparse.ArgumentParser(description="Workshop 5 data-augmentation experiment")
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(GAN_SEEDS))
    p.add_argument("--tstr-seeds", nargs="+", type=int, default=[42],
                   help="seeds of the train-on-synthetic runs (one is enough for a quality metric)")
    args = p.parse_args()
    torch.set_num_threads(1)

    data = load_w5_data()
    out_path = RUNS_DIR / "augmentation_results.json"
    previous = load_json(out_path)["runs"] if out_path.exists() else []
    cache: dict = {}
    print("=" * 72)
    print("DATA AUGMENTATION EXPERIMENT (Workshop 2 LSTM, same recipe, real val / test)")
    print("=" * 72)
    runs = []
    for cond in args.conditions:
        for seed in (args.tstr_seeds if cond.startswith("tstr") else args.seeds):
            runs.append(run(cond, seed, data, cache))
    done = {(r["condition"], r["seed"]) for r in runs}
    runs = [r for r in previous if (r["condition"], r["seed"]) not in done] + runs
    save_json({"runs": runs, "summary": summarise(runs),
               "recipe": {"epochs": EPOCHS, "patience": PATIENCE, "batch_size": BATCH, "lr": LR,
                          "weight_decay": WEIGHT_DECAY, "grad_clip": GRAD_CLIP,
                          "n_aug": N_AUG, "n_danger": N_DANGER, "n_tstr": N_TSTR}},
              out_path)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
