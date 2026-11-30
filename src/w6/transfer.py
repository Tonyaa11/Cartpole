"""
transfer.py - Domain transfer of the W1-W5 models to the balance-assist exoskeleton.

Machine Learning - Workshop 6 (Medical Robotics Control Adaptation, Team 5)

Transfer strategy (input-space alignment + feature reuse + fine-tuning)
-----------------------------------------------------------------------
``medical_preprocessing.py`` maps every patient onto the dimensionless CartPole
state space: COP -> cart position, COM sway -> pole angle, exoskeleton torque ->
action. Because of that mapping, the W1-W5 models can be reused WITHOUT changing
their input layer:

==========  ==========================================  ============================
Workshop    Component reused                            Medical role
==========  ==========================================  ============================
W1          engineered features + LR / RF / GB          fall-warning baselines
W2          2-layer LSTM failure predictor (weights)    fall predictor (main model)
W3          DQN Q-network (weights)                     assist controller (see
                                                        ``controllers.py``)
W4          beta-VAE trained on normal rows (weights)   unsupervised "abnormal
                                                        balance" monitor
W5          adversarial-agent WGAN-GP: the method and   synthetic pre-fall windows
            the critic weights (window monitor)         (class imbalance) and
                                                        adversarial perturbations
                                                        (``adversarial.py``)
==========  ==========================================  ============================

For the W2 fall predictor, four strategies are compared:

* ``zero-shot``: W2 weights and threshold used as they are.
* ``frozen`` (feature reuse): the LSTM encoder is frozen; only the MLP head is
  trained on medical windows.
* ``finetune`` (main design): all layers are initialised from W2 and trained.
* ``scratch``: same architecture, random initialisation.

Ablations of the main design: raw sensors (no medical preprocessing), no class
balancing / GAN balancing, and no / generic augmentation.

Usage
-----
    python src/w6/transfer.py --plan                 # print the plan
    python src/w6/transfer.py --step baselines       # W1, heuristics, W4 VAE
    python src/w6/transfer.py --step lstm            # every LSTM run (~45 min CPU)
    python src/w6/transfer.py --step gan             # pre-fall window GAN (W5 critic init vs scratch)
    python src/w6/transfer.py --step lstm_gan        # LSTM with GAN balancing
    python src/w6/transfer.py --step lowdata         # 10 % of the patients (data efficiency)
    python src/w6/transfer.py --run lstm_finetune_s42  # a single run
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from w1.dataset import ROOT_DIR  # noqa: E402
from w1.features import build_features  # noqa: E402
from w2.model import build_model  # noqa: E402
from w6.medical_metrics import auc_metrics, threshold_f1, threshold_for_sensitivity  # noqa: E402
from w6.medical_preprocessing import (CP_COLS, Standardizer, augment_generic,  # noqa: E402
                                      augment_physiological, feature_matrix, load_split,
                                      make_windows, pos_weight, train_rows, usable_rows)

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
RUNS_DIR = ROOT_DIR / "runs" / "workshop6"
PRED_DIR = RUNS_DIR / "preds"
LOG_DIR = RUNS_DIR / "logs"
CKPT_DIR = ROOT_DIR / "checkpoints" / "workshop6"
W2_CKPT = ROOT_DIR / "checkpoints" / "workshop2" / "model_best.pt"
W4_CKPT = ROOT_DIR / "checkpoints" / "workshop4" / "vae_normal_best.pt"
W5_CKPT = ROOT_DIR / "checkpoints" / "workshop5" / "gan_wgan_best.pt"
for _d in (PRED_DIR, LOG_DIR, CKPT_DIR):
    _d.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)

SEEDS = (42, 7, 99)
CLIP_Z = 8.0                      # inputs clipped to +-8 standard deviations

# Main design and one-factor-at-a-time ablations (brief: 3-4 ablations)
BASE = dict(init="w2", freeze=False, mode="full", balance="weight", augment="phys")
RUN_PLAN: Dict[str, dict] = {}
for _s in SEEDS:
    RUN_PLAN[f"lstm_finetune_s{_s}"] = dict(BASE, seed=_s)
    RUN_PLAN[f"lstm_scratch_s{_s}"] = dict(BASE, init="scratch", seed=_s)
RUN_PLAN.update({
    "lstm_frozen_s42": dict(BASE, freeze=True, seed=42),
    "lstm_finetune_raw_s42": dict(BASE, mode="raw", seed=42),
    "lstm_scratch_raw_s42": dict(BASE, init="scratch", mode="raw", seed=42),
    "lstm_finetune_balnone_s42": dict(BASE, balance="none", seed=42),
    "lstm_finetune_augnone_s42": dict(BASE, augment="none", seed=42),
    "lstm_finetune_auggeneric_s42": dict(BASE, augment="generic", seed=42),
})
GAN_RUNS = {"lstm_finetune_balgan_s42": dict(BASE, balance="gan", seed=42)}
# Data-efficiency ablation: only 16 of the 160 training patients (10 %), the
# typical size of a pilot clinical study (does transfer help when data is scarce?).
# One extra run fine-tunes gently (10x smaller learning rate), the usual way to
# keep pretrained features.
LOWDATA_RUNS: Dict[str, dict] = {}
for _s in SEEDS:
    LOWDATA_RUNS[f"lstm_finetune_p10_s{_s}"] = dict(BASE, seed=_s, patients_frac=0.1)
    LOWDATA_RUNS[f"lstm_scratch_p10_s{_s}"] = dict(BASE, init="scratch", seed=_s, patients_frac=0.1)
LOWDATA_RUNS["lstm_finetune_p10_lr4_s42"] = dict(BASE, seed=42, patients_frac=0.1, lr=1e-4)



def set_seed(seed: int) -> None:
    """Seed NumPy and PyTorch.

    Args:
        seed (int): Seed.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_json(obj, path: Path) -> None:
    """Write JSON with NumPy types converted.

    Args:
        obj: Serialisable object.
        path (Path): Output file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


# --------------------------------------------------------------------------- #
# Data access (windows in the W2 layout)
# --------------------------------------------------------------------------- #
class W2Scaler:
    """The z-score of the Workshop 2 checkpoint (CartPole training statistics).

    Using the ORIGINAL scaler keeps transferred weights in the input range they
    were trained on. The physics-based mapping already aligned the units, so
    no medical statistics are needed for the "full" mode.
    """

    def __init__(self) -> None:
        ck = torch.load(W2_CKPT, map_location="cpu", weights_only=False)
        self.mean = np.asarray(ck["scaler_mean"], np.float32)
        self.scale = np.asarray(ck["scaler_scale"], np.float32)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        """Standardise rows or windows."""
        return ((X - self.mean) / self.scale).astype(np.float32)


class PredData:
    """Train / val / test windows for one preprocessing mode (cached in memory).

    Args:
        mode (str): ``"full"`` or ``"raw"``.
    """

    _cache: Dict[str, "PredData"] = {}

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.split = {k: load_split(k) for k in ("train", "val", "test")}
        F = {k: feature_matrix(d, mode) for k, d in self.split.items()}
        self.rows = {"train": train_rows(self.split["train"]), "val": usable_rows(self.split["val"]),
                     "test": usable_rows(self.split["test"])}
        self.scaler = W2Scaler() if mode == "full" else Standardizer(F["train"][self.rows["train"]])
        Fz = {k: np.clip(self.scaler(v), -CLIP_Z, CLIP_Z) for k, v in F.items()}
        self.F, self.Fz = F, Fz
        self.X = {k: make_windows(Fz[k], r) for k, r in self.rows.items()}
        self.y = {k: self.split[k]["label"][r].astype(np.float32) for k, r in self.rows.items()}

    @classmethod
    def get(cls, mode: str) -> "PredData":
        """Cached constructor."""
        if mode not in cls._cache:
            cls._cache[mode] = PredData(mode)
        return cls._cache[mode]

    def unscale(self, Xz: np.ndarray) -> np.ndarray:
        """Back from z-scores to CartPole coordinates (full mode)."""
        return Xz * self.scaler.scale + self.scaler.mean


# --------------------------------------------------------------------------- #
# LSTM fall predictor (W2 architecture)
# --------------------------------------------------------------------------- #
def w2_model(init: str) -> nn.Module:
    """Build the W2 FailurePredictor, optionally with the W2 weights.

    Args:
        init (str): ``"w2"`` (transfer) or ``"scratch"``.

    Returns:
        nn.Module: The model.
    """
    ck = torch.load(W2_CKPT, map_location="cpu", weights_only=False)
    model = build_model(ck["model_cfg"])
    if init == "w2":
        model.load_state_dict(ck["model_state"])
    return model


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, batch: int = 8192) -> np.ndarray:
    """Fall probability of each window.

    Args:
        model (nn.Module): Trained predictor.
        X (np.ndarray): Standardised windows ``(n, 16, 5)``.
        batch (int): Inference batch size.

    Returns:
        np.ndarray: Probabilities.
    """
    model.eval()
    out = []
    for s in range(0, len(X), batch):
        xb = torch.as_tensor(X[s:s + batch])
        lengths = torch.full((len(xb),), xb.shape[1], dtype=torch.long)
        out.append(torch.sigmoid(model(xb, lengths)).numpy())
    return np.concatenate(out)


def synthetic_positives(n: int, seed: int = 0) -> Optional[np.ndarray]:
    """Load ``n`` synthetic pre-fall windows of the fine-tuned W5 generator.

    Args:
        n (int): Number of windows.
        seed (int): Sampling seed.

    Returns:
        Optional[np.ndarray]: Standardised windows (W2 space), or None if the
        generator has not been trained yet (``--step gan``).
    """
    f = CKPT_DIR / "gan_prefall_w5init.pt"
    if not f.exists():
        return None
    from w6.adversarial import load_window_generator, sample_windows
    gen, lo, hi = load_window_generator(f)
    X = sample_windows(gen, lo, hi, n, label=1, seed=seed)       # CartPole coordinates
    return np.clip(W2Scaler()(X), -CLIP_Z, CLIP_Z)


def train_lstm(name: str, cfg: dict, epochs: int = 12, patience: int = 3, lr: float = 1e-3,
               batch_size: int = 512) -> dict:
    """Train one LSTM fall predictor and store checkpoint + predictions.

    Args:
        name (str): Run name (``RUN_PLAN`` key).
        cfg (dict): ``init``, ``freeze``, ``mode``, ``balance``, ``augment``, ``seed``.
        epochs (int): Maximum epochs.
        patience (int): Early-stopping patience on validation AUPRC.
        lr (float): Adam learning rate.
        batch_size (int): Mini-batch size.

    Returns:
        dict: Run summary (validation metrics, thresholds, timing).
    """
    set_seed(cfg["seed"])
    data = PredData.get(cfg["mode"])
    Xtr, ytr = data.X["train"], data.y["train"]
    if cfg.get("patients_frac"):                     # low-data regime (fixed patient subset)
        pids = data.split["train"]["pid"][data.rows["train"]]
        uniq = np.unique(pids)
        keep = np.random.RandomState(0).permutation(uniq)[:max(1, int(round(cfg["patients_frac"] * len(uniq))))]
        m = np.isin(pids, keep)
        Xtr, ytr = Xtr[m], ytr[m]
    if cfg["balance"] == "gan":                       # W5: synthetic minority windows
        syn = synthetic_positives(int(4 * ytr.sum()), seed=cfg["seed"])
        if syn is None:
            raise RuntimeError("run `--step gan` first")
        Xtr = np.concatenate([Xtr, syn.astype(np.float32)])
        ytr = np.concatenate([ytr, np.ones(len(syn), np.float32)])
    pw = pos_weight(ytr) if cfg["balance"] == "weight" else 1.0
    model = w2_model(cfg["init"])
    if cfg["freeze"]:                                 # feature reuse: train the head only
        for p in model.rnn.parameters():
            p.requires_grad = False
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw))
    rng = np.random.RandomState(cfg["seed"])
    Xva, yva = data.X["val"][::2], data.y["val"][::2]
    best, best_state, bad, log = -1.0, None, 0, []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(Xtr))
        tot = 0.0
        for s in range(0, len(perm), batch_size):
            idx = perm[s:s + batch_size]
            xb = Xtr[idx]
            if cfg["augment"] != "none" and cfg["mode"] == "full":
                m = rng.rand(len(xb)) < 0.5
                if m.any():
                    xu = data.unscale(xb[m])
                    xu = (augment_physiological if cfg["augment"] == "phys" else augment_generic)(xu, rng)
                    xb = xb.copy()
                    xb[m] = np.clip(data.scaler(xu), -CLIP_Z, CLIP_Z)
            xb = torch.as_tensor(xb)
            yb = torch.as_tensor(ytr[idx])
            logits = model(xb, torch.full((len(xb),), xb.shape[1], dtype=torch.long))
            loss = loss_fn(logits, yb)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss.detach()) * len(idx)
        pv = predict(model, Xva)
        m = auc_metrics(yva, pv)
        log.append(dict(epoch=ep + 1, train_loss=tot / len(perm), val_auprc=m["auprc"],
                        val_auroc=m["auroc"], time_s=time.time() - t0))
        print(f"  [{name}] epoch {ep + 1:2d} loss {tot / len(perm):.4f} val AUPRC {m['auprc']:.4f} "
              f"AUROC {m['auroc']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if m["auprc"] > best:
            best, best_state, bad = m["auprc"], copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    pd.DataFrame(log).to_csv(LOG_DIR / f"{name}.csv", index=False)
    return finish_predictor(name, model, data, cfg, extra=dict(
        train_time_s=time.time() - t0, best_epoch=int(np.argmax([r["val_auprc"] for r in log]) + 1),
        n_train=int(len(Xtr)), pos_weight=pw,
        params=int(sum(p.numel() for p in model.parameters() if p.requires_grad))))


def finish_predictor(name: str, model: nn.Module, data: PredData, cfg: dict, extra: dict) -> dict:
    """Pick validation thresholds, predict val/test, save checkpoint + predictions.

    Args:
        name (str): Run name.
        model (nn.Module): Trained predictor.
        data (PredData): Data of the run's mode.
        cfg (dict): Run configuration.
        extra (dict): Additional metadata.

    Returns:
        dict: Metadata saved next to the predictions.
    """
    pv, pt = predict(model, data.X["val"]), predict(model, data.X["test"])
    yv = data.y["val"]
    meta = dict(name=name, cfg=cfg, thr_f1=threshold_f1(yv, pv),
                thr_sens90=threshold_for_sensitivity(yv, pv, 0.90),
                val=auc_metrics(yv, pv), **extra)
    torch.save({"model_state": model.state_dict(), "model_cfg": torch.load(
        W2_CKPT, map_location="cpu", weights_only=False)["model_cfg"], "meta": meta,
        "scaler_mean": data.scaler.mean, "scaler_scale": data.scaler.scale,
        "window": 16, "features": cfg["mode"], "feature_cols": CP_COLS}, CKPT_DIR / f"pred_{name}.pt")
    np.savez_compressed(PRED_DIR / f"{name}.npz", p_val=pv.astype(np.float32), p_test=pt.astype(np.float32))
    save_json(meta, PRED_DIR / f"{name}.json")
    print(f"[{name}] val AUPRC {meta['val']['auprc']:.4f} | thr_f1 {meta['thr_f1']:.3f}")
    return meta


def zero_shot_w2() -> dict:
    """Evaluate the unchanged W2 checkpoint (zero-shot transfer).

    Returns:
        dict: Metadata (also stores W2's own CartPole threshold).
    """
    data = PredData.get("full")
    model = w2_model("w2")
    ck = torch.load(W2_CKPT, map_location="cpu", weights_only=False)
    meta = finish_predictor("lstm_zeroshot", model, data, dict(BASE, init="w2", seed=42, trained=False),
                            extra=dict(train_time_s=0.0, n_train=0, params=0, thr_w2=float(ck["threshold"])))
    return meta


# --------------------------------------------------------------------------- #
# W1 baselines, clinical heuristics and the W4 VAE monitor
# --------------------------------------------------------------------------- #
def w1_frame(d: Dict[str, np.ndarray]) -> pd.DataFrame:
    """Engineered W1 features of a medical split (CartPole coordinates).

    The feature code of W1 is reused unchanged: its margins and time-to-limit
    features use the CartPole limits, which after normalisation ARE the edges
    of the patient's foot.

    Args:
        d (Dict[str, np.ndarray]): Split arrays.

    Returns:
        pd.DataFrame: 16 W1 features per row.
    """
    F = feature_matrix(d, "full")
    df = pd.DataFrame(F, columns=CP_COLS)
    df["episode"] = d["episode"]
    return build_features(df)


def save_scores(name: str, sv: np.ndarray, st: np.ndarray, kind: str, extra: Optional[dict] = None) -> None:
    """Store validation/test scores of a non-LSTM method with its thresholds.

    Args:
        name (str): Method name.
        sv (np.ndarray): Validation scores (usable rows).
        st (np.ndarray): Test scores (usable rows).
        kind (str): Short description of the method.
        extra (Optional[dict]): Additional metadata.
    """
    yv = PredData.get("full").y["val"]
    meta = dict(name=name, kind=kind, thr_f1=threshold_f1(yv, sv),
                thr_sens90=threshold_for_sensitivity(yv, sv, 0.90), val=auc_metrics(yv, sv), **(extra or {}))
    np.savez_compressed(PRED_DIR / f"{name}.npz", p_val=sv.astype(np.float32), p_test=st.astype(np.float32))
    save_json(meta, PRED_DIR / f"{name}.json")
    print(f"[{name}] val AUROC {meta['val']['auroc']:.4f} AUPRC {meta['val']['auprc']:.4f}")


def run_baselines() -> None:
    """Clinical heuristics, W1 classifiers (zero-shot and retrained) and the W4 VAE.

    Returns:
        None
    """
    from w1.baselines import get_models
    from w1.dataset import load_raw, load_splits, subset
    from sklearn.utils.class_weight import compute_sample_weight

    data = PredData.get("full")
    sp, rows = data.split, data.rows
    # ---- clinical / biomechanical heuristics (no training) -----------------
    xcom = {k: np.abs(sp[k]["xcom_n"][rows[k]]) for k in ("val", "test")}
    save_scores("heur_xcom", xcom["val"], xcom["test"], "|XcoM| / limits of stability (Hof et al., 2005)")
    tilt = {k: np.abs(sp[k]["cp"][rows[k], 2]) for k in ("val", "test")}
    save_scores("heur_tilt", tilt["val"], tilt["test"], "|sway angle| threshold")
    vel = {k: np.abs(sp[k]["cp"][rows[k], 3]) for k in ("val", "test")}
    save_scores("heur_velocity", vel["val"], vel["test"], "|sway velocity| threshold (Wu, 2000)")

    # ---- W1 classifiers ------------------------------------------------------
    feats = {k: w1_frame(sp[k]) for k in ("train", "val", "test")}
    Xtr, ytr = feats["train"].iloc[rows["train"]], data.y["train"]
    # zero-shot: trained on the CartPole W1 data, applied to the patients
    raw = load_raw()
    cp_split = load_splits()
    cp_tr = subset(raw, cp_split["train"])
    cp_feats = build_features(cp_tr)
    for label, model in get_models().items():
        tag = {"Logistic Regression": "lr", "Random Forest": "rf", "Gradient Boosting": "gb"}[label]
        for regime in ("zeroshot", "retrained"):
            m = copy.deepcopy(model)
            if regime == "zeroshot":
                X_fit, y_fit = cp_feats, cp_tr["label"].to_numpy()
            else:
                X_fit, y_fit = Xtr, ytr
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            if tag == "lr":
                m = make_pipeline(StandardScaler(), m)
            t0 = time.time()
            if tag == "gb":
                m.fit(X_fit, y_fit, sample_weight=compute_sample_weight("balanced", y_fit))
            else:
                m.fit(X_fit, y_fit)
            sv = m.predict_proba(feats["val"].iloc[rows["val"]])[:, 1]
            st = m.predict_proba(feats["test"].iloc[rows["test"]])[:, 1]
            save_scores(f"w1_{tag}_{regime}", sv, st, f"W1 {label} ({regime})",
                        dict(train_time_s=time.time() - t0, n_train=int(len(y_fit))))

    # ---- W4 beta-VAE monitor (zero-shot and fine-tuned on normal rows) ------
    from w4.autoencoder import infer, load_checkpoint
    vae, _, extra = load_checkpoint(W4_CKPT)
    mean, scale = np.asarray(extra["scaler_mean"]), np.asarray(extra["scaler_scale"])
    Z = {k: np.clip(((feats[k].to_numpy() - mean) / scale), -CLIP_Z, CLIP_Z).astype(np.float32)
         for k in feats}
    d = Z["train"].shape[1]

    def vae_score(model, X):
        o = infer(model, X)
        return ((X - o["recon"]) ** 2).mean(1) * d + o["kl"]

    save_scores("w4_vae_zeroshot", vae_score(vae, Z["val"][rows["val"]]), vae_score(vae, Z["test"][rows["test"]]),
                "W4 beta-VAE recon + KL (zero-shot)")
    # normal rows: no fall in the next 2 s (100 steps)
    trn = sp["train"]
    far = np.ones(len(trn["label"]), bool)
    fall_rows = np.flatnonzero(trn["label"] == 1)
    for k in range(1, 76):
        far[np.clip(fall_rows - k, 0, None)] = False
    normal = rows["train"][far[rows["train"]] & (trn["label"][rows["train"]] == 0)]
    for init in ("w4", "scratch"):
        set_seed(42)
        model = copy.deepcopy(vae)
        if init == "scratch":
            for mod in model.modules():
                if isinstance(mod, nn.Linear):
                    mod.reset_parameters()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        X = torch.as_tensor(Z["train"][normal])
        t0 = time.time()
        beta = 4.0
        for ep in range(8):
            perm = torch.randperm(len(X))
            for s in range(0, len(X), 256):
                xb = X[perm[s:s + 256]]
                out = model(xb)
                rec = ((xb - out["recon"]) ** 2).sum(1)
                kl = -0.5 * (1 + out["logvar"] - out["mu"] ** 2 - out["logvar"].exp()).sum(1)
                loss = (rec + beta * kl).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        torch.save({"state_dict": model.state_dict(), "scaler_mean": mean, "scaler_scale": scale,
                    "init": init}, CKPT_DIR / f"vae_monitor_{init}.pt")
        save_scores(f"w4_vae_{'finetune' if init == 'w4' else 'scratch'}",
                    vae_score(model, Z["val"][rows["val"]]), vae_score(model, Z["test"][rows["test"]]),
                    f"W4 beta-VAE recon + KL ({init} init, normal rows)",
                    dict(train_time_s=time.time() - t0, n_train=int(len(normal))))


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def print_plan() -> None:
    """Print the transfer plan and the run list."""
    print(__doc__.split("Usage")[0])
    for k, v in {**RUN_PLAN, **GAN_RUNS, **LOWDATA_RUNS}.items():
        print(f"  {k:32s} {v}")


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description="Workshop 6 domain transfer")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--step", choices=["baselines", "lstm", "gan", "lstm_gan", "lowdata", "all"])
    ap.add_argument("--run", type=str, default=None)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()
    if args.plan:
        print_plan()
        return
    if args.run:
        train_lstm(args.run, {**RUN_PLAN, **GAN_RUNS, **LOWDATA_RUNS}[args.run])
        return
    if args.step in ("baselines", "all"):
        run_baselines()
    if args.step in ("lstm", "all"):
        zero_shot_w2()
        for name, cfg in RUN_PLAN.items():
            if args.skip_existing and (PRED_DIR / f"{name}.npz").exists():
                continue
            train_lstm(name, cfg)
    if args.step in ("gan", "all"):
        from w6.adversarial import train_window_gan
        for init in ("w5", "scratch"):
            train_window_gan(init)
    if args.step in ("lstm_gan", "all"):
        for name, cfg in GAN_RUNS.items():
            train_lstm(name, cfg)
    if args.step in ("lowdata", "all"):
        for name, cfg in LOWDATA_RUNS.items():
            # 10x less data per epoch: allow more epochs before early stopping
            if args.skip_existing and (PRED_DIR / f"{name}.npz").exists():
                continue
            train_lstm(name, cfg, epochs=30, patience=5, lr=cfg.get("lr", 1e-3))


if __name__ == "__main__":
    main()
