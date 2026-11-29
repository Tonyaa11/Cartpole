"""
transfer.py - Domain transfer from the CartPole workshops to chest X-rays.

Machine Learning - Workshop 6 (Medical Domain Adaptation & Clinical Integration)

What can be transferred from Workshops 1-5?
-------------------------------------------
Our earlier models read 5-channel CartPole time series, so almost no WEIGHT is
directly reusable for 2-D radiographs; most of what transfers is METHOD. Each
transfer is implemented as one ``--step`` of this script:

    step        source  transfer                                          strategy
    ---------   ------  ------------------------------------------------  ------------------------
    classical   W1      LR / RF / GB on pixels, validation thresholds,      method reuse
                        class weighting, PR-AUC
    cnn         W2      training recipe (AdamW 1e-3, wd 1e-4, cosine,       method reuse
                        early stopping on validation, grad clipping,
                        class-weighted BCE) for a 2-D CNN from scratch
    rowlstm     W2      the LSTM WEIGHTS: image rows -> linear adapter ->   (a) feature reuse (frozen)
                        W2 LSTM -> new head                                 (c) hybrid (fine-tuned)
    ae          W4      convolutional autoencoder pre-training on the      (a) frozen encoder
                        X-rays (no labels), then the encoder initialises    (c) fine-tuned encoder
                        the classifier
    anomaly     W4      autoencoder trained on NORMAL X-rays only;          unsupervised detection
                        reconstruction error flags pneumonia
    gan         W5      WGAN-GP (lambda = 10, n_critic = 5) on NORMAL       synthetic minority data
                        X-rays to rebalance the training set

Every classifier run writes ``runs/workshop6/preds/<run>.npz`` (validation and
test probabilities) and ``runs/workshop6/logs/<run>.csv``; checkpoints go to
``checkpoints/workshop6/``. ``evaluate_medical.py`` computes every clinical
metric from the prediction files, so all runs are evaluated identically.
Model selection and thresholds only ever use the VALIDATION split.

Usage
-----
    python src/w6/transfer.py --step ae                       # pre-train the encoder (W4)
    python src/w6/transfer.py --step cnn --init ae --seed 42  # main model
    python src/w6/transfer.py --step cnn --init scratch --seed 42
    python src/w6/transfer.py --step rowlstm --variant w2_frozen
    python src/w6/transfer.py --step gan                      # synthetic normal X-rays (W5)
    python src/w6/transfer.py --step anomaly
    python src/w6/transfer.py --step classical
    python src/w6/transfer.py --plan                          # every run of the report, in order
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from w5.gan import gradient_penalty  # noqa: E402  (Workshop 5)
from w6.medical_preprocessing import (CKPT_DIR, RUNS_DIR, augment_batch,  # noqa: E402
                                      class_weights, load_medical)
from w6.models import (ConvAutoencoder, PneumoCNN, RowLSTM, XrayCritic,  # noqa: E402
                       XrayGenerator, count_parameters)

PRED_DIR = RUNS_DIR / "preds"
LOG_DIR = RUNS_DIR / "logs"
W2_CKPT = Path(__file__).resolve().parents[2] / "checkpoints" / "workshop2" / "model_best.pt"
# Workshop 2 recipe, reused for every supervised network
EPOCHS, PATIENCE, BATCH, LR, WD, CLIP = 30, 8, 64, 1e-3, 1e-4, 1.0


def set_seed(seed: int) -> None:
    """Fix NumPy and PyTorch seeds."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_preds(name: str, meta: dict, y_val, p_val, y_test, p_test) -> None:
    """Store validation / test probabilities and the run description.

    Args:
        name (str): Run name.
        meta (dict): Description of the run (method, transfer source, settings).
        y_val, p_val, y_test, p_test: Labels and probabilities.
    """
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PRED_DIR / f"{name}.npz", y_val=np.asarray(y_val), p_val=np.asarray(p_val),
                        y_test=np.asarray(y_test), p_test=np.asarray(p_test))
    (PRED_DIR / f"{name}.json").write_text(json.dumps(meta, indent=2))


@torch.no_grad()
def predict(model: nn.Module, X: torch.Tensor, batch: int = 256) -> np.ndarray:
    """Sigmoid probabilities of a classifier in eval mode."""
    model.eval()
    return np.concatenate([torch.sigmoid(model(X[i:i + batch])).numpy() for i in range(0, len(X), batch)])


# --------------------------------------------------------------------------- #
# Supervised training loop (shared by the CNN and the RowLSTM)
# --------------------------------------------------------------------------- #
def fit_classifier(model: nn.Module, data, name: str, meta: dict, seed: int, aug: str = "medical",
                   balance: str = "weights", extra_X: torch.Tensor | None = None,
                   extra_y: torch.Tensor | None = None, trainable=None, epochs: int = EPOCHS) -> dict:
    """Train with the Workshop 2 recipe, keep the best validation-AUC epoch.

    Args:
        model (nn.Module): Classifier returning one logit per image.
        data (MedicalData): Preprocessed splits.
        name (str): Run name (files and logs).
        meta (dict): Description stored with the predictions.
        seed (int): Seed (initialisation, batch order, augmentation).
        aug (str): ``medical``, ``generic`` or ``none``.
        balance (str): ``weights`` (class-weighted BCE) or ``none``.
        extra_X, extra_y: Extra training images (e.g. synthetic normals).
        trainable: Parameters to optimise (default: all) - used to freeze.
        epochs (int): Maximum epochs.

    Returns:
        dict: Best epoch, validation AUC and the test AUC of that epoch.
    """
    set_seed(seed)
    Xtr, ytr = data.X["train"], data.y["train"]
    if extra_X is not None:
        Xtr, ytr = torch.cat([Xtr, extra_X]), torch.cat([ytr, extra_y])
    pos_w = class_weights(ytr) if balance == "weights" else torch.tensor(1.0)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    params = list(trainable) if trainable is not None else list(model.parameters())
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=LR * 0.01)
    gen = torch.Generator().manual_seed(seed)
    yv = data.y["val"].numpy()
    best, wait, rows = {"val_auc": -1.0}, 0, []
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / f"{name}.pt"
    print(f"[{name}] {count_parameters(model):,} params ({sum(p.numel() for p in params):,} trainable) | "
          f"train {len(ytr)} (pneumonia {float(ytr.float().mean()):.1%}) | pos_weight {float(pos_w):.2f}",
          flush=True)
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        if trainable is not None:          # frozen parts keep their BN statistics
            for m in model.modules():
                if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
                    m.eval()
        perm = torch.randperm(len(ytr), generator=gen)
        tot = 0.0
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            xb = augment_batch(Xtr[idx], aug, gen)
            loss = crit(model(xb), ytr[idx].float())
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, CLIP)
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        pv = predict(model, data.X["val"])
        auc = float(roc_auc_score(yv, pv))
        rows.append({"epoch": epoch, "train_loss": tot / len(perm), "val_auc": auc,
                     "lr": opt.param_groups[0]["lr"], "time_s": time.time() - t0})
        if auc > best["val_auc"]:
            best = {"val_auc": auc, "epoch": epoch}
            torch.save({"model_state": model.state_dict(), "meta": meta, "epoch": epoch,
                        "mean": data.mean, "std": data.std, "res": data.res}, ckpt_path)
            wait = 0
        else:
            wait += 1
        print(f"[{name}] epoch {epoch:2d} | loss {rows[-1]['train_loss']:.4f} | val AUC {auc:.4f} "
              f"| {rows[-1]['time_s']:.0f}s", flush=True)
        if wait >= PATIENCE:
            break
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_DIR / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=False)["model_state"])
    pv, pt = predict(model, data.X["val"]), predict(model, data.X["test"])
    meta = {**meta, "name": name, "seed": seed, "best_epoch": best["epoch"], "epochs_run": len(rows),
            "val_auc": best["val_auc"], "aug": aug, "balance": balance, "res": data.res,
            "preprocessing": data.preprocessing, "n_train": int(len(ytr)),
            "params": count_parameters(model), "train_time_s": time.time() - t0}
    save_preds(name, meta, yv, pv, data.y["test"].numpy(), pt)
    print(f"[{name}] best epoch {best['epoch']} | val AUC {best['val_auc']:.4f} | "
          f"test AUC {roc_auc_score(data.y['test'].numpy(), pt):.4f}", flush=True)
    return meta


# --------------------------------------------------------------------------- #
# W4 transfer: autoencoder pre-training and anomaly detection
# --------------------------------------------------------------------------- #
def train_autoencoder(data, name: str, normal_only: bool = False, epochs: int = 20,
                      seed: int = 42) -> ConvAutoencoder:
    """Train the convolutional autoencoder (MSE on standardised pixels).

    Args:
        data (MedicalData): Preprocessed splits (labels are NOT used for training,
            except to keep only normal images when ``normal_only``).
        name (str): Checkpoint name.
        normal_only (bool): Train on normal images only (anomaly detection).
        epochs (int): Training epochs.
        seed (int): Seed.

    Returns:
        ConvAutoencoder: The model with the best validation reconstruction error.
    """
    set_seed(seed)
    X = data.X["train"]
    Xv = data.X["val"]
    if normal_only:
        X, Xv = X[data.y["train"] == 0], Xv[data.y["val"] == 0]
    ae = ConvAutoencoder()
    opt = torch.optim.AdamW(ae.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=LR * 0.01)
    gen = torch.Generator().manual_seed(seed)
    best, rows, t0 = float("inf"), [], time.time()
    for epoch in range(1, epochs + 1):
        ae.train()
        perm = torch.randperm(len(X), generator=gen)
        tot = 0.0
        for i in range(0, len(perm), BATCH):
            xb = augment_batch(X[perm[i:i + BATCH]], "medical", gen)
            loss = ((ae(xb) - xb) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(xb)
        sched.step()
        ae.eval()
        with torch.no_grad():
            val = float(np.mean([((ae(Xv[i:i + 256]) - Xv[i:i + 256]) ** 2).mean().item()
                                 for i in range(0, len(Xv), 256)]))
        rows.append({"epoch": epoch, "train_mse": tot / len(X), "val_mse": val, "time_s": time.time() - t0})
        print(f"[{name}] epoch {epoch:2d} | train MSE {tot / len(X):.4f} | val MSE {val:.4f} | "
              f"{rows[-1]['time_s']:.0f}s", flush=True)
        if val < best:
            best = val
            CKPT_DIR.mkdir(parents=True, exist_ok=True)
            torch.save({"model_state": ae.state_dict(), "epoch": epoch, "val_mse": val,
                        "normal_only": normal_only, "preprocessing": data.preprocessing,
                        "res": data.res, "mean": data.mean, "std": data.std}, CKPT_DIR / f"{name}.pt")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_DIR / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    ae.load_state_dict(torch.load(CKPT_DIR / f"{name}.pt", map_location="cpu", weights_only=False)["model_state"])
    return ae


@torch.no_grad()
def recon_error(ae: ConvAutoencoder, X: torch.Tensor) -> np.ndarray:
    """Per-image mean squared reconstruction error."""
    ae.eval()
    return np.concatenate([((ae(X[i:i + 256]) - X[i:i + 256]) ** 2).mean(dim=(1, 2, 3)).numpy()
                           for i in range(0, len(X), 256)])


def platt(score_val: np.ndarray, y_val: np.ndarray, score_test: np.ndarray):
    """Map an unbounded score to a probability with a 1-D logistic fit on VALIDATION.

    Returns:
        Tuple[np.ndarray, np.ndarray]: Validation and test probabilities.
    """
    lr = LogisticRegression().fit(score_val[:, None], y_val)
    return lr.predict_proba(score_val[:, None])[:, 1], lr.predict_proba(score_test[:, None])[:, 1]


def step_anomaly(res: int = 64) -> None:
    """W4 transfer: anomaly detection with an autoencoder trained on normal X-rays."""
    data = load_medical(res)
    ae = train_autoencoder(data, f"ae_normal_r{res}", normal_only=True)
    sv, st = recon_error(ae, data.X["val"]), recon_error(ae, data.X["test"])
    yv, yt = data.y["val"].numpy(), data.y["test"].numpy()
    pv, pt = platt(sv, yv, st)
    save_preds(f"anomaly_ae_r{res}", {"method": "AE anomaly detection (normal-only)", "source": "W4",
                                      "strategy": "unsupervised", "res": res, "seed": 42,
                                      "val_auc": float(roc_auc_score(yv, sv))}, yv, pv, yt, pt)
    print(f"anomaly AE: val AUC {roc_auc_score(yv, sv):.4f} | test AUC {roc_auc_score(yt, st):.4f}")


# --------------------------------------------------------------------------- #
# W5 transfer: WGAN-GP for synthetic NORMAL X-rays
# --------------------------------------------------------------------------- #
def step_gan(epochs: int = 400, seed: int = 42, res: int = 64, base: int = 16) -> None:
    """Train a WGAN-GP on the normal training X-rays (preprocessed, scaled to [-1, 1]).

    Same objective as Workshop 5: lambda = 10, 5 critic steps per generator
    step, Adam lr 1e-4 betas (0, 0.9); a slim DCGAN (base width 16) keeps it
    within a CPU budget. Samples every 25 epochs are saved; the
    final generator is used (WGAN-GP losses are stable, there is no validation
    criterion for a class-conditional image generator without labels).
    """
    set_seed(seed)
    data = load_medical(res)
    disp = data.X["train"][data.y["train"] == 0] * data.std + data.mean      # back to [0, 1]
    real = (disp.clamp(0, 1) * 2 - 1)
    G, C = XrayGenerator(base=base), XrayCritic(base=base)
    og = torch.optim.Adam(G.parameters(), lr=1e-4, betas=(0.0, 0.9))
    oc = torch.optim.Adam(C.parameters(), lr=1e-4, betas=(0.0, 0.9))
    gen = torch.Generator().manual_seed(seed)
    z_fix = torch.randn(64, G.noise_dim, generator=gen)
    rows, t0, step = [], time.time(), 0
    out_dir = RUNS_DIR / "gan_samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[xray_wgan] G {count_parameters(G):,} | C {count_parameters(C):,} | {len(real)} normal images")
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(len(real), generator=gen)
        ws, gps, gls = [], [], []
        for i in range(0, len(perm) - BATCH + 1, BATCH):
            xb = real[perm[i:i + BATCH]]
            fake = G(torch.randn(len(xb), G.noise_dim)).detach()
            gp = gradient_penalty(C, xb, fake)
            w = C(xb).mean() - C(fake).mean()
            loss_c = -w + gp
            oc.zero_grad(); loss_c.backward(); oc.step()
            ws.append(w.item()); gps.append(gp.item())
            step += 1
            if step % 5 == 0:
                loss_g = -C(G(torch.randn(BATCH, G.noise_dim))).mean()
                og.zero_grad(); loss_g.backward(); og.step()
                gls.append(loss_g.item())
        rows.append({"epoch": epoch, "w_dist": np.mean(ws), "gp": np.mean(gps),
                     "g_loss": np.mean(gls) if gls else np.nan, "time_s": time.time() - t0})
        if epoch == 1 or epoch % 25 == 0:
            G.eval()
            with torch.no_grad():
                np.savez_compressed(out_dir / f"epoch_{epoch:03d}.npz", samples=((G(z_fix) + 1) / 2).numpy())
            G.train()
            print(f"[xray_wgan] epoch {epoch:3d} | W {rows[-1]['w_dist']:.3f} GP {rows[-1]['gp']:.3f} | "
                  f"{rows[-1]['time_s']:.0f}s", flush=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"generator": G.state_dict(), "critic": C.state_dict(), "epochs": epochs,
                "res": res, "seed": seed, "base": base, "g_updates": step // 5},
               CKPT_DIR / "xray_wgan_normal.pt")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_DIR / "xray_wgan_normal.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


@torch.no_grad()
def synthetic_normals(data, n: int, seed: int = 2026) -> torch.Tensor:
    """Draw ``n`` synthetic normal X-rays in the classifier's standardised space."""
    ck = torch.load(CKPT_DIR / "xray_wgan_normal.pt", map_location="cpu", weights_only=False)
    G = XrayGenerator(base=ck.get("base", 32))
    G.load_state_dict(ck["generator"])
    G.eval()
    z = torch.randn(n, G.noise_dim, generator=torch.Generator().manual_seed(seed))
    imgs = torch.cat([(G(z[i:i + 256]) + 1) / 2 for i in range(0, n, 256)])
    return (imgs - data.mean) / data.std


# --------------------------------------------------------------------------- #
# Classifier steps
# --------------------------------------------------------------------------- #
def step_cnn(init: str = "scratch", seed: int = 42, res: int = 64, preprocessing: str = "medical",
             aug: str = "medical", balance: str = "weights", freeze: bool = False, tag: str = "") -> dict:
    """Train PneumoCNN (from scratch or from the W4-style autoencoder encoder).

    Args:
        init (str): ``scratch`` or ``ae`` (encoder from ``ae_pretrain_*.pt``).
        seed (int): Seed.
        res (int): Image size.
        preprocessing (str): ``medical`` or ``none``.
        aug (str): ``medical``, ``generic`` or ``none``.
        balance (str): ``weights``, ``none`` or ``gan`` (synthetic normals, plain BCE).
        freeze (bool): Freeze the encoder (feature reuse / linear probe).
        tag (str): Extra run-name suffix.

    Returns:
        dict: Run description (see ``fit_classifier``).
    """
    data = load_medical(res, preprocessing)
    model = PneumoCNN()
    source, strategy = "W2 recipe", "from scratch"
    if init == "ae":
        ae_name = f"ae_pretrain_r{res}" + ("" if preprocessing == "medical" else "_noprep")
        if not (CKPT_DIR / f"{ae_name}.pt").exists():
            train_autoencoder(data, ae_name)
        state = torch.load(CKPT_DIR / f"{ae_name}.pt", map_location="cpu", weights_only=False)["model_state"]
        model.encoder.load_state_dict({k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")})
        source, strategy = "W4 (AE pre-training) + W2 recipe", "frozen encoder" if freeze else "fine-tuned"
    trainable = None
    if freeze:
        for p in model.encoder.parameters():
            p.requires_grad = False
        trainable = model.head.parameters()
    extra_X = extra_y = None
    if balance == "gan":
        n_extra = int(data.y["train"].sum() - (data.y["train"] == 0).sum())   # equalise the classes
        extra_X = synthetic_normals(data, n_extra)
        extra_y = torch.zeros(n_extra, dtype=torch.long)
        source += " + W5 (WGAN-GP normals)"
    name = (f"cnn_{init}{'_frozen' if freeze else ''}_r{res}"
            f"{'' if preprocessing == 'medical' else '_noprep'}{'' if aug == 'medical' else '_aug' + aug}"
            f"{'' if balance == 'weights' else '_bal' + balance}{tag}_s{seed}")
    meta = {"method": "PneumoCNN", "init": init, "freeze": freeze, "source": source, "strategy": strategy}
    return fit_classifier(model, data, name, meta, seed, aug=aug,
                          balance="none" if balance in ("none", "gan") else "weights",
                          extra_X=extra_X, extra_y=extra_y, trainable=trainable)


def step_rowlstm(variant: str = "w2_frozen", seed: int = 42, res: int = 64) -> dict:
    """W2 weight transfer: the Workshop 2 LSTM reading the image row by row.

    Variants: ``scratch`` (random init, all trained), ``w2_finetune`` (W2
    weights, all trained), ``w2_frozen`` (W2 weights frozen, adapter + head
    trained) and ``random_frozen`` (random LSTM frozen: the control that tells
    whether the W2 weights carry anything useful beyond a random projection).
    """
    data = load_medical(res)
    set_seed(seed)
    model = RowLSTM(width=res)
    if variant.startswith("w2"):
        ck = torch.load(W2_CKPT, map_location="cpu", weights_only=False)
        rnn = {k[len("rnn."):]: v for k, v in ck["model_state"].items() if k.startswith("rnn.")}
        model.rnn.load_state_dict(rnn)
    trainable = None
    if variant.endswith("frozen"):
        for p in model.rnn.parameters():
            p.requires_grad = False
        trainable = list(model.adapter.parameters()) + list(model.head.parameters())
    meta = {"method": "RowLSTM", "variant": variant, "source": "W2 (LSTM weights)" if variant.startswith("w2")
            else "W2 architecture", "strategy": {"scratch": "from scratch", "w2_finetune": "fine-tuned",
                                                 "w2_frozen": "frozen (feature reuse)",
                                                 "random_frozen": "frozen random (control)"}[variant]}
    return fit_classifier(model, data, f"rowlstm_{variant}_r{res}_s{seed}", meta, seed, trainable=trainable)


def step_classical(res: int = 28) -> None:
    """W1 transfer: Logistic Regression, Random Forest and Gradient Boosting on pixels."""
    data = load_medical(res)
    Xtr = data.X["train"].flatten(1).numpy()
    Xv, Xt = data.X["val"].flatten(1).numpy(), data.X["test"].flatten(1).numpy()
    ytr, yv, yt = data.y["train"].numpy(), data.y["val"].numpy(), data.y["test"].numpy()
    sc = StandardScaler().fit(Xtr)
    Xtr, Xv, Xt = sc.transform(Xtr), sc.transform(Xv), sc.transform(Xt)
    models = {"lr": LogisticRegression(C=0.01, class_weight="balanced", max_iter=3000),
              "rf": RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                           n_jobs=1, random_state=42),
              "gb": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=42,
                                                   class_weight="balanced")}
    labels = {"lr": "Logistic Regression", "rf": "Random Forest", "gb": "Gradient Boosting"}
    for key, m in models.items():
        t0 = time.time()
        m.fit(Xtr, ytr)
        pv, pt = m.predict_proba(Xv)[:, 1], m.predict_proba(Xt)[:, 1]
        save_preds(f"w1_{key}_r{res}", {"method": labels[key], "source": "W1", "strategy": "method reuse",
                                        "res": res, "seed": 42, "val_auc": float(roc_auc_score(yv, pv)),
                                        "train_time_s": time.time() - t0}, yv, pv, yt, pt)
        print(f"W1 {labels[key]:20s} val AUC {roc_auc_score(yv, pv):.4f} | test AUC {roc_auc_score(yt, pt):.4f}")


PLAN = [
    ("classical", {}),
    ("ae", {}),
    *[("cnn", {"init": "ae", "seed": s}) for s in (42, 7, 99)],
    *[("cnn", {"init": "scratch", "seed": s}) for s in (42, 7, 99)],
    ("cnn", {"init": "ae", "freeze": True}),
    ("cnn", {"init": "ae", "preprocessing": "none"}),
    ("cnn", {"init": "ae", "balance": "none"}),
    ("cnn", {"init": "ae", "aug": "generic"}),
    *[("rowlstm", {"variant": v}) for v in ("w2_frozen", "random_frozen", "w2_finetune", "scratch")],
    ("anomaly", {}),
    ("gan", {}),
    ("cnn", {"init": "ae", "balance": "gan"}),
    ("cnn", {"init": "scratch", "res": 28}),
    ("cnn", {"init": "scratch", "res": 128}),
]


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description="Workshop 6 domain-transfer experiments")
    p.add_argument("--step", choices=["classical", "ae", "cnn", "rowlstm", "anomaly", "gan"])
    p.add_argument("--init", choices=["scratch", "ae"], default="ae")
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--variant", default="w2_frozen",
                   choices=["scratch", "w2_finetune", "w2_frozen", "random_frozen"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--res", type=int, default=64, choices=[28, 64, 128])
    p.add_argument("--preprocessing", choices=["medical", "none"], default="medical")
    p.add_argument("--aug", choices=["medical", "generic", "none"], default="medical")
    p.add_argument("--balance", choices=["weights", "none", "gan"], default="weights")
    p.add_argument("--gan-epochs", type=int, default=400)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--plan", action="store_true", help="run every experiment of the report")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    steps = PLAN if a.plan else [(a.step, {})]
    for step, kw in steps:
        if step == "classical":
            step_classical(**({"res": 28} | kw))
        elif step == "ae":
            res = kw.get("res", a.res)
            train_autoencoder(load_medical(res, a.preprocessing),
                              f"ae_pretrain_r{res}" + ("" if a.preprocessing == "medical" else "_noprep"))
        elif step == "cnn":
            args = {"init": a.init, "seed": a.seed, "res": a.res, "preprocessing": a.preprocessing,
                    "aug": a.aug, "balance": a.balance, "freeze": a.freeze}
            step_cnn(**kw) if a.plan else step_cnn(**args)
        elif step == "rowlstm":
            step_rowlstm(**kw) if a.plan else step_rowlstm(a.variant, a.seed, a.res)
        elif step == "anomaly":
            step_anomaly(**kw) if a.plan else step_anomaly(a.res)
        elif step == "gan":
            step_gan(epochs=a.gan_epochs) if not a.plan else step_gan()


if __name__ == "__main__":
    main()
