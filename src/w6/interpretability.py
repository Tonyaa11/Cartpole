"""
interpretability.py - Grad-CAM, occlusion maps and explanation checks (Workshop 6).

Machine Learning - Workshop 6 (Medical Domain Adaptation & Clinical Integration)

Explanation methods
-------------------
* Grad-CAM (Selvaraju et al., 2017) on the last convolutional layer of
  PneumoCNN (8 x 8 map for 64 x 64 inputs, before the last pooling):
      alpha_k = mean_ij d y / d A_k(i, j),   L = ReLU( sum_k alpha_k A_k )
  where y is the logit of the PREDICTED class (the pneumonia logit for a
  pneumonia prediction, its negative for a normal prediction), up-sampled to
  the image size.
* Occlusion sensitivity (Zeiler & Fergus, 2014): a 12 x 12 patch at the image
  mean slides with stride 4; the map is the drop of the predicted-class
  probability. Model-agnostic, so it cross-checks Grad-CAM.

Explanation checks (do the maps deserve trust?)
-----------------------------------------------
* Faithfulness - deletion curve (Petsiuk et al., 2018): pixels are removed in
  order of decreasing saliency (replaced by a blurred copy of the image) and
  the predicted-class probability is tracked; a faithful map makes it fall
  fast (low area under the curve). Compared with a random ordering.
* Sanity check - model randomisation (Adebayo et al., 2018): the weights of the
  last block and the head are re-initialised; if the Grad-CAM map barely
  changes (high rank correlation), the map does not depend on what the model
  learned.
* Anatomical plausibility proxy: share of the map in the outer 12 % border
  band of the image (labels, markers, collimation edges, arms; never lung
  parenchyma). Lung masks are not available for PneumoniaMNIST, so this is a
  coarse, conservative proxy; the qualitative review of 15 cases complements it.

Usage
-----
    python src/w6/interpretability.py                 # explains the selected model
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from w6.models import PneumoCNN  # noqa: E402

BORDER = 0.12


def target_layer(model: PneumoCNN) -> nn.Module:
    """Last ReLU of the last convolutional block (before its max pooling)."""
    return model.encoder.blocks[-1][5]


def gradcam(model: PneumoCNN, x: torch.Tensor, batch: int = 64) -> np.ndarray:
    """Grad-CAM maps of the predicted class, normalised to [0, 1] per image.

    Args:
        model (PneumoCNN): Trained classifier (put in eval mode here).
        x (torch.Tensor): Images (n, 1, H, W), standardised.
        batch (int): Images per backward pass.

    Returns:
        np.ndarray: Maps (n, H, W).
    """
    model.eval()
    store = {}
    handle = target_layer(model).register_forward_hook(lambda m, i, o: store.__setitem__("A", o))
    maps = []
    try:
        for s in range(0, len(x), batch):
            xb = x[s:s + batch].clone().requires_grad_(False)
            logit = model(xb)
            sign = torch.where(logit >= 0, 1.0, -1.0)           # explain the predicted class
            A = store["A"]
            grads = torch.autograd.grad((sign * logit).sum(), A)[0]
            w = grads.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((w * A).sum(1, keepdim=True))
            cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
            cam = cam - cam.amin(dim=(1, 2), keepdim=True)
            cam = cam / cam.amax(dim=(1, 2), keepdim=True).clamp_min(1e-8)
            maps.append(cam.detach().numpy())
    finally:
        handle.remove()
    return np.concatenate(maps)


@torch.no_grad()
def predicted_class_prob(model: PneumoCNN, x: torch.Tensor, pred: torch.Tensor) -> np.ndarray:
    """Probability of a fixed class (``pred``: 1 pneumonia, 0 normal) for each image."""
    model.eval()
    p = torch.cat([torch.sigmoid(model(x[s:s + 256])) for s in range(0, len(x), 256)])
    return torch.where(pred.bool(), p, 1 - p).numpy()


@torch.no_grad()
def occlusion(model: PneumoCNN, x: torch.Tensor, patch: int = 12, stride: int = 4) -> np.ndarray:
    """Occlusion-sensitivity maps (drop of the predicted-class probability).

    Args:
        model (PneumoCNN): Trained classifier.
        x (torch.Tensor): Images (n, 1, H, W).
        patch (int): Occluding square size (pixels).
        stride (int): Step between patch positions.

    Returns:
        np.ndarray: Maps (n, H, W) normalised to [0, 1] (0 = no effect).
    """
    model.eval()
    H, W = x.shape[-2:]
    pos = [(i, j) for i in range(0, H - patch + 1, stride) for j in range(0, W - patch + 1, stride)]
    out = []
    for img in x:
        p0 = torch.sigmoid(model(img[None]))[0]
        cls = (p0 >= 0.5).float()
        batch = img.repeat(len(pos), 1, 1, 1)
        for k, (i, j) in enumerate(pos):
            batch[k, :, i:i + patch, j:j + patch] = 0.0                 # 0 = training mean
        p = torch.cat([torch.sigmoid(model(batch[s:s + 256])) for s in range(0, len(batch), 256)])
        drop = (torch.where(cls.bool(), p0 - p, p - p0)).clamp_min(0).numpy()
        heat, cnt = np.zeros((H, W)), np.zeros((H, W))
        for k, (i, j) in enumerate(pos):
            heat[i:i + patch, j:j + patch] += drop[k]
            cnt[i:i + patch, j:j + patch] += 1
        heat = heat / np.maximum(cnt, 1)
        out.append(heat / max(heat.max(), 1e-8))
    return np.stack(out)


def blur(x: torch.Tensor, k: int = 9) -> torch.Tensor:
    """Strong box blur used as the 'removed information' baseline."""
    w = torch.ones(1, 1, k, k) / (k * k)
    return F.conv2d(F.pad(x, (k // 2,) * 4, mode="replicate"), w)


@torch.no_grad()
def deletion_auc(model: PneumoCNN, x: torch.Tensor, saliency: np.ndarray, steps: int = 20,
                 seed: int = 0) -> Dict[str, np.ndarray]:
    """Deletion curves for a saliency ordering and a random ordering.

    Args:
        model (PneumoCNN): Trained classifier.
        x (torch.Tensor): Images (n, 1, H, W).
        saliency (np.ndarray): Maps (n, H, W).
        steps (int): Number of deletion steps (each removes 1/steps of the pixels).
        seed (int): Seed of the random ordering.

    Returns:
        Dict[str, np.ndarray]: per-image area under the curve for ``saliency``
        and ``random`` orderings, and the mean curves.
    """
    model.eval()
    n, _, H, W = x.shape
    p0 = torch.sigmoid(model(x))
    pred = (p0 >= 0.5).float()
    base = blur(x)
    rng = np.random.default_rng(seed)
    res = {}
    for name, order in (("saliency", np.argsort(-saliency.reshape(n, -1), axis=1)),
                        ("random", np.argsort(rng.random((n, H * W)), axis=1))):
        curves = []
        for s in range(steps + 1):
            k = int(round(s / steps * H * W))
            mask = torch.zeros(n, H * W)
            if k:
                mask.scatter_(1, torch.as_tensor(order[:, :k]), 1.0)
            mask = mask.view(n, 1, H, W)
            xs = x * (1 - mask) + base * mask
            p = torch.sigmoid(model(xs))
            curves.append(torch.where(pred.bool(), p, 1 - p).numpy())
        C = np.stack(curves, axis=1)                                   # (n, steps + 1)
        res[f"{name}_auc"] = np.trapezoid(C, dx=1.0 / steps, axis=1)
        res[f"{name}_curve"] = C.mean(axis=0)
    return res


def randomisation_check(model: PneumoCNN, x: torch.Tensor, seed: int = 0) -> np.ndarray:
    """Rank correlation between Grad-CAM of the trained and a partly randomised model.

    The last convolutional block and the head are re-initialised (cascading
    randomisation from the top, Adebayo et al., 2018).

    Returns:
        np.ndarray: Spearman correlation per image (near 0 = the explanation
        depends on the learned weights, as it should).
    """
    import copy
    torch.manual_seed(seed)
    rnd = copy.deepcopy(model)
    for m in list(rnd.encoder.blocks[-1].modules()) + list(rnd.head.modules()):
        if hasattr(m, "reset_parameters") and m is not rnd.encoder.blocks[-1]:
            m.reset_parameters()
    a, b = gradcam(model, x), gradcam(rnd, x)
    return np.array([spearmanr(a[i].ravel(), b[i].ravel())[0] for i in range(len(x))])


def border_fraction(maps: np.ndarray, band: float = BORDER) -> np.ndarray:
    """Share of each saliency map that falls in the outer border band of the image."""
    n, H, W = maps.shape
    bh, bw = int(round(band * H)), int(round(band * W))
    inner = np.zeros((H, W), bool)
    inner[bh:H - bh, bw:W - bw] = True
    tot = maps.reshape(n, -1).sum(1).clip(1e-8)
    return maps[:, ~inner].sum(1) / tot


def select_cases(y: np.ndarray, p: np.ndarray, thr: float, n_tp: int = 5, n_tn: int = 4,
                 n_fp: int = 3, n_fn: int = 3) -> List[dict]:
    """Deterministic selection of 15 test cases for the qualitative review.

    True positives / negatives: spread over the confidence range (quantiles),
    false positives / negatives: the most confident errors (the dangerous ones).

    Returns:
        List[dict]: ``index``, ``outcome`` (TP/TN/FP/FN), ``label``, ``prob``.
    """
    pred = p >= thr
    cases = []
    for name, mask, k, mode in (("TP", pred & (y == 1), n_tp, "spread"), ("TN", ~pred & (y == 0), n_tn, "spread"),
                                ("FP", pred & (y == 0), n_fp, "worst"), ("FN", ~pred & (y == 1), n_fn, "worst")):
        idx = np.flatnonzero(mask)
        if not len(idx):
            continue
        if mode == "worst":                       # most confident errors
            conf = p[idx] if name == "FP" else 1 - p[idx]
            chosen = idx[np.argsort(-conf)[:k]]
        else:                                     # spread over confidence
            order = idx[np.argsort(p[idx])]
            chosen = order[np.linspace(0, len(order) - 1, k).round().astype(int)]
        cases += [{"index": int(i), "outcome": name, "label": int(y[i]), "prob": float(p[i])} for i in chosen]
    return cases
