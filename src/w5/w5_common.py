"""
w5_common.py - Shared data, paths and domain metrics for Workshop 5 (GANs).

Machine Learning - Workshop 5 (Generative Adversarial Networks)

What is generated
-----------------
The generative models learn the distribution of the SAME samples the Workshop 2
LSTM reads: a past-only window of 16 consecutive steps of one episode, each step
being (x, x_dot, theta, theta_dot, action), together with its label (1 = the
episode fails within the next five steps). A synthetic sample is therefore a
labelled 16 x 5 window that can be appended directly to the Workshop 2 training
set (data-augmentation experiment).

Only FULL windows (16 real steps, rows with t >= 15) of the TRAINING episodes of
``data/splits.json`` are used to train the GANs; validation windows select the
best generator and test windows are used once for the final quality metrics.

GAN space
---------
Each of the five channels is min-max scaled to [-1, 1] with the training ranges
(the generator ends with Tanh). The label is a sixth channel, constant over the
16 steps (+1 = danger, -1 = safe), so the discriminator sees the window and its
label together. ``to_gan_space`` / ``from_gan_space`` convert between physical
units and this space.

Domain metrics (used by ``evaluate_gan.py`` and by the training loop)
---------------------------------------------------------------------
* Physics residual: CartPole is deterministic, s_{t+1} = f(s_t, a_t) (the same
  equations as ``src/w3/env.py``). Real windows satisfy it to ~1e-7, so the
  residual of a generated window measures how physically plausible it is.
* Frechet distance in the feature space of the frozen Workshop 2 LSTM (the
  analogue of FID, which uses the Inception network for images).
* Precision / recall of the generated distribution (Kynkaanniemi et al., 2019):
  low recall = mode collapse, low precision = unrealistic samples.
* Inception-style score with the Workshop 2 classifier and label consistency
  (does the Workshop 2 model agree with the label the generator wrote?).
"""

from __future__ import annotations

import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from scipy import linalg
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from w1.dataset import ROOT_DIR, SEED, load_raw, load_splits  # noqa: E402
from w2.sequences import build_all_partitions  # noqa: E402
from w3.env import (FORCE_MAG, GRAVITY, HALF_POLE_LENGTH, MASS_POLE,  # noqa: E402
                    POLE_MASS_LENGTH, TAU, TOTAL_MASS)

# --------------------------------------------------------------------------- #
# Paths and constants
# --------------------------------------------------------------------------- #
RUNS_DIR = ROOT_DIR / "runs" / "workshop5"
FIG_DIR = RUNS_DIR / "figures"
GEN_DIR = RUNS_DIR / "generated"
SAMPLES_DIR = RUNS_DIR / "samples"
CKPT_DIR = ROOT_DIR / "checkpoints" / "workshop5"
W2_CKPT = ROOT_DIR / "checkpoints" / "workshop2" / "model_best.pt"

WINDOW = 16                       # steps per window (as in Workshop 2)
CHANNELS = ("x", "x_dot", "theta", "theta_dot", "action")
N_FEAT = len(CHANNELS)            # 5 physical channels; the label is channel 6
GAN_SEEDS = (42, 7, 99)           # training seeds of the generative models
MODEL_NAMES = {"vanilla": "Vanilla GAN", "wgan": "WGAN-GP", "cwgan": "Conditional WGAN-GP"}


def set_seed(seed: int = SEED) -> None:
    """Fix the Python, NumPy and PyTorch random seeds.

    Args:
        seed (int): Seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_json(obj: dict, path: Path) -> None:
    """Write a JSON file (creating its folder).

    Args:
        obj (dict): JSON-serialisable object.
        path (Path): Output path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def load_json(path: Path) -> dict:
    """Read a JSON file.

    Args:
        path (Path): Input path.

    Returns:
        dict: Parsed content.
    """
    return json.loads(Path(path).read_text())


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
@dataclass
class WindowSet:
    """Full 16-step windows of one partition, in physical units.

    Attributes:
        X (np.ndarray): Windows (n, 16, 5): x, x_dot, theta, theta_dot, action.
        y (np.ndarray): Labels (n,), 1 = failure within five steps.
    """

    X: np.ndarray
    y: np.ndarray


@dataclass
class W5Data:
    """Windows of the three partitions plus the scalers that relate them.

    Attributes:
        train, val, test (WindowSet): Full windows of each partition.
        w2_mean, w2_scale (np.ndarray): Workshop 2 z-score statistics (train).
        lo, hi (np.ndarray): Per-channel minimum / maximum on TRAIN (GAN scaling).
        parts (dict): Complete Workshop 2 partitions ``{name: (X, lengths, y)}``
            (z-scored, all window lengths) for the augmentation experiment.
    """

    train: WindowSet
    val: WindowSet
    test: WindowSet
    w2_mean: np.ndarray
    w2_scale: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    parts: dict

    def __getitem__(self, name: str) -> WindowSet:
        """Access a partition by name (``data["train"]``)."""
        return getattr(self, name)


def load_w5_data() -> W5Data:
    """Build the Workshop 2 windows and keep the full ones in physical units.

    The windows come from ``src/w2/sequences.py`` with the Workshop 2 settings
    (window 16, raw features, scaler fitted on the training episodes), so the
    generated samples live in exactly the space of the Workshop 2 model.

    Returns:
        W5Data: Windows of every partition and the scaling statistics.
    """
    df = load_raw()
    parts, scaler = build_all_partitions(df, load_splits(), window=WINDOW, mode="raw")
    mean = scaler.mean_.astype(np.float32)
    scale = scaler.scale_.astype(np.float32)
    sets = {}
    for name, (X, lengths, y) in parts.items():
        full = lengths == WINDOW
        Xr = X[full] * scale + mean                      # back to physical units
        Xr[..., 4] = np.round(Xr[..., 4])                # action exactly 0 / 1
        sets[name] = WindowSet(Xr.astype(np.float32), y[full].astype(np.float32))
    flat = sets["train"].X.reshape(-1, N_FEAT)
    lo, hi = flat.min(0), flat.max(0)
    return W5Data(sets["train"], sets["val"], sets["test"], mean, scale, lo, hi, parts)


def to_gan_space(X: np.ndarray, y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Physical windows + labels -> GAN tensor layout (n, 6, 16) in [-1, 1].

    Args:
        X (np.ndarray): Windows (n, 16, 5) in physical units.
        y (np.ndarray): Labels (n,) in {0, 1}.
        lo, hi (np.ndarray): Per-channel training range.

    Returns:
        np.ndarray: Array (n, 6, 16), channels first (Conv1d layout).
    """
    Z = 2.0 * (X - lo) / (hi - lo) - 1.0
    lab = np.repeat((2.0 * y - 1.0)[:, None, None], WINDOW, axis=1)   # (n, 16, 1)
    return np.concatenate([Z, lab], axis=2).transpose(0, 2, 1).astype(np.float32)


def from_gan_space(G: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """GAN output (n, 6, 16) -> physical windows (n, 16, 5) and labels (n,).

    The action channel is rounded to {0, 1} (it is a discrete choice) and the
    label is the sign of the time-average of the label channel.

    Args:
        G (np.ndarray): Generated array, channels first.
        lo, hi (np.ndarray): Per-channel training range.

    Returns:
        Tuple[np.ndarray, np.ndarray]: Windows and labels.
    """
    G = np.asarray(G).transpose(0, 2, 1)                 # (n, 16, 6)
    X = (G[..., :N_FEAT] + 1.0) / 2.0 * (hi - lo) + lo
    X[..., 4] = (X[..., 4] >= 0.5).astype(np.float32)
    y = (G[..., N_FEAT].mean(axis=1) > 0).astype(np.float32)
    return X.astype(np.float32), y


def to_w2_space(X: np.ndarray, data: W5Data) -> np.ndarray:
    """Physical windows -> the z-scored inputs of the Workshop 2 LSTM.

    Args:
        X (np.ndarray): Windows (n, 16, 5) in physical units.
        data (W5Data): Holds the Workshop 2 scaler statistics.

    Returns:
        np.ndarray: Windows (n, 16, 5), float32.
    """
    return ((X - data.w2_mean) / data.w2_scale).astype(np.float32)


# --------------------------------------------------------------------------- #
# Physics residual (CartPole dynamics, vectorised)
# --------------------------------------------------------------------------- #
def dynamics_batch(S: np.ndarray, A: np.ndarray) -> np.ndarray:
    """One Euler step of the cart-pole for many states at once.

    Same equations as ``w3.env.cartpole_dynamics`` (Gymnasium CartPole-v1).

    Args:
        S (np.ndarray): States (..., 4).
        A (np.ndarray): Actions (...) in {0, 1}.

    Returns:
        np.ndarray: Next states (..., 4).
    """
    x, x_dot, th, th_dot = (S[..., i].astype(np.float64) for i in range(4))
    force = np.where(A >= 0.5, FORCE_MAG, -FORCE_MAG)
    cos_t, sin_t = np.cos(th), np.sin(th)
    temp = (force + POLE_MASS_LENGTH * th_dot ** 2 * sin_t) / TOTAL_MASS
    th_acc = (GRAVITY * sin_t - cos_t * temp) / (
        HALF_POLE_LENGTH * (4.0 / 3.0 - MASS_POLE * cos_t ** 2 / TOTAL_MASS))
    x_acc = temp - POLE_MASS_LENGTH * th_acc * cos_t / TOTAL_MASS
    return np.stack([x + TAU * x_dot, x_dot + TAU * x_acc,
                     th + TAU * th_dot, th_dot + TAU * th_acc], axis=-1)


def physics_residual(X: np.ndarray, step_scale: np.ndarray) -> np.ndarray:
    """Violation of the CartPole dynamics inside each window.

    For every transition t -> t+1 the predicted next state f(s_t, a_t) is
    compared with the window's own s_{t+1}. The error of each state variable is
    divided by the typical size of a REAL one-step change of that variable, so a
    residual of 0.1 means "10 % of a normal step".

    Args:
        X (np.ndarray): Windows (n, 16, 5) in physical units.
        step_scale (np.ndarray): Mean |s_{t+1} - s_t| per variable on real data (4,).

    Returns:
        np.ndarray: Mean normalised residual per window (n,).
    """
    S, A = X[..., :4], X[..., 4]
    pred = dynamics_batch(S[:, :-1], A[:, :-1])
    err = np.abs(pred - S[:, 1:]) / step_scale
    return err.mean(axis=(1, 2))


def step_scale_of(X: np.ndarray) -> np.ndarray:
    """Typical one-step change of each state variable on real windows.

    Args:
        X (np.ndarray): Real windows (n, 16, 5).

    Returns:
        np.ndarray: Mean |s_{t+1} - s_t| per variable (4,).
    """
    return np.abs(np.diff(X[..., :4], axis=1)).mean(axis=(0, 1))


# --------------------------------------------------------------------------- #
# Frozen Workshop 2 features (for the Frechet distance)
# --------------------------------------------------------------------------- #
class W2Features:
    """Frozen Workshop 2 LSTM used as a feature extractor (FID-style).

    The final hidden state of the last LSTM layer (64-D) is the representation
    that the Workshop 2 head uses to decide "danger"; the second output is that
    decision as a probability.
    """

    def __init__(self, path: Path = W2_CKPT) -> None:
        """Load the checkpoint.

        Args:
            path (Path): Workshop 2 checkpoint (weights + scaler + threshold).
        """
        from w2.model import build_model
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.model = build_model(ckpt["model_cfg"])
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        self.mean = np.asarray(ckpt["scaler_mean"], dtype=np.float32)
        self.scale = np.asarray(ckpt["scaler_scale"], dtype=np.float32)
        self.threshold = float(ckpt["threshold"])

    @torch.no_grad()
    def __call__(self, X: np.ndarray, batch_size: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
        """Hidden state and danger probability of full windows.

        Args:
            X (np.ndarray): Windows (n, 16, 5) in physical units.
            batch_size (int): Inference batch size.

        Returns:
            Tuple[np.ndarray, np.ndarray]: Features (n, 64) and probabilities (n,).
        """
        Z = ((X - self.mean) / self.scale).astype(np.float32)
        feats, probs = [], []
        for s in range(0, len(Z), batch_size):
            _, (h_n, _) = self.model.rnn(torch.as_tensor(Z[s:s + batch_size]))
            h = h_n[-1]
            feats.append(h.numpy())
            probs.append(torch.sigmoid(self.model.head(h).squeeze(-1)).numpy())
        return np.concatenate(feats), np.concatenate(probs)


def frechet_distance(F1: np.ndarray, F2: np.ndarray) -> float:
    """Frechet distance between two Gaussians fitted to feature sets.

    FD = ||mu1 - mu2||^2 + Tr(S1 + S2 - 2 (S1 S2)^(1/2))  (Heusel et al., 2017).

    Args:
        F1, F2 (np.ndarray): Feature matrices (n1, d) and (n2, d).

    Returns:
        float: Frechet distance (0 = identical first two moments).
    """
    mu1, mu2 = F1.mean(0), F2.mean(0)
    s1, s2 = np.cov(F1, rowvar=False), np.cov(F2, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2)          # matrix square root (scipy)
    if np.iscomplexobj(covmean):             # tiny imaginary parts from round-off
        covmean = covmean.real
    return float(np.sum((mu1 - mu2) ** 2) + np.trace(s1 + s2 - 2.0 * covmean))


def precision_recall_manifold(real: np.ndarray, fake: np.ndarray, k: int = 5) -> Dict[str, float]:
    """Improved precision and recall of a generative model (Kynkaanniemi et al., 2019).

    Each set is approximated by the union of k-NN balls around its points.
    Precision = share of generated samples inside the real manifold (realism);
    recall = share of real samples inside the generated manifold (coverage, so a
    mode-collapsed generator has low recall).

    Args:
        real (np.ndarray): Real features (n, d).
        fake (np.ndarray): Generated features (m, d).
        k (int): Neighbourhood size.

    Returns:
        Dict[str, float]: ``precision`` and ``recall`` in [0, 1].
    """
    def radii(F: np.ndarray) -> np.ndarray:
        nn_ = NearestNeighbors(n_neighbors=k + 1).fit(F)
        return nn_.kneighbors(F)[0][:, -1]            # distance to the k-th neighbour

    def covered(query: np.ndarray, ref: np.ndarray, r_ref: np.ndarray) -> np.ndarray:
        # query point q is covered if ||q - r|| <= radius(r) for SOME reference r
        out = np.zeros(len(query), dtype=bool)
        for s in range(0, len(query), 512):                     # chunks keep memory low
            d = np.sqrt(((query[s:s + 512, None, :] - ref[None, :, :]) ** 2).sum(-1))
            out[s:s + 512] = (d <= r_ref[None, :]).any(axis=1)
        return out

    r_real, r_fake = radii(real), radii(fake)
    return {"precision": float(covered(fake, real, r_real).mean()),
            "recall": float(covered(real, fake, r_fake).mean())}


def inception_style_score(p: np.ndarray, eps: float = 1e-12) -> float:
    """Inception Score computed with the Workshop 2 classifier instead of Inception.

    IS = exp( E_x KL( p(y|x) || p(y) ) )  (Salimans et al., 2016). With a binary
    classifier it lies in [1, 2]: 1 when every sample gets the same prediction,
    2 when predictions are confident AND both classes are equally frequent.
    Because danger windows are rare (about 5 %), the real data itself scores
    close to 1; the value is only meaningful compared with the real windows.

    Args:
        p (np.ndarray): Danger probability of each sample (n,).
        eps (float): Numerical floor.

    Returns:
        float: Inception-style score.
    """
    P = np.clip(np.stack([1.0 - p, p], axis=1), eps, 1.0)
    marg = P.mean(axis=0, keepdims=True)
    kl = (P * (np.log(P) - np.log(marg))).sum(axis=1)
    return float(np.exp(kl.mean()))
