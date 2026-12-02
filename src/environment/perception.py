"""
Perception and representation modules reused from Workshops 1, 2 and 4.

Machine Learning - Final Project (Team 5: Multi-Agent Game Playing)

Every agent of the final project perceives the game through models trained in earlier
workshops (frozen: they are the agents' "senses", not the part that learns here):

* **W1 features** - the 16 physics-informed features of Workshop 1 (distances to the limits,
  first differences, 3-step rolling means, times to the limits), computed online from the last
  rows of the window. They feed the W4 encoder and the W1 risk-model baseline guardian.
* **W2 LSTM** - the Workshop 2 failure predictor reads the last 16 reported readings
  ``(x, x_dot, theta, theta_dot, previous action)``; its final hidden state (64-D) is a learned
  state embedding and its output a fall-risk probability (Perception).
* **W4 VAE** - the Workshop 4 beta-VAE (beta = 4, z = 2) encodes the W1 features into a
  2-D latent mean (Representation).

``Perception.compute`` returns everything in one dictionary so that the three roles and the
baselines share one forward pass per step.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from environment.physics import THETA_LIMIT, X_LIMIT  # noqa: E402
from w1.dataset import ROOT_DIR  # noqa: E402

WINDOW = 16
W2_CKPT = ROOT_DIR / "checkpoints" / "workshop2" / "model_best.pt"
W4_CKPT = ROOT_DIR / "checkpoints" / "workshop4" / "vae_best.pt"
TTL_CAP = 10.0
TAU = 0.02


class WindowBuffer:
    """Last 16 reported readings of every environment (W2 / W5 window convention).

    Row ``j`` holds the reported state at step ``j`` and the balancer action of step ``j - 1``
    (the action that is already known when the guardian decides at step ``j``).

    Args:
        n (int): Number of parallel environments.
    """

    def __init__(self, n: int) -> None:
        self.W = np.zeros((n, WINDOW, 5), dtype=np.float32)

    def reset(self, idx: np.ndarray, obs: np.ndarray) -> None:
        """Fill the windows of new episodes with their first reading (no history yet).

        Args:
            idx (np.ndarray): Environment indices (int array).
            obs (np.ndarray): First reported states ``(len(idx), 4)``.
        """
        if len(idx) == 0:
            return
        row = np.concatenate([obs, np.full((len(idx), 1), 0.5, dtype=np.float32)], axis=1)
        self.W[idx] = row[:, None, :]

    def push(self, obs: np.ndarray, prev_action: np.ndarray) -> None:
        """Append one reading per environment.

        Args:
            obs (np.ndarray): Reported states ``(n, 4)``.
            prev_action (np.ndarray): Balancer actions of the previous step (0 / 1), ``(n,)``.
        """
        self.W[:, :-1] = self.W[:, 1:]
        self.W[:, -1, :4] = obs
        self.W[:, -1, 4] = prev_action


def w1_features(W: np.ndarray) -> np.ndarray:
    """Workshop 1 features of the last row of each window (no future information).

    Args:
        W (np.ndarray): Windows ``(n, 16, 5)``.

    Returns:
        np.ndarray: ``(n, 16)`` features in the order of ``w1.features.feature_names()``.
    """
    cur, prev = W[:, -1], W[:, -2]
    x, xd, th, thd, act = cur[:, 0], cur[:, 1], cur[:, 2], cur[:, 3], cur[:, 4]
    abs_x, abs_th = np.abs(x), np.abs(th)
    x_m, th_m = X_LIMIT - abs_x, THETA_LIMIT - abs_th

    def ttl(margin: np.ndarray, approach: np.ndarray) -> np.ndarray:
        out = np.where(approach > 1e-6, margin / np.maximum(approach, 1e-6), TTL_CAP)
        return np.clip(out, 0.0, TTL_CAP)

    feats = np.stack([
        x, xd, th, thd, act, abs_x, abs_th, x_m, th_m,
        x - prev[:, 0], th - prev[:, 2], thd - prev[:, 3],
        np.abs(W[:, -3:, 2]).mean(axis=1), np.abs(W[:, -3:, 3]).mean(axis=1),
        ttl(th_m, np.sign(th) * thd), ttl(x_m, np.sign(x) * xd),
    ], axis=1)
    return feats.astype(np.float32)


class W2Encoder:
    """Frozen Workshop 2 LSTM: 64-D hidden state and fall-risk probability of a window."""

    def __init__(self, path: Path = W2_CKPT) -> None:
        from w2.model import build_model
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.model = build_model(ck["model_cfg"])
        self.model.load_state_dict(ck["model_state"])
        self.model.eval()
        self.mean = torch.as_tensor(np.asarray(ck["scaler_mean"], dtype=np.float32))
        self.scale = torch.as_tensor(np.asarray(ck["scaler_scale"], dtype=np.float32))
        self.threshold = float(ck["threshold"])

    @torch.no_grad()
    def __call__(self, W: np.ndarray):
        """Encode windows.

        Args:
            W (np.ndarray): ``(n, 16, 5)`` windows in physical units.

        Returns:
            tuple: hidden state ``(n, 64)`` and probability ``(n,)`` (NumPy).
        """
        Z = (torch.as_tensor(W) - self.mean) / self.scale
        _, (h_n, _) = self.model.rnn(Z)
        h = h_n[-1]
        p = torch.sigmoid(self.model.head(h).squeeze(-1))
        return h.numpy(), p.numpy()


class W4Encoder:
    """Frozen Workshop 4 beta-VAE encoder (posterior mean of the 2-D latent)."""

    def __init__(self, path: Path = W4_CKPT) -> None:
        from w4.autoencoder import load_checkpoint
        self.model, _, extra = load_checkpoint(path)
        self.mean = np.asarray(extra["scaler_mean"], dtype=np.float32)
        self.scale = np.asarray(extra["scaler_scale"], dtype=np.float32)

    @torch.no_grad()
    def __call__(self, F: np.ndarray) -> np.ndarray:
        """Latent means of W1 feature vectors.

        Args:
            F (np.ndarray): ``(n, 16)`` W1 features.

        Returns:
            np.ndarray: ``(n, 2)`` latent means.
        """
        mu, _ = self.model.encode(torch.as_tensor((F - self.mean) / self.scale))
        return mu.numpy()


class Perception:
    """Shared perception pipeline of the game (W1 features -> W4 latent; W2 LSTM).

    Args:
        n (int): Number of parallel environments.
        use_deep (bool): If False the W2 / W4 modules are not run (ablation "no perception").
    """

    def __init__(self, n: int, use_deep: bool = True) -> None:
        self.buf = WindowBuffer(n)
        self.use_deep = use_deep
        if use_deep:
            self.w2 = W2Encoder()
            self.w4 = W4Encoder()

    def compute(self) -> Dict[str, np.ndarray]:
        """Perception outputs for every environment.

        Returns:
            Dict[str, np.ndarray]: ``obs`` (n, 4) last reported state, ``w1`` (n, 16),
            and when enabled ``w2_h`` (n, 64), ``risk`` (n,), ``z`` (n, 2).
        """
        W = self.buf.W
        out = {"obs": W[:, -1, :4].copy(), "w1": w1_features(W)}
        if self.use_deep:
            out["w2_h"], out["risk"] = self.w2(W)
            out["z"] = self.w4(out["w1"])
        return out
