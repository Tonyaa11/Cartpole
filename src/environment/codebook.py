"""
Push vocabularies of the pusher agent: GAN codebook (W5/W6) and the two ablations.

Machine Learning - Final Project (Team 5: Multi-Agent Game Playing)

The pusher does not output raw forces step by step. Like a physiotherapist or a spotter it
chooses **when** to push, **in which direction**, and **which push shape** from a vocabulary of
K waveforms of 0.64 s (32 control steps). The vocabulary is the W5 integration point:

* ``gan``     - K waveforms *generated* by the perturbation WGAN-GP of W6 (whose critic was
                warm-started from the W5 attacker's critic). 4,000 latent codes are decoded,
                peak-normalised and clustered with k-means; the generated sample nearest to each
                centroid is kept, together with its latent code. Unseen latent codes give new
                pushes for the generalisation tests.
* ``library`` - ablation "no GAN, real data": the same procedure on waveforms drawn directly
                from the hand-written perturbation library the GAN was trained on.
* ``pulse``   - ablation "no GAN, primitive": rectangular pulses of 2-32 steps.

Every waveform is normalised to a peak of 1; the game scales it by ``push_peak`` newtons, so all
vocabularies obey the same actuator limit and differ only in shape. The W6 critic gives each
waveform a realism score (higher = closer to real platform perturbations).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from w1.dataset import ROOT_DIR  # noqa: E402

PUSH_LEN = 32                 # 0.64 s at 50 Hz (the GAN's 16 samples at 25 Hz)
K_WAVES = 8
GAN_CKPT = ROOT_DIR / "checkpoints" / "workshop6" / "gan_perturbation.pt"
CODEBOOK_DIR = ROOT_DIR / "checkpoints" / "final"


def resample_50hz(w16: np.ndarray) -> np.ndarray:
    """Linear interpolation of 25 Hz waveforms (16 samples) to 50 Hz (32 samples).

    Args:
        w16 (np.ndarray): ``(n, 16)``.

    Returns:
        np.ndarray: ``(n, 32)``.
    """
    t16 = np.arange(17) * 0.04
    t32 = np.arange(PUSH_LEN) * 0.02
    W = np.concatenate([w16, np.zeros((len(w16), 1))], axis=1)
    return np.stack([np.interp(t32, t16, row) for row in W]).astype(np.float32)


def to_25hz(w32: np.ndarray) -> np.ndarray:
    """Inverse of :func:`resample_50hz` (every other sample), for the W6 critic.

    Args:
        w32 (np.ndarray): ``(n, 32)``.

    Returns:
        np.ndarray: ``(n, 16)``.
    """
    return w32[:, ::2]


def peak_normalise(w: np.ndarray) -> np.ndarray:
    """Scale every waveform to a peak of 1, with its largest lobe positive.

    Args:
        w (np.ndarray): ``(n, L)``.

    Returns:
        np.ndarray: ``(n, L)``.
    """
    idx = np.abs(w).argmax(axis=1)
    peak = w[np.arange(len(w)), idx]
    return (w / np.where(np.abs(peak) < 1e-9, 1.0, peak)[:, None]).astype(np.float32)


def _prototypes(W: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Indices of the samples nearest to k-means centroids (one per cluster).

    Args:
        W (np.ndarray): Candidate waveforms ``(n, L)``.
        k (int): Number of prototypes.
        seed (int): k-means seed.

    Returns:
        np.ndarray: ``(k,)`` indices into ``W``, ordered by duration of the waveform.
    """
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits
    # one thread: OpenMP k-means spins for minutes when the cores are busy with other runs
    with threadpool_limits(limits=1):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(W)
    idx = np.array([np.argmin(((W - c) ** 2).sum(axis=1)) for c in km.cluster_centers_])
    # order by "duration" (first sample after which |w| stays below 5 %)
    dur = [np.max(np.nonzero(np.abs(W[i]) > 0.05)[0]) for i in idx]
    return idx[np.argsort(dur)]


def load_generator():
    """The W6 perturbation generator (W5-critic warm start) in eval mode.

    Returns:
        torch.nn.Module: Generator mapping ``z (n, 32)`` to ``(n, 1, 16)`` in [-1, 1].
    """
    from w6.gan_models import Generator
    G = Generator(out_channels=1)
    G.load_state_dict(torch.load(GAN_CKPT, map_location="cpu", weights_only=False)["generator"])
    G.eval()
    return G


@torch.no_grad()
def gan_waveforms(n: int, seed: int) -> Dict[str, np.ndarray]:
    """Decode ``n`` random latent codes of the perturbation GAN.

    Args:
        n (int): Number of samples.
        seed (int): Seed of the latent codes.

    Returns:
        Dict[str, np.ndarray]: ``z`` (n, 32), ``raw16`` (n, 16) generator output (m/s^2 / 3),
        ``waves`` (n, 32) peak-normalised 50 Hz waveforms.
    """
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, 32, generator=g)
    raw = load_generator()(z).squeeze(1).numpy()
    return {"z": z.numpy(), "raw16": raw, "waves": peak_normalise(resample_50hz(raw))}


def realism(w32: np.ndarray) -> np.ndarray:
    """W6 critic score of peak-normalised waveforms placed at a 1.5 m/s^2 peak.

    Args:
        w32 (np.ndarray): ``(n, 32)`` waveforms.

    Returns:
        np.ndarray: ``(n,)`` critic scores (compare with the library's 10th percentile).
    """
    from w6.adversarial import critic_realism
    return critic_realism(to_25hz(w32) * 1.5)


def build_codebook(mode: str, k: int = K_WAVES, seed: int = 0) -> Dict[str, np.ndarray]:
    """Build one push vocabulary.

    Args:
        mode (str): ``gan``, ``library`` or ``pulse``.
        k (int): Number of waveforms.
        seed (int): Seed.

    Returns:
        Dict[str, np.ndarray]: ``waves`` (k, 32) peak 1; ``impulse`` (k,) area in
        "peak x seconds"; ``realism`` (k,) W6-critic scores; for ``gan`` also ``z`` (k, 32).
    """
    if mode == "gan":
        d = gan_waveforms(4000, seed)
        idx = _prototypes(d["waves"], k, seed)
        out = {"waves": d["waves"][idx], "z": d["z"][idx]}
    elif mode == "library":
        from w6.adversarial import perturbation_library
        W = peak_normalise(resample_50hz(perturbation_library(4000, seed=seed)))
        idx = _prototypes(W, k, seed)
        out = {"waves": W[idx]}
    elif mode == "pulse":
        durs = np.array([2, 4, 6, 8, 12, 16, 24, 32])[:k]
        W = np.zeros((len(durs), PUSH_LEN), dtype=np.float32)
        for i, d in enumerate(durs):
            W[i, :d] = 1.0
        out = {"waves": W}
    else:
        raise ValueError(mode)
    out["impulse"] = np.abs(out["waves"]).sum(axis=1) * 0.02
    out["realism"] = realism(out["waves"])
    return out


def get_codebook(mode: str, k: int = K_WAVES, seed: int = 0) -> Dict[str, np.ndarray]:
    """Cached codebook (``checkpoints/final/codebook_<mode>.npz``), built on first use.

    Args:
        mode (str): ``gan``, ``library`` or ``pulse``.
        k (int): Number of waveforms.
        seed (int): Seed.

    Returns:
        Dict[str, np.ndarray]: See :func:`build_codebook`.
    """
    CODEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    f = CODEBOOK_DIR / f"codebook_{mode}.npz"
    if not f.exists():
        np.savez(f, **build_codebook(mode, k, seed))
    d = np.load(f)
    return {key: d[key] for key in d.files}
