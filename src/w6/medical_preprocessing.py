"""
medical_preprocessing.py - Medical data handling for Workshop 6 (PneumoniaMNIST).

Machine Learning - Workshop 6 (Medical Domain Adaptation & Clinical Integration)

Dataset
-------
PneumoniaMNIST (MedMNIST v2, Yang et al., 2023) is the paediatric chest X-ray
collection of Kermany et al. (2018) (Guangzhou Women and Children's Medical
Center, children aged 1-5) re-split into train / validation / test and resized.
Task: binary classification, 0 = normal, 1 = pneumonia. Files (Zenodo record
10519652, CC BY 4.0) are kept in ``data/medical/`` and are NOT committed to the
repository; ``python src/w6/medical_preprocessing.py --download`` fetches them.

    split   images  pneumonia share
    train    4,708   74.2 %
    val        524   74.2 %
    test       624   62.5 %   (the original Kermany test set: different prevalence)

Preprocessing (applied identically to every split; statistics from TRAIN only)
----------------------------------------------------------------------------
1. Resolution normalisation: one of the released resolutions (28, 64, 128 px);
   64 x 64 is the default (enough detail for lung opacities, cheap on CPU).
2. X-ray contrast normalisation: per-image percentile stretching (1st-99th
   percentile -> [0, 1]), which removes exposure differences between
   radiographs, followed by CLAHE (contrast-limited adaptive histogram
   equalisation, Pizer et al., 1987; clip limit 0.01), the standard local
   contrast enhancement for chest radiographs.
3. Standardisation with the mean / std of the TRAINING images.

Medical augmentation (training only)
------------------------------------
Small rigid transformations that a real acquisition can produce: rotation
+-10 degrees (patient rotation), translation +-6 % and scale 0.92-1.08
(positioning, distance to the detector), brightness / contrast +-10 %
(exposure). Horizontal flips are NOT used: they move the heart to the right
side of the chest (dextrocardia), an anatomy the model would never see in
practice. The "generic" augmentation used in the ablation adds flips, +-30
degree rotations and strong crops.

Class imbalance (pneumonia is the MAJORITY class here: 74 % of train)
---------------------------------------------------------------------
``class_weights`` gives the positive-class weight of the BCE loss
(n_normal / n_pneumonia, i.e. < 1); the alternative is synthetic NORMAL images
from the Workshop 5 style WGAN-GP (``transfer.py --step gan``).
"""

from __future__ import annotations

import argparse
import math
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from skimage import exposure

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from w1.dataset import ROOT_DIR  # noqa: E402

DATA_DIR = ROOT_DIR / "data" / "medical"
RUNS_DIR = ROOT_DIR / "runs" / "workshop6"
FIG_DIR = RUNS_DIR / "figures"
GEN_DIR = RUNS_DIR / "generated"
CKPT_DIR = ROOT_DIR / "checkpoints" / "workshop6"

ZENODO = "https://zenodo.org/records/10519652/files/{name}?download=1"
FILES = {28: "pneumoniamnist.npz", 64: "pneumoniamnist_64.npz", 128: "pneumoniamnist_128.npz"}
SHA256 = {28: "e1792d3f03751cb101e99f19a63b3c1941436c988665f47853417b05be250cd8",
          64: "97c5a52c65a74f6c5b77a3d8b3bb8aba58276d5a1aaa3b0340d079e54f8e9756",
          128: "a03c2ecea389a0ee449ebffe1e07171ca3dab488f6e04919f94ac83f5e7af25b"}
CLASS_NAMES = ("normal", "pneumonia")
DEFAULT_RES = 64


def download(res: int = DEFAULT_RES) -> Path:
    """Download one PneumoniaMNIST file from Zenodo (if missing) and check it.

    Args:
        res (int): Image size (28, 64 or 128).

    Returns:
        Path: Local path of the ``.npz`` file.
    """
    import hashlib
    path = DATA_DIR / FILES[res]
    if not path.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        print(f"downloading {FILES[res]} ...")
        urllib.request.urlretrieve(ZENODO.format(name=FILES[res]), path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    status = "OK" if digest == SHA256[res] else "MISMATCH"
    print(f"{path.name}: sha256 {status}")
    return path


def load_raw(res: int = DEFAULT_RES) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Load the official splits as uint8 images and 0/1 labels.

    Args:
        res (int): Image size (28, 64 or 128).

    Returns:
        Dict[str, Tuple[np.ndarray, np.ndarray]]: ``{split: (images (n, H, W), labels (n,))}``.
    """
    path = DATA_DIR / FILES[res]
    if not path.exists():
        download(res)
    d = np.load(path, allow_pickle=False)
    return {s: (d[f"{s}_images"], d[f"{s}_labels"].ravel().astype(np.int64))
            for s in ("train", "val", "test")}


def contrast_normalise(images: np.ndarray, clahe: bool = True) -> np.ndarray:
    """Per-image X-ray contrast normalisation (percentile stretching + CLAHE).

    Args:
        images (np.ndarray): uint8 images (n, H, W).
        clahe (bool): Apply CLAHE after the percentile stretching.

    Returns:
        np.ndarray: float32 images in [0, 1].
    """
    out = np.empty(images.shape, dtype=np.float32)
    kernel = max(8, images.shape[-1] // 8)                 # CLAHE tile ~ 1/8 of the image
    for i, img in enumerate(images.astype(np.float32)):
        lo, hi = np.percentile(img, (1, 99))
        x = np.clip((img - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        if clahe:
            x = exposure.equalize_adapthist(x, kernel_size=kernel, clip_limit=0.01)
        out[i] = x
    return out


@dataclass
class MedicalData:
    """Preprocessed tensors of the three splits.

    Attributes:
        X (dict): split -> float32 tensor (n, 1, H, W), standardised.
        y (dict): split -> int64 tensor (n,).
        raw (dict): split -> original uint8 images (for figures and strata).
        mean, std (float): Training statistics used for the standardisation.
        res (int): Image size.
        preprocessing (str): ``"medical"`` or ``"none"``.
    """

    X: Dict[str, torch.Tensor]
    y: Dict[str, torch.Tensor]
    raw: Dict[str, np.ndarray]
    mean: float
    std: float
    res: int
    preprocessing: str

    def to_display(self, x: torch.Tensor) -> np.ndarray:
        """Undo the standardisation for plotting (values in [0, 1])."""
        return np.clip(x.numpy() * self.std + self.mean, 0.0, 1.0)


def load_medical(res: int = DEFAULT_RES, preprocessing: str = "medical") -> MedicalData:
    """Load, preprocess and standardise PneumoniaMNIST.

    Args:
        res (int): Image size.
        preprocessing (str): ``"medical"`` (percentile stretching + CLAHE) or
            ``"none"`` (only scaling to [0, 1]); the latter is the ablation.

    Returns:
        MedicalData: Tensors ready for training.
    """
    raw = load_raw(res)
    cache = DATA_DIR / "cache" / f"proc_r{res}_{preprocessing}.npz"     # CLAHE is computed once
    if cache.exists():
        c = np.load(cache, allow_pickle=False)
        proc = {s: c[s] for s in raw}
    else:
        proc = {}
        for s, (imgs, _) in raw.items():
            proc[s] = contrast_normalise(imgs) if preprocessing == "medical" else imgs.astype(np.float32) / 255.0
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **proc)
    mean, std = float(proc["train"].mean()), float(proc["train"].std())   # TRAIN statistics only
    X = {s: torch.from_numpy((v - mean) / std).unsqueeze(1) for s, v in proc.items()}
    y = {s: torch.from_numpy(raw[s][1]) for s in raw}
    return MedicalData(X, y, {s: raw[s][0] for s in raw}, mean, std, res, preprocessing)


# --------------------------------------------------------------------------- #
# Augmentation (training batches only)
# --------------------------------------------------------------------------- #
def augment_batch(x: torch.Tensor, mode: str = "medical", generator: torch.Generator | None = None
                  ) -> torch.Tensor:
    """Random geometric and photometric augmentation of a training batch.

    Args:
        x (torch.Tensor): Batch (n, 1, H, W), standardised.
        mode (str): ``"medical"`` (realistic acquisition changes, no flips),
            ``"generic"`` (adds horizontal flips, +-30 deg, strong scaling) or
            ``"none"``.
        generator (torch.Generator | None): Random generator (reproducibility).

    Returns:
        torch.Tensor: Augmented batch, same shape.
    """
    if mode == "none":
        return x
    n = x.size(0)
    rnd = lambda *s: torch.rand(*s, generator=generator)  # noqa: E731
    if mode == "medical":
        ang, shift, s_lo, s_hi, flip = 10.0, 0.06, 0.92, 1.08, False
    else:
        ang, shift, s_lo, s_hi, flip = 30.0, 0.12, 0.80, 1.20, True
    theta = (rnd(n) * 2 - 1) * math.radians(ang)
    scale = s_lo + rnd(n) * (s_hi - s_lo)
    tx, ty = (rnd(n) * 2 - 1) * shift * 2, (rnd(n) * 2 - 1) * shift * 2   # grid units span 2
    cos, sin = torch.cos(theta) / scale, torch.sin(theta) / scale
    sign = torch.where(rnd(n) < 0.5, -1.0, 1.0) if flip else torch.ones(n)
    A = torch.stack([torch.stack([cos * sign, -sin, tx], 1), torch.stack([sin * sign, cos, ty], 1)], 1)
    grid = F.affine_grid(A, x.shape, align_corners=False)
    bg = x.amin(dim=(1, 2, 3), keepdim=True)                       # pad with the darkest value
    out = F.grid_sample(x - bg, grid, align_corners=False, padding_mode="zeros") + bg
    gain = 1.0 + (rnd(n, 1, 1, 1) * 2 - 1) * 0.10                   # contrast +-10 %
    bias = (rnd(n, 1, 1, 1) * 2 - 1) * 0.10                         # brightness +-0.1 std
    return out * gain + bias


def class_weights(y: torch.Tensor) -> torch.Tensor:
    """Positive-class weight for ``BCEWithLogitsLoss`` (n_negative / n_positive).

    With 74 % pneumonia in train the weight is about 0.35: the loss of each
    pneumonia image counts less, so both classes contribute the same total.

    Args:
        y (torch.Tensor): Training labels.

    Returns:
        torch.Tensor: Scalar weight.
    """
    pos = float(y.sum())
    return torch.tensor((len(y) - pos) / max(pos, 1.0), dtype=torch.float32)


# --------------------------------------------------------------------------- #
# Image-quality strata (hidden-stratification proxies, no demographics exist)
# --------------------------------------------------------------------------- #
def quality_strata(raw_train: np.ndarray, raw: np.ndarray) -> Dict[str, np.ndarray]:
    """Exposure and contrast terciles (cut points from the TRAIN images).

    PneumoniaMNIST has no age, sex or hospital metadata, so a demographic
    fairness audit is impossible; image-acquisition strata are the proxy used
    to look for hidden stratification (Oakden-Rayner et al., 2020).

    Args:
        raw_train (np.ndarray): Raw training images (cut points).
        raw (np.ndarray): Raw images to stratify.

    Returns:
        Dict[str, np.ndarray]: ``exposure`` and ``contrast`` labels in {0, 1, 2}
        (low / medium / high).
    """
    out = {}
    for name, fn in (("exposure", lambda a: a.reshape(len(a), -1).mean(1)),
                     ("contrast", lambda a: a.reshape(len(a), -1).std(1))):
        cuts = np.quantile(fn(raw_train.astype(np.float32)), [1 / 3, 2 / 3])
        out[name] = np.digitize(fn(raw.astype(np.float32)), cuts)
    return out


def main() -> None:
    """Download / verify the files and print a dataset summary."""
    p = argparse.ArgumentParser(description="PneumoniaMNIST data handling")
    p.add_argument("--download", action="store_true", help="download the three resolutions")
    args = p.parse_args()
    for res in FILES:
        if args.download or (DATA_DIR / FILES[res]).exists():
            download(res)
    raw = load_raw(DEFAULT_RES)
    print("=" * 60)
    for s, (x, y) in raw.items():
        print(f"{s:5s}: {len(y):5d} images {x.shape[1:]} | pneumonia {y.mean():.1%} | "
              f"normal {int((y == 0).sum())}")
    d = load_medical(DEFAULT_RES)
    print(f"preprocessed: mean {d.mean:.3f} std {d.std:.3f} (train) | X train {tuple(d.X['train'].shape)}")


if __name__ == "__main__":
    main()
