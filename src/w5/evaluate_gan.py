"""
evaluate_gan.py - Generation-quality metrics for the Workshop 5 generators.

Machine Learning - Workshop 5 (Generative Adversarial Networks)

Every generator is compared with the REAL TEST windows (never used for training
or model selection). 5,000 samples are drawn from each generator with a fixed
seed. Two reference rows give the scale of every metric:

* "Real (train windows)": 5,000 real training windows. This is the noise floor,
  i.e. what a perfect generator would score.
* "Shuffled steps (control)": each of the 16 steps is taken from a DIFFERENT
  random training window. It has the exact marginal distribution of real data
  but no temporal structure, so it shows what "realistic values, wrong
  dynamics" looks like in every metric.

Metrics (see the report, Section IV)
------------------------------------
fd             Frechet distance in the frozen Workshop 2 LSTM feature space (FID analogue)
precision      share of generated samples inside the real manifold (realism)
recall         share of real samples covered by the generated manifold (diversity)
c2st_auc       classifier two-sample test: ROC-AUC of a gradient-boosting model
               trained to tell real from generated (0.5 = indistinguishable)
physics        median physics residual (error of s_{t+1} = f(s_t, a_t), in units
               of a typical real step) and share of windows below 0.25
danger_share   share of windows labelled "failure within 5 steps" (real: ~5 %)
label_auc      how well the Workshop 2 model's probability agrees with the label
               the generator wrote (ROC-AUC)
is_w2          Inception-style score with the Workshop 2 classifier
corr_gap       Frobenius distance between the 5x5 channel-correlation matrices
acf_gap        mean |lag-1 autocorrelation difference| over the 4 state variables
nn_ratio       median distance of a sample to its nearest TRAINING window divided
               by the same median for real test windows (<< 1 = memorisation)
dup_ratio      within-set nearest-neighbour distance relative to real (<< 1 = mode collapse)

Outputs: ``runs/workshop5/quality_results.json`` and the 5,000-sample sets
``runs/workshop5/samples/generated_<model>.npz`` (visual evidence and the input
of ``augment_and_retrain.py``).

Usage
-----
    python src/w5/evaluate_gan.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from w5.gan import NOISE_DIM, ConditionalGenerator, Generator  # noqa: E402
from w5.w5_common import (CKPT_DIR, MODEL_NAMES, RUNS_DIR, SAMPLES_DIR, W2Features,  # noqa: E402
                          frechet_distance, from_gan_space, inception_style_score,
                          load_json, load_w5_data, physics_residual,
                          precision_recall_manifold, save_json, step_scale_of, to_gan_space)

N_SAMPLES = 5000      # generated samples per model (the brief asks 1,000-10,000)
SAMPLE_SEED = 2026    # noise seed of the evaluation samples
PR_SUBSET = 3000      # points used by the precision / recall estimate (speed)


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #
def load_generator(path: Path):
    """Load a generator checkpoint written by ``train_gan.py``.

    Args:
        path (Path): Checkpoint file.

    Returns:
        Tuple[nn.Module, dict]: Generator in eval mode and the checkpoint dict.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    gen = ConditionalGenerator() if ckpt["conditional"] else Generator()
    gen.load_state_dict(ckpt["generator"])
    gen.eval()
    return gen, ckpt


@torch.no_grad()
def sample(path: Path, n: int = N_SAMPLES, seed: int = SAMPLE_SEED,
           danger_only: bool = False) -> np.ndarray:
    """Draw ``n`` windows (GAN space) from a saved generator.

    Args:
        path (Path): Generator checkpoint.
        n (int): Number of samples.
        seed (int): Noise seed (reproducible samples).
        danger_only (bool): Conditional model only: request label "danger" for
            every sample (targeted minority oversampling).

    Returns:
        np.ndarray: Generated windows (n, 6, 16).
    """
    gen, ckpt = load_generator(path)
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, NOISE_DIM, generator=g)
    if ckpt["conditional"]:
        if danger_only:
            lab = torch.ones(n)
        else:   # labels drawn with the real share of danger windows
            lab = torch.where(torch.rand(n, generator=g) < ckpt["pos_rate"], 1.0, -1.0)
        return gen(z, lab).numpy()
    return gen(z).numpy()


def shuffled_steps(X: np.ndarray, y: np.ndarray, n: int, seed: int = 0):
    """Negative control: every time step comes from a different random window.

    Args:
        X (np.ndarray): Real windows (m, 16, 5).
        y (np.ndarray): Their labels (m,).
        n (int): Number of control windows.
        seed (int): Random seed.

    Returns:
        Tuple[np.ndarray, np.ndarray]: Control windows and labels (label of the
        window that provided the last step).
    """
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(X), size=(n, X.shape[1]))
    return X[idx, np.arange(X.shape[1])[None, :]], y[idx[:, -1]]


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def c2st_auc(real_g: np.ndarray, fake_g: np.ndarray, seed: int = 0) -> float:
    """Classifier two-sample test (Lopez-Paz & Oquab, 2017).

    A gradient-boosting classifier is trained to separate real from generated
    windows (flattened GAN-space values, 5-fold cross-validation). ROC-AUC 0.5
    means the classifier cannot tell them apart; 1.0 means trivially separable.

    Args:
        real_g (np.ndarray): Real windows in GAN space (n, 6, 16).
        fake_g (np.ndarray): Generated windows in GAN space (m, 6, 16).
        seed (int): Seed of the folds and the classifier.

    Returns:
        float: Cross-validated ROC-AUC.
    """
    m = min(len(real_g), len(fake_g))
    X = np.concatenate([real_g[:m], fake_g[:m]]).reshape(2 * m, -1)
    y = np.r_[np.zeros(m), np.ones(m)]
    clf = HistGradientBoostingClassifier(max_iter=200, random_state=seed)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    p = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def channel_corr(X: np.ndarray) -> np.ndarray:
    """5x5 correlation matrix of the channels, pooling all time steps.

    Args:
        X (np.ndarray): Windows (n, 16, 5).

    Returns:
        np.ndarray: Correlation matrix (5, 5).
    """
    return np.corrcoef(X.reshape(-1, X.shape[-1]), rowvar=False)


def lag1_acf(X: np.ndarray) -> np.ndarray:
    """Lag-1 autocorrelation of each state variable inside the windows.

    Args:
        X (np.ndarray): Windows (n, 16, 5).

    Returns:
        np.ndarray: One value per state variable (4,).
    """
    a, b = X[:, :-1, :4].reshape(-1, 4), X[:, 1:, :4].reshape(-1, 4)
    return np.array([np.corrcoef(a[:, i], b[:, i])[0, 1] for i in range(4)])


def nn_distance(query: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Distance from each query window to its nearest reference window (GAN space).

    Args:
        query (np.ndarray): Windows (n, 6, 16).
        ref (np.ndarray): Windows (m, 6, 16).

    Returns:
        np.ndarray: Distances (n,).
    """
    nn_ = NearestNeighbors(n_neighbors=1).fit(ref.reshape(len(ref), -1))
    return nn_.kneighbors(query.reshape(len(query), -1))[0][:, 0]


def within_nn(G: np.ndarray) -> float:
    """Median distance of each window to its nearest OTHER window of the same set.

    Args:
        G (np.ndarray): Windows (n, 6, 16).

    Returns:
        float: Median within-set nearest-neighbour distance.
    """
    F = G.reshape(len(G), -1)
    d = NearestNeighbors(n_neighbors=2).fit(F).kneighbors(F)[0][:, 1]
    return float(np.median(d))


class Evaluator:
    """Holds the real reference data so every sample set is scored the same way."""

    def __init__(self) -> None:
        self.data = load_w5_data()
        self.feats = W2Features()
        d = self.data
        self.step_scale = step_scale_of(d.train.X)
        self.test_g = to_gan_space(d.test.X, d.test.y, d.lo, d.hi)
        self.train_g = to_gan_space(d.train.X, d.train.y, d.lo, d.hi)
        self.F_test, self.p_test = self.feats(d.test.X)
        self.corr_test = channel_corr(d.test.X)
        self.acf_test = lag1_acf(d.test.X)
        self.test_nn_train = float(np.median(nn_distance(self.test_g, self.train_g)))
        self.test_within = within_nn(self.test_g)
        rng = np.random.default_rng(0)
        self.pr_idx = rng.choice(len(self.F_test), size=min(PR_SUBSET, len(self.F_test)), replace=False)

    def score(self, X: np.ndarray, y: np.ndarray, G: Optional[np.ndarray] = None,
              full: bool = True) -> Dict[str, float]:
        """Every quality metric for one set of windows.

        Args:
            X (np.ndarray): Windows (n, 16, 5) in physical units.
            y (np.ndarray): Their labels (n,).
            G (np.ndarray | None): The same windows in GAN space (computed if None).
            full (bool): Also compute the slower metrics (C2ST, memorisation).

        Returns:
            Dict[str, float]: Metric name -> value.
        """
        d = self.data
        if G is None:
            G = to_gan_space(X, y, d.lo, d.hi)
        F, p = self.feats(X)
        phys = physics_residual(X, self.step_scale)
        rng = np.random.default_rng(1)
        sub = rng.choice(len(F), size=min(PR_SUBSET, len(F)), replace=False)
        pr = precision_recall_manifold(self.F_test[self.pr_idx], F[sub])
        out = {
            "n": int(len(X)),
            "fd": frechet_distance(F, self.F_test),
            "precision": pr["precision"], "recall": pr["recall"],
            "physics_median": float(np.median(phys)),
            "physics_ok_share": float(np.mean(phys < 0.25)),
            "danger_share": float(y.mean()),
            "label_auc": float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else float("nan"),
            "is_w2": inception_style_score(p),
            "corr_gap": float(np.linalg.norm(channel_corr(X) - self.corr_test)),
            "acf_gap": float(np.mean(np.abs(lag1_acf(X) - self.acf_test))),
            "action_share": float(X[..., 4].mean()),
        }
        if full:
            out["c2st_auc"] = c2st_auc(self.test_g, G)
            out["nn_ratio"] = float(np.median(nn_distance(G, self.train_g)) / self.test_nn_train)
            out["dup_ratio"] = within_nn(G[:len(self.test_g)]) / self.test_within
        return out


def main() -> None:
    """Score every generator and the two reference rows."""
    torch.set_num_threads(2)
    ev = Evaluator()
    d = ev.data
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    results: Dict[str, dict] = {"reference": {}, "selected": {}, "runs": {}}

    print("=" * 72)
    print(f"GENERATION QUALITY vs {len(d.test.X):,} real TEST windows  ({N_SAMPLES:,} samples each)")
    print("=" * 72)
    real_idx = np.random.default_rng(0).choice(len(d.train.X), size=N_SAMPLES, replace=False)
    Xr, yr = d.train.X[real_idx], d.train.y[real_idx]
    results["reference"]["real_train"] = ev.score(Xr, yr)
    Xs, ys = shuffled_steps(d.train.X, d.train.y, N_SAMPLES)
    results["reference"]["shuffled_steps"] = ev.score(Xs, ys)
    for k, v in results["reference"].items():
        print(f"  {k:20s} FD {v['fd']:7.3f} | P {v['precision']:.2f} R {v['recall']:.2f} | "
              f"C2ST {v['c2st_auc']:.3f} | phys {v['physics_median']:.3f}")

    # ---- the selected generator of each model (brief: both architectures) ----
    for model in ("vanilla", "wgan", "cwgan"):
        path = CKPT_DIR / f"gan_{model}_best.pt"
        if not path.exists():
            continue
        G = sample(path)
        X, y = from_gan_space(G, d.lo, d.hi)
        np.savez_compressed(SAMPLES_DIR / f"generated_{model}.npz", windows=X, labels=y,
                            gan_space=G, channels=np.array(["x", "x_dot", "theta", "theta_dot", "action"]))
        r = ev.score(X, y, G)
        r["checkpoint"] = path.name
        r["run_name"] = torch.load(path, map_location="cpu", weights_only=False)["run_name"]
        results["selected"][model] = r
        print(f"  {MODEL_NAMES[model]:20s} FD {r['fd']:7.3f} | P {r['precision']:.2f} R {r['recall']:.2f} | "
              f"C2ST {r['c2st_auc']:.3f} | phys {r['physics_median']:.3f} | danger {r['danger_share']:.3f} | "
              f"nn {r['nn_ratio']:.2f} dup {r['dup_ratio']:.2f}")

    # ---- every training run (seed robustness and failure-mode ablations) -----
    run_dir = CKPT_DIR / "runs"
    for path in sorted(run_dir.glob("*.pt")):
        G = sample(path)
        X, y = from_gan_space(G, d.lo, d.hi)
        r = ev.score(X, y, G, full=False)
        s = load_json(RUNS_DIR / f"summary_{path.stem}.json")
        r.update({"best_epoch": s["best"]["epoch"], "val_fd": s["best"]["val_fd"],
                  "model": s["model"], "seed": s["seed"], "label_smooth": s["label_smooth"],
                  "lr": s["config"]["lr"]})
        results["runs"][path.stem] = r
        print(f"  run {path.stem:22s} test FD {r['fd']:7.3f} | P {r['precision']:.2f} R {r['recall']:.2f} | "
              f"phys {r['physics_median']:.3f} | danger {r['danger_share']:.3f}")

    save_json(results, RUNS_DIR / "quality_results.json")
    print(f"\nSaved {RUNS_DIR / 'quality_results.json'} and samples/generated_<model>.npz")


if __name__ == "__main__":
    main()
