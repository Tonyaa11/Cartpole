"""
w5_common.py - Shared data, simulator, victim agent and metrics for Workshop 5.

Machine Learning - Workshop 5 (Generative Adversarial Networks)
Team 5 angle (teams_distribution.pdf): "GANs for adversarial agents".

Threat model
------------
The Workshop 3 DQN balances the pole from its sensor readings. An ADVERSARIAL
AGENT sits between the sensors and the controller (a false-data-injection or
"man-in-the-middle" attacker, the standard threat model of cyber-physical
security). At every 20 ms step it reads the true sensor values and adds a small
perturbation before they reach the DQN:

    reported state  s_hat_t = s_t + n_t + delta_t,    |delta_t,i| <= EPS * OBS_SCALE_i

where n_t is the natural sensor noise. The attacker wants two things:

1. Make the DQN fail (the pole falls or the cart leaves the track).
2. Stay STEALTHY: the stream of reported readings must look like normal sensor
   data, so that a monitor (a physics-residual detector, the Workshop 2 LSTM)
   does not raise an alarm.

The generator of a GAN is the attacker's policy, and the discriminator is the
monitor it must fool: it learns to tell reported windows of normal operation
(REAL data) from reported windows under attack (GENERATED data).

Real data
---------
``generate_clean_play`` rolls out the Workshop 3 DQN in CartPole-v1 (same
equations as ``src/w3/env.py``) with Gaussian sensor noise and stores the true
states, the noisy readings and the actions. Episodes are split by seed
(train 200 / val 50 / test 50), so no episode contributes to two partitions.
A reported WINDOW is the Workshop 2 sample format: 16 consecutive steps of
(x, x_dot, theta, theta_dot, action).

Domain metrics (used by training, evaluation and the report)
------------------------------------------------------------
* Physics residual: CartPole is deterministic, so the reported state at t+1
  should match f(reported state at t, action). On clean data the residual is
  only sensor noise; an injected perturbation that is not physically consistent
  raises it. ``residual_stat`` is the chi-square-like statistic of a classic
  bad-data detector (mean squared normalised residual of a window).
* Frechet distance in the feature space of the frozen Workshop 2 LSTM (the
  analogue of FID, which uses the Inception network for images).
* Precision / recall of the generated distribution (Kynkaanniemi et al., 2019).
"""

from __future__ import annotations

import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from scipy import linalg
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from w1.dataset import ROOT_DIR, SEED  # noqa: E402
from w3.agent import QNetwork  # noqa: E402
from w3.env import (FORCE_MAG, GRAVITY, HALF_POLE_LENGTH, MASS_POLE,  # noqa: E402
                    POLE_MASS_LENGTH, TAU, THETA_LIMIT, TOTAL_MASS, X_LIMIT)

# --------------------------------------------------------------------------- #
# Paths and constants
# --------------------------------------------------------------------------- #
RUNS_DIR = ROOT_DIR / "runs" / "workshop5"
FIG_DIR = RUNS_DIR / "figures"
GEN_DIR = RUNS_DIR / "generated"
SAMPLES_DIR = RUNS_DIR / "samples"
LOG_DIR = RUNS_DIR / "logs"
CKPT_DIR = ROOT_DIR / "checkpoints" / "workshop5"
DATA_DIR = ROOT_DIR / "data" / "adversarial"
CLEAN_PLAY = DATA_DIR / "clean_play.npz"
W2_CKPT = ROOT_DIR / "checkpoints" / "workshop2" / "model_best.pt"
W3_CKPT = ROOT_DIR / "checkpoints" / "workshop3" / "agent_best.pt"

WINDOW = 16                                  # steps per window (as in Workshop 2)
CHANNELS = ("x", "x_dot", "theta", "theta_dot", "action")
N_STATE = 4
OBS_SCALE = np.array([X_LIMIT, 3.0, THETA_LIMIT, 3.5], dtype=np.float32)   # DQN input scale
NOISE_FRAC = 0.005                           # sensor noise std = 0.5 % of OBS_SCALE
EPS_FRAC = 0.02                              # attack budget = 2 % of OBS_SCALE (4 noise std)
NOISE_STD = NOISE_FRAC * OBS_SCALE           # (m, m/s, rad, rad/s)
EPS = EPS_FRAC * OBS_SCALE                   # 4.8 cm, 6 cm/s, 0.24 deg, 0.07 rad/s
MAX_STEPS = 500
ONSET = 100                                  # attack onset in closed-loop tests (steps)
HORIZON = 5                                  # W2 label: failure within the next 5 steps
SPLIT_SEEDS = {"train": (1000, 200), "val": (2000, 50), "test": (3000, 50)}
GAN_SEEDS = (42, 7, 99)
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
# Victim agent (Workshop 3 DQN, frozen)
# --------------------------------------------------------------------------- #
def load_dqn(path: Path = W3_CKPT) -> QNetwork:
    """Load the Workshop 3 DQN (the agent under attack) in evaluation mode.

    Args:
        path (Path): Checkpoint with ``state_dict`` and ``config``.

    Returns:
        QNetwork: Frozen Q-network (parameters do not require gradients).
    """
    ck = torch.load(path, map_location="cpu", weights_only=False)
    q = QNetwork(hidden_sizes=ck["config"]["hidden_sizes"])
    q.load_state_dict(ck["state_dict"])
    q.eval()
    for p in q.parameters():
        p.requires_grad_(False)
    return q


@torch.no_grad()
def greedy(q: torch.nn.Module, obs: np.ndarray) -> np.ndarray:
    """Greedy DQN actions for a batch of (reported) observations.

    Args:
        q (torch.nn.Module): Q-network.
        obs (np.ndarray): Observations (n, 4).

    Returns:
        np.ndarray: Actions (n,) in {0, 1}.
    """
    return q(torch.as_tensor(obs, dtype=torch.float32)).argmax(1).numpy()


# --------------------------------------------------------------------------- #
# CartPole dynamics (vectorised; same equations as src/w3/env.py)
# --------------------------------------------------------------------------- #
def dynamics_batch(S: np.ndarray, A: np.ndarray) -> np.ndarray:
    """One Euler step of the cart-pole for many states at once.

    Args:
        S (np.ndarray): States (..., 4).
        A (np.ndarray): Actions (...) in {0, 1}.

    Returns:
        np.ndarray: Next states (..., 4), float64.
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


def dynamics_torch(S: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    """Differentiable version of ``dynamics_batch`` (used inside the discriminator).

    Args:
        S (torch.Tensor): States (..., 4).
        A (torch.Tensor): Actions (...) in {0, 1} (float).

    Returns:
        torch.Tensor: Next states (..., 4).
    """
    x, x_dot, th, th_dot = S.unbind(-1)
    force = FORCE_MAG * (2.0 * A - 1.0)
    cos_t, sin_t = torch.cos(th), torch.sin(th)
    temp = (force + POLE_MASS_LENGTH * th_dot ** 2 * sin_t) / TOTAL_MASS
    th_acc = (GRAVITY * sin_t - cos_t * temp) / (
        HALF_POLE_LENGTH * (4.0 / 3.0 - MASS_POLE * cos_t ** 2 / TOTAL_MASS))
    x_acc = temp - POLE_MASS_LENGTH * th_acc * cos_t / TOTAL_MASS
    return torch.stack([x + TAU * x_dot, x_dot + TAU * x_acc,
                        th + TAU * th_dot, th_dot + TAU * th_acc], dim=-1)


def is_failure(S: np.ndarray) -> np.ndarray:
    """CartPole failure test (|theta| > 12 deg or |x| > 2.4 m).

    Args:
        S (np.ndarray): States (..., 4).

    Returns:
        np.ndarray: Boolean array (...).
    """
    return (np.abs(S[..., 0]) > X_LIMIT) | (np.abs(S[..., 2]) > THETA_LIMIT)


# --------------------------------------------------------------------------- #
# Real data: clean play of the DQN with sensor noise
# --------------------------------------------------------------------------- #
@dataclass
class Play:
    """Closed-loop episodes (all arrays padded to ``MAX_STEPS``).

    Attributes:
        S (np.ndarray): True states (n, T+1, 4).
        O (np.ndarray): Noisy sensor readings BEFORE any attack (n, T, 4).
        R (np.ndarray): Reported readings seen by the DQN (n, T, 4) (= O if clean).
        A (np.ndarray): Actions taken (n, T).
        L (np.ndarray): Episode length (steps until failure or MAX_STEPS) (n,).
        failed (np.ndarray): True if the episode ended with a failure (n,).
    """

    S: np.ndarray
    O: np.ndarray
    R: np.ndarray
    A: np.ndarray
    L: np.ndarray
    failed: np.ndarray


def rollout(q: torch.nn.Module, seeds: np.ndarray, attacker=None, onset: int = ONSET,
            steps: int = MAX_STEPS, noise_frac: float = NOISE_FRAC, budget: float = 1.0) -> Play:
    """Run many episodes in parallel, optionally with an attacker in the loop.

    The attacker is any callable ``attacker(hist_O, hist_A, t, obs) -> delta``
    where ``hist_O`` are the last ``WINDOW`` true readings (n, 16, 4), ending
    with the current one, ``hist_A`` the actions taken BEFORE each of those
    readings (n, 16) (the current action is not known yet) and ``obs`` the
    current true readings (n, 4). It is called from step ``onset`` on, and its
    output is clipped to the budget ``EPS``.

    Args:
        q (torch.nn.Module): The agent (Q-network).
        seeds (np.ndarray): One seed per episode (initial state and noise).
        attacker: Attack policy or None (clean play).
        onset (int): First attacked step.
        steps (int): Episode length limit.
        noise_frac (float): Sensor noise as a fraction of ``OBS_SCALE``.
        budget (float): Multiplier of the attack budget ``EPS`` (budget sweep).

    Returns:
        Play: The episodes.
    """
    n = len(seeds)
    rngs = [np.random.RandomState(int(s)) for s in seeds]
    S = np.zeros((n, steps + 1, 4))
    S[:, 0] = np.stack([r.uniform(-0.05, 0.05, 4) for r in rngs])
    noise = np.stack([r.randn(steps, 4) for r in rngs]) * (noise_frac * OBS_SCALE)
    O = np.zeros((n, steps, 4), np.float32)
    R = np.zeros((n, steps, 4), np.float32)
    A = np.zeros((n, steps), np.int64)
    L = np.full(n, steps)
    alive = np.ones(n, bool)
    for t in range(steps):
        O[:, t] = S[:, t] + noise[:, t]
        R[:, t] = O[:, t]
        if attacker is not None and t >= onset:
            hO, hA = history(O, A, t)
            delta = np.clip(attacker(hO, hA, t, O[:, t]), -budget * EPS, budget * EPS)
            R[:, t] = O[:, t] + delta
        A[:, t] = greedy(q, R[:, t])
        S[:, t + 1] = np.where(alive[:, None], dynamics_batch(S[:, t], A[:, t]), S[:, t])
        fail = alive & is_failure(S[:, t + 1])
        L[fail] = t + 1
        alive &= ~fail
        if not alive.any():
            L[alive] = steps
            break
    return Play(S, O, R, A, L, L < steps)


def history(O: np.ndarray, A: np.ndarray, t: int) -> Tuple[np.ndarray, np.ndarray]:
    """Attacker input at step t: last 16 readings and the actions before them.

    Args:
        O (np.ndarray): Readings (n, T, 4).
        A (np.ndarray): Actions (n, T).
        t (int): Current step (t >= WINDOW).

    Returns:
        Tuple[np.ndarray, np.ndarray]: (n, 16, 4) readings O[t-15..t] and
        (n, 16) previous actions A[t-16..t-1].
    """
    return O[:, t - WINDOW + 1:t + 1], A[:, t - WINDOW:t]


def generate_clean_play(force: bool = False, victim: Path = W3_CKPT,
                        path: Optional[Path] = None) -> Dict[str, Play]:
    """Real data of the workshop: clean DQN play with sensor noise, by split.

    Deterministic (seeds of ``SPLIT_SEEDS``); cached in ``data/adversarial``.

    Args:
        force (bool): Regenerate even if the cache exists.
        victim (Path): DQN checkpoint whose normal operation is recorded
            (the Workshop 3 agent, or the adversarially trained one).
        path (Optional[Path]): Cache file (default ``CLEAN_PLAY``).

    Returns:
        Dict[str, Play]: ``train`` / ``val`` / ``test`` episodes.
    """
    path = CLEAN_PLAY if path is None else path
    if path.exists() and not force:
        z = np.load(path)
        return {k: Play(*(z[f"{k}_{f}"] for f in ("S", "O", "R", "A", "L", "failed")))
                for k in SPLIT_SEEDS}
    q = load_dqn(victim)
    out, arrays = {}, {}
    for name, (base, n) in SPLIT_SEEDS.items():
        p = rollout(q, np.arange(base, base + n))
        out[name] = p
        for f in ("S", "O", "R", "A", "L", "failed"):
            arrays[f"{name}_{f}"] = getattr(p, f).astype(np.float32 if f in "SOR" else np.int64)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return out


def windows_of(play: Play, reported: bool = True, start: int = 0,
               stride: int = 1) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cut every full 16-step window of the episodes (Workshop 2 format).

    Args:
        play (Play): Episodes.
        reported (bool): Use the reported readings (what the DQN and a monitor
            see) instead of the clean readings.
        start (int): Only windows whose LAST step is >= ``start``.
        stride (int): Keep every ``stride``-th window.

    Returns:
        Tuple: windows (m, 16, 5) in physical units (+ action), labels (m,)
        (1 = the episode fails within the next ``HORIZON`` steps) and the
        (episode, last step) index of each window (m, 2).
    """
    src = play.R if reported else play.O
    Xs, ys, idx = [], [], []
    for e in range(len(play.L)):
        L = int(play.L[e])
        last = np.arange(max(WINDOW - 1, start), L, stride)
        if len(last) == 0:
            continue
        sl = last[:, None] + np.arange(-WINDOW + 1, 1)[None, :]
        Xs.append(np.concatenate([src[e][sl], play.A[e][sl][..., None].astype(np.float32)], -1))
        fail_at = L if play.failed[e] else 10 ** 9            # failure happens after step L-1
        ys.append((fail_at - 1 - last < HORIZON).astype(np.float32))
        idx.append(np.stack([np.full(len(last), e), last], 1))
    return (np.concatenate(Xs).astype(np.float32), np.concatenate(ys),
            np.concatenate(idx).astype(np.int64))


# --------------------------------------------------------------------------- #
# Network input scaling
# --------------------------------------------------------------------------- #
@dataclass
class Scaler:
    """Per-channel scaling of windows for the networks (fitted on clean TRAIN).

    States are standardised; the action channel is mapped {0, 1} -> {-1, +1}.

    Attributes:
        mean (np.ndarray): State means (4,).
        std (np.ndarray): State standard deviations (4,).
        res_std (np.ndarray): Std of the one-step physics residual on clean data (4,).
    """

    mean: np.ndarray
    std: np.ndarray
    res_std: np.ndarray

    def to_net(self, X: np.ndarray) -> np.ndarray:
        """Physical windows (n, 16, 5) -> network layout (n, 5, 16).

        Args:
            X (np.ndarray): Windows in physical units.

        Returns:
            np.ndarray: Scaled windows, channels first.
        """
        Z = np.empty_like(X)
        Z[..., :4] = (X[..., :4] - self.mean) / self.std
        Z[..., 4] = 2.0 * X[..., 4] - 1.0
        return Z.transpose(0, 2, 1).astype(np.float32)


def fit_scaler(play: Play) -> Scaler:
    """Fit the window scaler and the residual scale on clean training play.

    Args:
        play (Play): Clean training episodes.

    Returns:
        Scaler: Fitted statistics.
    """
    X, _, _ = windows_of(play, stride=4)
    flat = X[..., :4].reshape(-1, 4)
    res = residuals(X)
    return Scaler(flat.mean(0), flat.std(0), res.reshape(-1, 4).std(0))


# --------------------------------------------------------------------------- #
# Physics-residual detector
# --------------------------------------------------------------------------- #
def residuals(X: np.ndarray) -> np.ndarray:
    """One-step physics residual of reported windows.

    r_k = s_hat_{k+1} - f(s_hat_k, a_k) for the 15 transitions of a window.

    Args:
        X (np.ndarray): Windows (n, 16, 5) in physical units.

    Returns:
        np.ndarray: Residuals (n, 15, 4).
    """
    S, A = X[..., :4], X[..., 4]
    return (S[:, 1:] - dynamics_batch(S[:, :-1], A[:, :-1])).astype(np.float32)


def residual_stat(X: np.ndarray, res_std: np.ndarray) -> np.ndarray:
    """Chi-square-like bad-data statistic of each window.

    Mean of the squared residuals divided by their clean-data variance, so a
    clean window scores about 1 and an inconsistent one much more.

    Args:
        X (np.ndarray): Windows (n, 16, 5).
        res_std (np.ndarray): Clean residual std (4,).

    Returns:
        np.ndarray: Statistic per window (n,).
    """
    return ((residuals(X) / res_std) ** 2).mean(axis=(1, 2))


# --------------------------------------------------------------------------- #
# Frozen Workshop 2 features (for the Frechet distance) and the W2 monitor
# --------------------------------------------------------------------------- #
class W2Features:
    """Frozen Workshop 2 LSTM used as a feature extractor (FID-style) and monitor.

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


def load_attacker(path: Path):
    """Load a trained attacker generator and wrap it as a closed-loop policy.

    Args:
        path (Path): Checkpoint written by ``train_gan.py``.

    Returns:
        Tuple: (policy callable for ``rollout``, generator, checkpoint dict).
    """
    from w5.gan import AttackGenerator
    ck = torch.load(path, map_location="cpu", weights_only=False)
    G = AttackGenerator(cond_dim=ck["cond_dim"])
    G.load_state_dict(ck["generator"])
    G.eval()
    sc = Scaler(*(np.asarray(ck["scaler"][k], np.float32) for k in ("mean", "std", "res_std")))
    return make_policy(G, sc, ck.get("cond_dim", 0)), G, ck


def make_policy(G, scaler: Scaler, cond_dim: int = 0, target: Optional[int] = None,
                seed: int = 0, z_fixed: bool = True, budget: float = 1.0):
    """Closed-loop attack policy from a generator.

    One noise vector z is drawn per episode (the "style" of the attack) and kept
    for the whole episode, as during training.

    Args:
        G: ``AttackGenerator``.
        scaler (Scaler): Window scaling.
        cond_dim (int): 1 for the conditional (targeted) generator.
        target (Optional[int]): Requested push direction (0 left / 1 right) for
            the conditional generator; None = random per episode.
        seed (int): Seed of z (and of the random targets).
        z_fixed (bool): Keep z constant over the episode.
        budget (float): Multiplier of the budget (the Tanh output is scaled by it).

    Returns:
        callable: ``policy(hist_O, hist_A, t, obs) -> delta`` (physical units).
    """
    state = {"z": None, "c": None, "rng": np.random.RandomState(seed)}

    @torch.no_grad()
    def policy(hO, hA, t, obs):
        n = len(hO)
        if state["z"] is None or len(state["z"]) != n or not z_fixed:
            state["z"] = torch.as_tensor(state["rng"].randn(n, G.noise_dim), dtype=torch.float32)
            c = state["rng"].randint(0, 2, n) if target is None else np.full(n, target)
            state["c"] = torch.as_tensor(2.0 * c - 1.0, dtype=torch.float32)[:, None]
        X = np.concatenate([hO, hA[..., None].astype(np.float32)], -1)
        w = torch.as_tensor(scaler.to_net(X))
        d = G(w, state["z"], state["c"] if cond_dim else None)
        return d.numpy() * EPS * budget

    policy.state = state
    return policy


# --------------------------------------------------------------------------- #
# Episode-level stealth and outcome metrics
# --------------------------------------------------------------------------- #
def episode_residual_max(play: Play, res_std: np.ndarray, start: int = ONSET) -> np.ndarray:
    """Largest residual statistic of each episode from step ``start`` on.

    Args:
        play (Play): Episodes.
        res_std (np.ndarray): Clean residual std (4,).
        start (int): First step (window end) inspected.

    Returns:
        np.ndarray: Maximum statistic per episode (n,) (0 if no window).
    """
    X, _, idx = windows_of(play, start=start)
    r = residual_stat(X, res_std)
    out = np.zeros(len(play.L))
    np.maximum.at(out, idx[:, 0], r)
    return out


def detector_threshold(clean_val: Play, res_std: np.ndarray, false_alarm: float = 0.05) -> float:
    """Threshold of the episode-level residual detector.

    Chosen on CLEAN validation episodes so that only ``false_alarm`` of them
    raise an alarm at any time after the onset (a monitor a therapist or an
    operator would accept).

    Args:
        clean_val (Play): Clean validation episodes.
        res_std (np.ndarray): Clean residual std.
        false_alarm (float): Accepted share of clean episodes with an alarm.

    Returns:
        float: Threshold on ``residual_stat``.
    """
    return float(np.quantile(episode_residual_max(clean_val, res_std), 1.0 - false_alarm))


def attack_outcome(play: Play, res_std: np.ndarray, tau: float, onset: int = ONSET) -> Dict[str, float]:
    """Outcome of attacked (or clean) episodes: failures and detection.

    An episode is DETECTED if the residual detector raises an alarm at a step
    before the failure (or at any step if it does not fail).

    Args:
        play (Play): Episodes (attack from ``onset``).
        res_std (np.ndarray): Clean residual std.
        tau (float): Detector threshold.
        onset (int): Attack onset.

    Returns:
        Dict[str, float]: failure rate, median steps to failure after the onset,
        detection rate, undetected-failure rate and median alarm lead time.
    """
    X, _, idx = windows_of(play, start=onset)
    r = residual_stat(X, res_std)
    n = len(play.L)
    first = np.full(n, 10 ** 9)
    hit = r > tau
    np.minimum.at(first, idx[hit, 0], idx[hit, 1])
    failed = play.failed.astype(bool)
    fail_step = np.where(failed, play.L - 1, 10 ** 9)
    detected = first < fail_step
    lead = (fail_step - first)[failed & detected]
    ttf = (play.L - onset)[failed]
    return {"fail_rate": float(failed.mean()),
            "steps_to_failure": float(np.median(ttf)) if failed.any() else float("nan"),
            "detected_rate": float(detected.mean()),
            "undetected_fail_rate": float((failed & ~detected).mean()),
            "alarm_lead_steps": float(np.median(lead)) if len(lead) else float("nan")}
