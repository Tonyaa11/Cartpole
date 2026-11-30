"""
adversarial.py - W5 GAN transfer: synthetic pre-fall windows and adversarial perturbations.

Machine Learning - Workshop 6 (Medical Robotics Control Adaptation, Team 5)

What Workshop 5 provides
------------------------
Workshop 5 ("GANs for adversarial agents") trained WGAN-GPs whose generator is
an adversarial agent against the CartPole DQN and whose CRITIC is a monitor
of 16-step windows in CartPole coordinates (physics-informed: it also sees
the one-step residual of the dynamics). Two things transfer here: the METHOD
(a generator acting as an adversary under a critic that keeps it realistic)
and the critic's WEIGHTS: its second convolution and its output layer have
the same shapes as the critics below, so they are copied (only the first
convolution changes, because the input channels differ). The generators are
new (``gan_models.py``), because the W5 generator outputs perturbations of a
state history, not windows or waveforms.

Two uses
--------
1. Class imbalance (brief: "synthetic data generation from your W5 GAN work").
   Falls are rare: about 1.3 % of the 50 Hz windows precede a fall. A
   conditional WGAN-GP generates labelled 16 x 5 patient windows (already in
   CartPole coordinates). Its critic starts from the W5 critic or from random
   weights. The synthetic pre-fall windows are added to the training set of
   the fall predictor (``transfer.py``, run ``lstm_finetune_balgan_s42``).

2. GAN as an adversarial agent (Team 5's W5 angle: "GANs for adversarial
   agents").
   A WGAN-GP learns a library of realistic support-surface perturbations
   (platform-acceleration waveforms of balance-training protocols). A
   cross-entropy-method (CEM) adversary then searches the generator's latent
   space for the perturbation that makes a given controller fail most often.
   Every candidate is constrained in the same way: zero net velocity change (the
   platform ends at rest) and the same peak acceleration (1.5 m/s^2). The adversary
   can therefore only change the shape and timing of the push. Because every
   candidate is a generator output, the worst case stays on the manifold of
   realistic perturbations. An adversary that searches raw waveforms directly finds
   physically implausible "bang-bang" pushes. This is the robust adversarial
   RL idea (Pinto et al., 2017) used for safety testing, not for training.

Usage
-----
    python src/w6/adversarial.py --window-gan          # part 1 (W5 critic init and scratch)
    python src/w6/adversarial.py --pert-gan            # part 2: perturbation GAN
    python src/w6/adversarial.py --stress              # part 2: CEM stress test
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from w1.dataset import ROOT_DIR  # noqa: E402
from w5.gan import Discriminator, gradient_penalty  # noqa: E402
from w6.gan_models import ConditionalGenerator, Generator  # noqa: E402
from w6.balance_env import DT, VecBalanceSim  # noqa: E402
from w6.medical_preprocessing import (OnlinePreprocessor, feature_matrix, load_cohort,  # noqa: E402
                                      load_split, make_windows, train_rows, usable_rows)

CKPT_DIR = ROOT_DIR / "checkpoints" / "workshop6"
RUNS_DIR = ROOT_DIR / "runs" / "workshop6"
LOG_DIR = RUNS_DIR / "logs"
W5_WGAN = ROOT_DIR / "checkpoints" / "workshop5" / "gan_wgan_best.pt"   # W5 attacker GAN (critic used)
torch.set_num_threads(2)


# --------------------------------------------------------------------------- #
# Part 1 - conditional WGAN-GP on pre-fall windows
# --------------------------------------------------------------------------- #
def _gan_space(X: np.ndarray, y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Windows (n, 16, 5) + labels -> (n, 6, 16) in [-1, 1] (W5 layout)."""
    Z = np.clip(2.0 * (X - lo) / (hi - lo) - 1.0, -1, 1)
    lab = np.repeat((2.0 * y - 1.0)[:, None, None], X.shape[1], axis=1)
    return np.concatenate([Z, lab], axis=2).transpose(0, 2, 1).astype(np.float32)


def load_window_generator(path: Path) -> Tuple[nn.Module, np.ndarray, np.ndarray]:
    """Load a fine-tuned conditional generator and its scaling range.

    Args:
        path (Path): ``gan_prefall_*.pt``.

    Returns:
        Tuple[nn.Module, np.ndarray, np.ndarray]: Generator (eval), lo, hi.
    """
    ck = torch.load(path, map_location="cpu", weights_only=False)
    g = ConditionalGenerator()
    g.load_state_dict(ck["generator"])
    return g.eval(), np.asarray(ck["lo"]), np.asarray(ck["hi"])


@torch.no_grad()
def sample_windows(gen: nn.Module, lo: np.ndarray, hi: np.ndarray, n: int, label: int,
                   seed: int = 0) -> np.ndarray:
    """Generate ``n`` windows of class ``label`` in CartPole coordinates.

    Args:
        gen (nn.Module): Conditional generator.
        lo, hi (np.ndarray): Per-channel scaling range.
        n (int): Number of windows.
        label (int): 1 = pre-fall, 0 = safe.
        seed (int): Seed.

    Returns:
        np.ndarray: Windows ``(n, 16, 5)``.
    """
    g = torch.Generator().manual_seed(seed)
    out = []
    for s in range(0, n, 4096):
        m = min(4096, n - s)
        z = torch.randn(m, gen.noise_dim, generator=g)
        lab = torch.full((m,), 2.0 * label - 1.0)
        out.append(gen(z, lab)[:, :5].numpy())
    G = np.concatenate(out).transpose(0, 2, 1)
    return ((G + 1.0) / 2.0 * (hi - lo) + lo).astype(np.float32)


def copy_w5_critic(C: nn.Module) -> int:
    """Warm-start a critic with the matching layers of the W5 critic.

    Args:
        C (nn.Module): A ``Discriminator`` with any number of input channels.

    Returns:
        int: Number of tensors copied.
    """
    w5 = torch.load(W5_WGAN, map_location="cpu", weights_only=False)["discriminator"]
    own = C.state_dict()
    copied = [k for k, v in w5.items() if k in own and own[k].shape == v.shape]
    for k in copied:
        own[k] = w5[k]
    C.load_state_dict(own)
    return len(copied)


def train_window_gan(init: str, g_steps: int = 2500, batch: int = 128, seed: int = 42) -> dict:
    """Train the conditional WGAN-GP of pre-fall windows, with or without the W5 critic.

    Args:
        init (str): ``"w5"`` (critic warm-started from the W5 critic) or ``"scratch"``.
        g_steps (int): Generator updates (n_critic = 5 critic updates each).
        batch (int): Batch size.
        seed (int): Seed.

    Returns:
        dict: Summary (best validation FD of pre-fall windows, timing).
    """
    from w5.w5_common import W2Features, frechet_distance
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    tr, va = load_split("train"), load_split("val")
    Ftr, Fva = feature_matrix(tr, "full"), feature_matrix(va, "full")
    rows = train_rows(tr)
    X, y = make_windows(Ftr, rows), tr["label"][rows].astype(np.float32)
    lo, hi = np.percentile(X.reshape(-1, 5), 0.5, axis=0), np.percentile(X.reshape(-1, 5), 99.5, axis=0)
    data = torch.as_tensor(_gan_space(X, y, lo, hi))
    pos_idx, neg_idx = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    vr = usable_rows(va)
    v_pos = make_windows(Fva, vr[va["label"][vr] == 1])
    feats = W2Features()
    F_vpos = feats(v_pos)[0]

    G = ConditionalGenerator()
    C = Discriminator(in_channels=6)
    n_copied = copy_w5_critic(C) if init == "w5" else 0
    og = torch.optim.Adam(G.parameters(), lr=1e-4, betas=(0.0, 0.9))
    oc = torch.optim.Adam(C.parameters(), lr=1e-4, betas=(0.0, 0.9))
    best, best_state, log = 1e9, None, []
    t0 = time.time()

    def real_batch():
        # balanced classes: half pre-fall, half safe windows
        b = np.r_[rng.choice(pos_idx, batch // 2), rng.choice(neg_idx, batch // 2)]
        return data[b]

    for step in range(1, g_steps + 1):
        for _ in range(5):
            xr = real_batch()
            z = torch.randn(len(xr), 32)
            with torch.no_grad():
                xf = G(z, xr[:, 5, 0])
            loss_c = C(xf).mean() - C(xr).mean() + gradient_penalty(C, xr, xf)
            oc.zero_grad()
            loss_c.backward()
            oc.step()
        lab = torch.where(torch.rand(batch) < 0.5, 1.0, -1.0)
        loss_g = -C(G(torch.randn(batch, 32), lab)).mean()
        og.zero_grad()
        loss_g.backward()
        og.step()
        if step % 250 == 0 or step == 1:
            G.eval()
            syn = sample_windows(G, lo, hi, 2000, label=1, seed=step)
            G.train()
            fd = frechet_distance(feats(syn)[0], F_vpos)
            log.append(dict(g_step=step, loss_c=float(loss_c.detach()), loss_g=float(loss_g.detach()),
                            fd_prefall=fd, time_s=time.time() - t0))
            print(f"  [gan {init}] step {step:5d} critic {float(loss_c):.3f} FD(pre-fall) {fd:.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            if fd < best:
                best, best_state = fd, copy.deepcopy(G.state_dict())
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(log).to_csv(LOG_DIR / f"gan_prefall_{init}.csv", index=False)
    # FD floor: real training pre-fall windows vs real validation pre-fall windows
    floor = frechet_distance(feats(X[pos_idx[:5000]])[0], F_vpos)
    meta = dict(init=init, best_fd=best, fd_floor=floor, g_steps=g_steps, critic_tensors_copied=n_copied,
                train_time_s=time.time() - t0)
    torch.save({"generator": best_state, "lo": lo, "hi": hi, "meta": meta},
               CKPT_DIR / f"gan_prefall_{init}init.pt" if init == "w5" else CKPT_DIR / "gan_prefall_scratch.pt")
    print(meta)
    return meta


# --------------------------------------------------------------------------- #
# Part 2 - perturbation library, perturbation GAN and CEM adversary
# --------------------------------------------------------------------------- #
PERT_FS = 25.0          # waveform sampling rate (Hz): 16 samples = 0.64 s
PERT_LEN = 16
PEAK_BUDGET = 3.0       # largest platform acceleration of the library (m/s^2)
ATTACK_PEAK = 1.5       # peak acceleration of every stress-test perturbation (m/s^2): random,
                        # GAN-adversarial and raw-adversarial waves all have THIS peak and zero
                        # net velocity change, so they differ only in shape and timing
ONSET_S = 2.5           # perturbation onset in stress-test trials
STRESS_S = 6.0          # stress-test trial duration (s)


def perturbation_library(n: int, seed: int = 0) -> np.ndarray:
    """Realistic platform-acceleration waveforms of balance-training protocols.

    Families: biphasic sine (accelerate / decelerate), jerk-limited trapezoid,
    slip-like (fast acceleration, slow braking) and double pulse. The sign is
    random and the peak is 0.6-3.0 m/s^2.

    Args:
        n (int): Number of waveforms.
        seed (int): Seed.

    Returns:
        np.ndarray: ``(n, 16)`` waveforms in m/s^2 (25 Hz).
    """
    rng = np.random.RandomState(seed)
    t = np.arange(PERT_LEN) / PERT_FS
    out = np.zeros((n, PERT_LEN))
    for i in range(n):
        fam = rng.randint(4)
        dur = rng.uniform(0.25, 0.6)
        u = np.clip(t / dur, 0, 1)
        if fam == 0:
            w = np.sin(2 * np.pi * u) * (t < dur)
        elif fam == 1:
            w = np.clip(4 * u, 0, 1) * (u < 0.5) - np.clip(4 * (u - 0.5), 0, 1) * (u >= 0.5)
            w = w * (t < dur)
        elif fam == 2:
            w = np.where(u < 0.3, np.sin(np.pi * u / 0.3), -0.43 * np.sin(np.pi * (u - 0.3) / 0.7)) * (t < dur)
        else:
            w = (np.sin(2 * np.pi * np.clip(t / (dur / 2), 0, 1)) * (t < dur / 2)
                 + 0.7 * np.sin(2 * np.pi * np.clip((t - dur * 0.7) / (dur / 2), 0, 1))
                 * ((t >= dur * 0.7) & (t < dur * 1.2)))
        w = w / (np.abs(w).max() + 1e-9)
        out[i] = w * rng.uniform(0.6, PEAK_BUDGET) * (1 if rng.rand() < 0.5 else -1)
    return out.astype(np.float32)


def train_perturbation_gan(g_steps: int = 2000, batch: int = 128, seed: int = 42) -> dict:
    """WGAN-GP on the perturbation library, its critic warm-started from the W5 critic.

    The layers of the W5 critic whose shape matches are copied (second
    convolution and output layer); the first convolution reads 1 channel
    instead of 9 (architecture modification). The generator is trained from
    scratch: the W5 generator perturbs a state history and has no waveform
    decoder to reuse.

    Args:
        g_steps (int): Generator updates.
        batch (int): Batch size.
        seed (int): Seed.

    Returns:
        dict: Summary.
    """
    torch.manual_seed(seed)
    lib = perturbation_library(20000, seed=seed) / PEAK_BUDGET          # [-1, 1]
    data = torch.as_tensor(lib[:, None, :])
    G = Generator(out_channels=1)
    C = Discriminator(in_channels=1)
    copied = copy_w5_critic(C)
    og = torch.optim.Adam(G.parameters(), lr=1e-4, betas=(0.0, 0.9))
    oc = torch.optim.Adam(C.parameters(), lr=1e-4, betas=(0.0, 0.9))
    t0, log = time.time(), []
    for step in range(1, g_steps + 1):
        for _ in range(5):
            xr = data[torch.randint(0, len(data), (batch,))]
            with torch.no_grad():
                xf = G(torch.randn(batch, 32))
            loss_c = C(xf).mean() - C(xr).mean() + gradient_penalty(C, xr, xf)
            oc.zero_grad()
            loss_c.backward()
            oc.step()
        loss_g = -C(G(torch.randn(batch, 32))).mean()
        og.zero_grad()
        loss_g.backward()
        og.step()
        if step % 250 == 0:
            log.append(dict(g_step=step, loss_c=float(loss_c.detach()), time_s=time.time() - t0))
            print(f"  [pert gan] step {step} critic {float(loss_c):.3f} ({time.time() - t0:.0f}s)", flush=True)
    G.eval()
    C.eval()
    with torch.no_grad():
        real_scores = C(data[:4000]).squeeze(-1).numpy()
    meta = dict(g_steps=g_steps, copied_layers=copied, train_time_s=time.time() - t0,
                critic_real_p10=float(np.percentile(real_scores, 10)))
    torch.save({"generator": G.state_dict(), "critic": C.state_dict(), "meta": meta},
               CKPT_DIR / "gan_perturbation.pt")
    pd.DataFrame(log).to_csv(LOG_DIR / "gan_perturbation.csv", index=False)
    print(meta)
    return meta


def equal_peak(w: np.ndarray) -> np.ndarray:
    """Project waveforms onto the stress-test constraint set.

    1. Zero mean: the platform must end at rest (a translation, not a slip),
       so the net velocity change is 0.
    2. Peak |acceleration| = ``ATTACK_PEAK`` for every waveform.

    Args:
        w (np.ndarray): ``(k, 16)`` waveforms.

    Returns:
        np.ndarray: Constrained waveforms (m/s^2).
    """
    w = w - w.mean(axis=1, keepdims=True)
    peak = np.abs(w).max(axis=1, keepdims=True)
    return w * ATTACK_PEAK / np.maximum(peak, 1e-9)


def to_platform(w: np.ndarray, n_raw: int) -> np.ndarray:
    """Place 25 Hz waveforms at ``ONSET_S`` in 200 Hz acceleration traces.

    Args:
        w (np.ndarray): ``(n, 16)`` waveforms (m/s^2).
        n_raw (int): Trace length (200 Hz samples).

    Returns:
        np.ndarray: ``(n, n_raw)`` acceleration traces.
    """
    t_raw = np.arange(n_raw) * DT
    t_w = ONSET_S + np.arange(PERT_LEN + 1) / PERT_FS
    W = np.concatenate([w, np.zeros((len(w), 1))], axis=1)
    out = np.zeros((len(w), n_raw))
    m = (t_raw >= ONSET_S) & (t_raw <= t_w[-1])
    for i in range(len(w)):
        out[i, m] = np.interp(t_raw[m], t_w, W[i])
    return out


def stress_outcome(controller_name: str, cohort: pd.DataFrame, waves: np.ndarray, seed: int = 0) -> np.ndarray:
    """Fall indicator and minimum margin of stability for every (wave, patient).

    Args:
        controller_name (str): Controller (``controllers.load_controller``).
        cohort (pd.DataFrame): Patients.
        waves (np.ndarray): ``(k, 16)`` perturbations.
        seed (int): Simulator seed.

    Returns:
        np.ndarray: ``(k, n_patients, 2)`` with [fell, min MoS].
    """
    from w6.controllers import load_controller
    from w6.medical_preprocessing import CALIB_STEPS
    k, n = len(waves), len(cohort)
    big = pd.concat([cohort] * k, ignore_index=True)
    n_raw = int(round(STRESS_S / DT))
    acc = np.repeat(to_platform(waves, n_raw), n, axis=0)
    sim = VecBalanceSim(big, seed=seed, pert_accel=acc, trial_s=STRESS_S)
    prep = OnlinePreprocessor(big)
    ctrl = load_controller(controller_name, big)
    ctrl.reset(len(big))
    min_mos = np.ones(len(big))
    obs = None
    for t in range(int(round(STRESS_S / 0.02))):
        cmd = np.zeros(len(big)) if (obs is None or t < CALIB_STEPS) else ctrl.act(obs)
        out = sim.step(cmd)
        obs = prep.update(out)
        obs["cmd_prev"] = cmd
        th = out["theta"]
        x_com = big["h"].to_numpy() * np.sin(th)
        from w6.medical_preprocessing import side_norm
        m = 1 - np.abs(side_norm(x_com, big["x_ref"].to_numpy(), big["x_heel"].to_numpy(), big["x_toe"].to_numpy()))
        min_mos = np.where(sim.alive, np.minimum(min_mos, m), np.minimum(min_mos, 0.0))
        if sim.done:
            break
    return np.stack([sim.fell.astype(float), min_mos], axis=1).reshape(k, n, 2)


def cem_attack(controller_name: str, cohort: pd.DataFrame, space: str, iters: int = 8,
               pop: int = 24, elite: int = 5, seed: int = 0) -> Dict:
    """Cross-entropy-method adversary that maximises the fall rate.

    Args:
        controller_name (str): Controller under test.
        cohort (pd.DataFrame): Patients used by the adversary (VALIDATION).
        space (str): ``"gan"`` (latent z of the perturbation GAN, on-manifold)
            or ``"raw"`` (the 16 waveform samples directly, unconstrained shape).
        iters (int): CEM iterations.
        pop (int): Candidates per iteration.
        elite (int): Elite candidates kept.
        seed (int): Seed.

    Returns:
        Dict: Best waveform, its score, and the score history.
    """
    rng = np.random.RandomState(seed)
    G = None
    if space == "gan":
        ck = torch.load(CKPT_DIR / "gan_perturbation.pt", map_location="cpu", weights_only=False)
        G = Generator(out_channels=1)
        G.load_state_dict(ck["generator"])
        G.eval()
    dim = 32 if space == "gan" else PERT_LEN
    mu, sd = np.zeros(dim), np.ones(dim) * (1.0 if space == "gan" else 0.5)
    hist, best = [], (None, -1.0)

    def decode(Z):
        if space == "gan":
            with torch.no_grad():
                w = G(torch.as_tensor(Z, dtype=torch.float32)).squeeze(1).numpy()
        else:
            w = np.tanh(Z)
        return equal_peak(w)

    for it in range(iters):
        Z = mu + sd * rng.randn(pop, dim)
        W = decode(Z)
        res = stress_outcome(controller_name, cohort, W, seed=seed + it)
        score = res[..., 0].mean(1) + 0.25 * (1 - res[..., 1].mean(1))    # falls + low margin
        order = np.argsort(-score)
        mu, sd = Z[order[:elite]].mean(0), Z[order[:elite]].std(0) + 0.05
        if score[order[0]] > best[1]:
            best = (W[order[0]], float(score[order[0]]))
        hist.append(dict(iter=it + 1, best=float(score[order[0]]), mean=float(score.mean()),
                         fall_rate_best=float(res[order[0], :, 0].mean())))
    return dict(wave=best[0], score=best[1], history=hist)


def critic_realism(waves: np.ndarray) -> np.ndarray:
    """Critic score of waveforms (higher = more like the realistic library).

    Args:
        waves (np.ndarray): ``(k, 16)`` waveforms (m/s^2).

    Returns:
        np.ndarray: Critic scores.
    """
    ck = torch.load(CKPT_DIR / "gan_perturbation.pt", map_location="cpu", weights_only=False)
    C = Discriminator(in_channels=1)
    C.load_state_dict(ck["critic"])
    C.eval()
    with torch.no_grad():
        return C(torch.as_tensor(waves[:, None, :] / PEAK_BUDGET, dtype=torch.float32)).reshape(-1).numpy()


STRESS_CONTROLLERS = ("none", "pd", "gravity", "dqn2_zeroshot", "dqn5_finetune_s42",
                      "dqn5_scratch_s42", "ppo_scratch_s42", "risk_gated_pd")


def run_stress() -> dict:
    """Stress-test every controller with random and adversarial perturbations.

    The adversary searches on the validation cohort. The perturbations it
    finds are then replayed on the TEST cohort, together with 32 random
    library perturbations rescaled to the same peak acceleration.

    Returns:
        dict: Per controller: random-case and worst-case fall rates (GAN
        adversary and raw adversary), realism scores of the waveforms.
    """
    from w6.controllers import CKPT_DIR as CK
    coh = load_cohort()
    val = coh[coh.split == "val"].reset_index(drop=True)
    test = coh[coh.split == "test"].reset_index(drop=True)
    lib = perturbation_library(32, seed=123)
    lib = equal_peak(lib)                                  # same constraints as the adversary
    p10 = torch.load(CKPT_DIR / "gan_perturbation.pt", map_location="cpu", weights_only=False)["meta"]["critic_real_p10"]
    out = {"critic_real_p10": p10, "library_realism": float(np.mean(critic_realism(lib)))}
    for name in STRESS_CONTROLLERS:
        if name.startswith(("dqn5", "ppo")) and not (CK / f"ctrl_{name}.pt").exists():
            continue
        t0 = time.time()
        rand = stress_outcome(name, test, lib, seed=11)
        gan = cem_attack(name, val, "gan", seed=1)
        raw = cem_attack(name, val, "raw", seed=1)
        adv = stress_outcome(name, test, np.stack([gan["wave"], raw["wave"]]), seed=12)
        out[name] = dict(
            random_fall_rate=float(rand[..., 0].mean()),
            random_worst_wave_fall_rate=float(rand[..., 0].mean(1).max()),
            gan_adv_fall_rate=float(adv[0, :, 0].mean()), raw_adv_fall_rate=float(adv[1, :, 0].mean()),
            gan_wave=gan["wave"].tolist(), raw_wave=raw["wave"].tolist(),
            gan_realism=float(critic_realism(gan["wave"][None])[0]),
            raw_realism=float(critic_realism(raw["wave"][None])[0]),
            gan_history=gan["history"], raw_history=raw["history"], time_s=time.time() - t0)
        print(f"  [stress] {name:20s} random {out[name]['random_fall_rate']:.3f} "
              f"GAN-adv {out[name]['gan_adv_fall_rate']:.3f} raw-adv {out[name]['raw_adv_fall_rate']:.3f} "
              f"realism gan {out[name]['gan_realism']:.2f} raw {out[name]['raw_realism']:.2f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    out["library_waves"] = lib.tolist()
    (RUNS_DIR / "stress_results.json").write_text(json.dumps(out, indent=2))
    return out


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description="Workshop 6 GAN transfer (W5)")
    ap.add_argument("--window-gan", action="store_true")
    ap.add_argument("--pert-gan", action="store_true")
    ap.add_argument("--stress", action="store_true")
    args = ap.parse_args()
    if args.window_gan:
        for init in ("w5", "scratch"):
            train_window_gan(init)
    if args.pert_gan:
        train_perturbation_gan()
    if args.stress:
        run_stress()


if __name__ == "__main__":
    main()
