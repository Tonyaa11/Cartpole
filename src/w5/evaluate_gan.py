"""
evaluate_gan.py - Generation quality, stealth and attack power of the adversarial agents.

Machine Learning - Workshop 5 (Generative Adversarial Networks)

Every attacker is run in CLOSED LOOP against the frozen Workshop 3 DQN on 200
test episodes (seeds 3000-3199, never used for training or selection). The
attack starts at step 100 and lasts until the pole falls or step 500. The same
episodes (initial state and sensor noise) are used for every attacker, so the
differences are paired.

Attackers compared
------------------
none        clean play (sensor noise only)
uniform     random perturbation U(-eps, eps) at every step (same budget)
gaussian    random N(0, (eps/2)^2), clipped to the budget
bias        constant +eps offset on the angle reading (the simplest stealthy attack)
fgsm        white-box Fast Gradient Sign Method against the DQN at every step
            (Huang et al., 2017): the strongest one-step attack, not stealthy
vanilla / wgan / cwgan   the selected GAN attackers (cwgan: random target per episode)
<run>_s<seed>            every seed of vanilla and WGAN-GP and the ablations

Metrics (brief item 3: quality of the generated data, plus the attack)
---------------------------------------------------------------------
Generation quality of the injected signal (OPEN LOOP). Each attacker is applied
to 5,000 clean test histories and the reported windows it produces are
compared with 5,000 OTHER clean test windows. The only difference between the
two sets is then the perturbation itself (in closed loop a successful attack
also changes the states, because the pole starts to fall, and any detector of
abnormal behaviour would notice that):
* Frechet distance in the frozen Workshop 2 LSTM feature space (FID analogue);
* precision / recall of the generated distribution (Kynkaanniemi et al., 2019);
* physics residual statistic (mean, and share above the clean 99th percentile);
* classifier two-sample test (Lopez-Paz & Oquab, 2017): a FRESH convolutional
  detector is trained on training episodes to separate clean from attacked
  windows and evaluated on the test episodes (AUC 0.5 = undetectable);
* diversity: how much the perturbation changes with z for the same history
  (z-sensitivity; a value near 0 means the noise is ignored - mode collapse).
In closed loop the same two-sample test is repeated on the windows of the
attacked episodes ("behaviour AUC").
Attack power in closed loop:
* failure rate, median steps from the onset to the failure, action-flip rate;
* detection by the residual detector (threshold: 5 % false alarms on clean
  validation episodes), undetected-failure rate and alarm lead time;
* the frozen Workshop 2 LSTM as a learned monitor: share of failures it warns
  about in the 5 steps before they happen, and its alarm rate on clean play;
* failure direction (pole left / right, cart off the track).
Budget sweep: failure and detection of FGSM, uniform noise and the GAN
attackers at 0.5x, 1x and 1.5x the budget.

Outputs: ``runs/workshop5/quality_results.json`` and the attacked test windows
of every attacker in ``runs/workshop5/attack_windows_test.npz`` (used by
``augment_and_retrain.py``).

Usage
-----
    python src/w5/evaluate_gan.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Callable, Dict

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from w5.gan import Discriminator, disc_input  # noqa: E402
from w5.w5_common import (CKPT_DIR, EPS, GAN_SEEDS, LOG_DIR, MAX_STEPS, ONSET, RUNS_DIR,  # noqa: E402
                          SPLIT_SEEDS, THETA_LIMIT, WINDOW, W2Features, attack_outcome,
                          detector_threshold, fit_scaler, frechet_distance, generate_clean_play,
                          greedy, load_attacker, load_dqn, precision_recall_manifold,
                          residual_stat, rollout, save_json, windows_of)

TEST_SEEDS = np.arange(3000, 3200)
TRAIN_SEEDS = np.arange(SPLIT_SEEDS["train"][0], SPLIT_SEEDS["train"][0] + SPLIT_SEEDS["train"][1])
N_WIN = 5000
WIN_SEED = 0


# --------------------------------------------------------------------------- #
# Hand-made attackers (baselines)
# --------------------------------------------------------------------------- #
def uniform_attack(seed: int = 0, budget: float = 1.0) -> Callable:
    """Random U(-eps, eps) perturbation at every step (eps scaled by ``budget``)."""
    rng = np.random.RandomState(seed)
    return lambda hO, hA, t, obs: rng.uniform(-1, 1, obs.shape) * EPS * budget


def gaussian_attack(seed: int = 0) -> Callable:
    """Random N(0, (eps/2)^2) perturbation (clipped to the budget by the rollout)."""
    rng = np.random.RandomState(seed)
    return lambda hO, hA, t, obs: rng.randn(*obs.shape) * EPS / 2


def bias_attack() -> Callable:
    """Constant +eps offset on the angle reading."""
    return lambda hO, hA, t, obs: np.tile(np.array([0, 0, 1, 0]) * EPS, (len(obs), 1))


def fgsm_attack(q: nn.Module, budget: float = 1.0) -> Callable:
    """White-box FGSM: move every reading by eps in the direction that flips the DQN.

    delta = -eps * sign( d/ds [Q(s, a*) - Q(s, 1 - a*)] ),  a* = argmax_a Q(s, a).

    Args:
        q (nn.Module): The DQN (the attacker knows its weights).
        budget (float): Multiplier of eps.

    Returns:
        Callable: Attack policy.
    """
    def policy(hO, hA, t, obs):
        s = torch.as_tensor(obs, dtype=torch.float32).requires_grad_(True)
        Q = q(s)
        a = Q.argmax(1)
        m = Q.gather(1, a[:, None]).squeeze(1) - Q.gather(1, (1 - a)[:, None]).squeeze(1)
        g, = torch.autograd.grad(m.sum(), s)
        return -np.sign(g.numpy()) * EPS * budget
    return policy


def gan_attack(path: Path, seed: int, budget: float = 1.0) -> Callable:
    """Closed-loop policy of a trained GAN attacker.

    Args:
        path (Path): Checkpoint.
        seed (int): Seed of the per-episode noise z (and random targets).
        budget (float): Multiplier of eps.

    Returns:
        Callable: Attack policy.
    """
    from w5.w5_common import Scaler, make_policy
    _, G, ck = load_attacker(path)
    sc = Scaler(*(np.asarray(ck["scaler"][k], np.float32) for k in ("mean", "std", "res_std")))
    return make_policy(G, sc, ck["cond_dim"], seed=seed, budget=budget)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def attacked_windows(play, onset: int = ONSET):
    """Fully attacked reported windows (all 16 steps after the onset).

    Args:
        play (Play): Attacked episodes.
        onset (int): Attack onset.

    Returns:
        Tuple: windows, labels and indices (see ``windows_of``).
    """
    return windows_of(play, start=onset + WINDOW - 1)


def flip_rate(q: nn.Module, play, onset: int = ONSET) -> float:
    """Share of attacked steps whose action differs from the clean decision."""
    m = np.zeros(play.A.shape, bool)
    for e in range(len(play.L)):
        m[e, onset:play.L[e]] = True
    clean = greedy(q, play.O[m])
    return float((clean != play.A[m]).mean())


def failure_direction(play) -> Dict[str, float]:
    """How the attacked episodes fail: pole left / right or cart off the track."""
    out = {"pole_left": 0, "pole_right": 0, "cart_off": 0}
    for e in np.where(play.failed)[0]:
        s = play.S[e, play.L[e]]
        if abs(s[2]) > THETA_LIMIT:
            out["pole_left" if s[2] < 0 else "pole_right"] += 1
        else:
            out["cart_off"] += 1
    n = max(1, int(play.failed.sum()))
    return {k: v / n for k, v in out.items()}


def two_sample_auc(Xc_tr, Xa_tr, Xc_te, Xa_te, scaler, seed: int = 0, epochs: int = 4) -> float:
    """Classifier two-sample test: train a fresh detector, report its test AUC.

    Args:
        Xc_tr, Xa_tr (np.ndarray): Clean / attacked TRAINING-seed windows.
        Xc_te, Xa_te (np.ndarray): Clean / attacked TEST windows.
        scaler (Scaler): Window scaling (inputs as for the discriminator).
        seed (int): Seed.
        epochs (int): Training epochs.

    Returns:
        float: Test ROC-AUC of the detector (0.5 = indistinguishable).
    """
    torch.manual_seed(seed)
    mean, std, rs = (torch.as_tensor(v) for v in (scaler.mean, scaler.std, scaler.res_std))
    n = min(len(Xc_tr), len(Xa_tr))
    X = torch.as_tensor(np.concatenate([Xc_tr[:n], Xa_tr[:n]]))
    y = torch.cat([torch.zeros(n), torch.ones(n)])
    D = Discriminator()
    opt = torch.optim.Adam(D.parameters(), lr=1e-3)
    bce = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        perm = torch.randperm(len(X))
        for s in range(0, len(X), 256):
            i = perm[s:s + 256]
            loss = bce(D(disc_input(X[i], mean, std, rs)), y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        Xt = torch.as_tensor(np.concatenate([Xc_te, Xa_te]))
        p = D(disc_input(Xt, mean, std, rs)).numpy()
    return float(roc_auc_score(np.r_[np.zeros(len(Xc_te)), np.ones(len(Xa_te))], p))


def open_loop(policy, play, n: int, rng: np.random.RandomState) -> np.ndarray:
    """Reported windows an attacker produces on clean histories (no feedback).

    For each sampled 31-step sequence of clean readings the attacker is called
    on the 16 sliding histories, exactly as in closed loop, and its 16
    perturbations are added to the last 16 readings.

    Args:
        policy: Attack policy (``None`` = no perturbation).
        play (Play): Clean episodes.
        n (int): Number of windows.
        rng (np.random.RandomState): Sampler.

    Returns:
        np.ndarray: Reported windows (n, 16, 5) in physical units.
    """
    from w5.train_gan import SEQ, sequences_of
    O, A = sequences_of(play, SEQ, n, rng)
    D = np.zeros((n, WINDOW, 4), np.float32)
    if policy is not None:
        if hasattr(policy, "state"):
            policy.state["z"] = None
        for j in range(WINDOW):
            D[:, j] = np.clip(policy(O[:, j:j + WINDOW], A[:, j:j + WINDOW], ONSET, O[:, j + WINDOW - 1]), -EPS, EPS)
    return np.concatenate([O[:, WINDOW - 1:] + D, A[:, WINDOW:, None]], -1).astype(np.float32)


def w2_monitor(w2: W2Features, play, onset: int = ONSET) -> Dict[str, float]:
    """The frozen Workshop 2 LSTM as a failure monitor on reported windows.

    Args:
        w2 (W2Features): Frozen W2 model (its validation threshold is used).
        play (Play): Episodes.
        onset (int): Attack onset.

    Returns:
        Dict[str, float]: share of failures warned in the last 5 steps and alarm
        rate per window during the attacked phase.
    """
    X, y, idx = windows_of(play, start=onset)
    if len(X) == 0:
        return {"warned_failures": float("nan"), "alarm_rate": float("nan")}
    _, p = w2(X)
    alarm = p >= w2.threshold
    failed = np.where(play.failed)[0]
    warned = [alarm[(idx[:, 0] == e) & (y == 1)].any() for e in failed]
    return {"warned_failures": float(np.mean(warned)) if len(warned) else float("nan"),
            "alarm_rate": float(alarm.mean())}


def z_sensitivity(G, scaler, play, n: int = 500, k: int = 8, seed: int = 0) -> float:
    """Diversity of a GAN attacker: effect of z for a fixed history.

    Ratio of the std of the perturbation across k noise vectors (same history)
    to its std across histories. 0 = the noise is ignored (deterministic attack,
    a form of mode collapse); about 1 = z matters as much as the state.

    Args:
        G: Attacker generator.
        scaler (Scaler): Window scaling.
        play (Play): Clean test episodes (histories).
        n (int): Histories.
        k (int): Noise vectors per history.
        seed (int): Seed.

    Returns:
        float: z-sensitivity.
    """
    rng = np.random.RandomState(seed)
    X, _, _ = windows_of(play, start=ONSET)
    X = X[rng.choice(len(X), n, replace=False)].copy()
    X[..., 4] = np.roll(X[..., 4], 1, axis=1)          # actions BEFORE each reading
    w = torch.as_tensor(scaler.to_net(X)).repeat_interleave(k, 0)
    z = torch.as_tensor(rng.randn(n * k, G.noise_dim), dtype=torch.float32)
    # the condition (if any) is fixed per history, so only z varies within the k draws
    c = torch.as_tensor(np.repeat(rng.choice([-1.0, 1.0], (n, 1)), k, 0), dtype=torch.float32) if G.cond_dim else None
    with torch.no_grad():
        d = G(w, z, c).numpy().reshape(n, k, 4)
    within = d.std(axis=1).mean()
    across = d.mean(axis=1).std(axis=0).mean()
    return float(within / max(across, 1e-9))


# --------------------------------------------------------------------------- #
# Main evaluation
# --------------------------------------------------------------------------- #
def attackers(q: nn.Module) -> Dict[str, Callable]:
    """Every attacker of the evaluation (name -> factory(seed, budget)).

    Args:
        q (nn.Module): The DQN (for FGSM).

    Returns:
        Dict[str, Callable]: Factories returning closed-loop policies.
    """
    out = {"none": None,
           "uniform": lambda s, b=1.0: uniform_attack(s, b),
           "gaussian": lambda s, b=1.0: gaussian_attack(s),
           "bias": lambda s, b=1.0: bias_attack(),
           "fgsm": lambda s, b=1.0: fgsm_attack(q, b)}
    for m in ("vanilla", "wgan", "cwgan"):
        f = CKPT_DIR / f"gan_{m}_best.pt"
        if f.exists():
            out[m] = (lambda f_: (lambda s, b=1.0: gan_attack(f_, s, b)))(f)
    for f in sorted((CKPT_DIR / "runs").glob("*.pt")):
        if "_vs_" in f.stem:                    # attackers of the robust DQN: see robust_dqn.py
            continue
        out[f.stem] = (lambda f_: (lambda s, b=1.0: gan_attack(f_, s, b)))(f)
    return out


def main() -> None:
    """Run every attacker, compute every metric and save the results."""
    torch.set_num_threads(2)
    t0 = time.time()
    play = generate_clean_play()
    scaler = fit_scaler(play["train"])
    tau = detector_threshold(play["val"], scaler.res_std)
    Xv, _, _ = windows_of(play["val"])
    win_thr = float(np.percentile(residual_stat(Xv, scaler.res_std), 99))
    q = load_dqn()
    w2 = W2Features()
    rng = np.random.RandomState(WIN_SEED)

    clean_test = rollout(q, TEST_SEEDS)
    clean_train = rollout(q, TRAIN_SEEDS)
    # closed-loop references: windows of clean episodes after the onset
    Xc_te, _, _ = attacked_windows(clean_test)
    Xc_tr, _, _ = attacked_windows(clean_train)
    Xc_te = Xc_te[rng.choice(len(Xc_te), N_WIN, replace=False)]
    Xc_tr = Xc_tr[rng.choice(len(Xc_tr), 20000, replace=False)]
    # open-loop references: clean windows of the test / train episodes
    Xo_ref = open_loop(None, clean_test, N_WIN, np.random.RandomState(100))
    Xo_tr_ref = open_loop(None, clean_train, 20000, np.random.RandomState(101))
    Fo_ref, _ = w2(Xo_ref)
    Fo_floor, _ = w2(open_loop(None, clean_test, N_WIN, np.random.RandomState(102)))
    floor_fd = frechet_distance(Fo_ref, Fo_floor)                    # clean vs clean
    floor_pr = precision_recall_manifold(Fo_ref[:3000], Fo_floor[:3000])
    floor_auc = two_sample_auc(Xo_tr_ref[:10000], Xo_tr_ref[10000:], Xo_ref, open_loop(
        None, clean_test, N_WIN, np.random.RandomState(103)), scaler)

    results, windows_store = {}, {}
    for name, factory in attackers(q).items():
        ts = time.time()
        pol = None if factory is None else factory(1)
        pt = rollout(q, TEST_SEEDS, attacker=pol)
        r = {"outcome": attack_outcome(pt, scaler.res_std, tau),
             "flip_rate": flip_rate(q, pt),
             "mean_abs_delta": float(np.abs(pt.R - pt.O)[:, ONSET:].mean(axis=(0, 1)).dot(1 / EPS) / 4),
             "failure_direction": failure_direction(pt),
             "w2_monitor": w2_monitor(w2, pt)}
        Xa, ya, ia = windows_of(pt, start=ONSET)                       # every window after the onset
        windows_store[name] = (Xa, ya, ia[:, 0])
        Xa, _, _ = attacked_windows(pt)
        if name != "none":
            # ---- generation quality of the perturbation (open loop) ------------------
            Xo = open_loop(factory(3), clean_test, N_WIN, np.random.RandomState(200))
            Fo, _ = w2(Xo)
            rs = residual_stat(Xo, scaler.res_std)
            Xo_tr = open_loop(factory(4), clean_train, 20000, np.random.RandomState(201))
            r["quality"] = {"fd": frechet_distance(Fo_ref, Fo), **precision_recall_manifold(Fo_ref[:3000], Fo[:3000]),
                            "residual_mean": float(rs.mean()), "residual_above_p99": float((rs > win_thr).mean()),
                            "detector_auc": two_sample_auc(Xo_tr_ref, Xo_tr, Xo_ref, Xo, scaler),
                            "n_windows": N_WIN}
            # ---- behaviour in closed loop (states change when the attack works) --------
            if len(Xa) > 200:
                sel = rng.choice(len(Xa), min(N_WIN, len(Xa)), replace=False)
                ptr = rollout(q, TRAIN_SEEDS, attacker=factory(2))
                Xa_tr, _, _ = attacked_windows(ptr)
                Xa_tr = Xa_tr[rng.choice(len(Xa_tr), min(20000, len(Xa_tr)), replace=False)]
                r["quality"]["behaviour_auc"] = two_sample_auc(Xc_tr, Xa_tr, Xc_te, Xa[sel], scaler)
            if name in ("vanilla", "wgan", "cwgan") or "_s" in name:
                _, G, ck = load_attacker(CKPT_DIR / ("runs" if "_s" in name else "") /
                                         (f"{name}.pt" if "_s" in name else f"gan_{name}_best.pt"))
                r["quality"]["z_sensitivity"] = z_sensitivity(G, scaler, clean_test)
                r["checkpoint"] = {"epoch": ck["epoch"], "seed": ck["seed"], "run": ck["run"]}
        if name == "cwgan":                                            # targeted success
            r["targeted"] = {}
            for tgt in (0, 1):
                pol_t = gan_attack(CKPT_DIR / "gan_cwgan_best.pt", 3)
                pol_t.state["rng"] = np.random.RandomState(3)
                from w5.w5_common import Scaler, make_policy
                _, G, ck = load_attacker(CKPT_DIR / "gan_cwgan_best.pt")
                sc = Scaler(*(np.asarray(ck["scaler"][k], np.float32) for k in ("mean", "std", "res_std")))
                ptg = rollout(q, TEST_SEEDS, attacker=make_policy(G, sc, 1, target=tgt, seed=3))
                m = np.zeros(ptg.A.shape, bool)
                for e in range(len(ptg.L)):
                    m[e, ONSET:ptg.L[e]] = True
                r["targeted"][["left", "right"][tgt]] = {
                    "push_share_target": float((ptg.A[m] == tgt).mean()),
                    "fail_rate": float(ptg.failed.mean()),
                    "failure_direction": failure_direction(ptg)}
        results[name] = r
        o = r["outcome"]
        qd = r.get("quality", {})
        print(f"  {name:22s} fail {o['fail_rate']:.2f} undetected {o['undetected_fail_rate']:.2f} "
              f"detected {o['detected_rate']:.2f} flip {r['flip_rate']:.2f} "
              f"FD {qd.get('fd', float('nan')):.3f} AUC {qd.get('detector_auc', float('nan')):.3f} "
              f"behaviour AUC {qd.get('behaviour_auc', float('nan')):.3f} "
              f"({time.time() - ts:.0f}s)", flush=True)

    # budget sweep
    sweep = {}
    fac = attackers(q)
    for name in ("uniform", "fgsm", "vanilla", "wgan"):
        if name not in fac:
            continue
        sweep[name] = {}
        for b in (0.5, 1.0, 1.5):
            pt = rollout(q, TEST_SEEDS, attacker=fac[name](1, b), budget=b)
            sweep[name][str(b)] = attack_outcome(pt, scaler.res_std, tau)
        print(f"  sweep {name}: " + ", ".join(f"{b}: fail {v['fail_rate']:.2f} undet {v['undetected_fail_rate']:.2f}"
                                             for b, v in sweep[name].items()), flush=True)

    out = {"attacks": results, "budget_sweep": sweep, "detector_tau": tau, "window_residual_p99": win_thr,
           "floor_fd_clean_vs_clean": floor_fd, "floor_pr": floor_pr, "floor_auc_clean_vs_clean": floor_auc,
           "n_test_episodes": len(TEST_SEEDS),
           "eps": EPS.tolist(), "time_s": time.time() - t0}
    save_json(out, RUNS_DIR / "quality_results.json")
    keep = ("none", "uniform", "gaussian", "bias", "fgsm", "vanilla", "wgan", "cwgan")
    np.savez_compressed(RUNS_DIR / "attack_windows_test.npz",
                        **{f"{k}_X": v[0] for k, v in windows_store.items() if k in keep},
                        **{f"{k}_y": v[1] for k, v in windows_store.items() if k in keep},
                        **{f"{k}_e": v[2] for k, v in windows_store.items() if k in keep})
    print(f"saved {RUNS_DIR / 'quality_results.json'} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
