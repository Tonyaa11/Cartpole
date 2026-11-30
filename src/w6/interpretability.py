"""
interpretability.py - Explanations for the fall predictor and the assist controllers.

Machine Learning - Workshop 6 (Medical Robotics Control Adaptation, Team 5)

The models of this workshop read short multichannel time series, not images,
so the saliency methods of the brief are adapted to (time step x channel)
inputs:

Fall predictor (fine-tuned W2 LSTM)
    * Integrated gradients (Sundararajan et al., 2017) from a quiet-standing
      baseline (all CartPole coordinates 0, no assist). Each attribution says
      how much one channel at one time step pushed the fall risk up or down.
      Attributions sum to p(window) - p(baseline) in logit space
      (completeness).
    * Occlusion per channel: the risk drop when one channel is replaced by its
      quiet-standing value.
    * Validation against biomechanics. The extrapolated centre of mass
      XcoM = x + v / omega0 (Hof et al., 2005) says that the COM position AND
      velocity near the end of the window should drive the risk. The checks
      are: channel shares, recency, rank correlation with the XcoM margin, a
      deletion test against random deletion, and a model-randomisation sanity
      check (Adebayo et al., 2018).
    * 12 test cases (true / false positives and negatives) for the
      qualitative review.

Controllers
    * Policy maps over the (sway angle, sway velocity) plane.
    * Effective gains d tau / d theta and d tau / d theta_dot around quiet
      stance (secant over a moderate sway), compared with the tuned PD (a
      clinician can read "stiffness" and "damping").

Usage
-----
    python src/w6/interpretability.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from w1.dataset import ROOT_DIR  # noqa: E402
from w2.model import build_model  # noqa: E402
from w6.medical_preprocessing import CP_COLS, exo_to_action, load_split, load_trials, usable_rows  # noqa: E402

RUNS_DIR = ROOT_DIR / "runs" / "workshop6"
CKPT_DIR = ROOT_DIR / "checkpoints" / "workshop6"
OUT_JSON = RUNS_DIR / "explanations.json"
MAIN = "lstm_finetune_s42"
torch.set_num_threads(2)


def load_predictor(name: str = MAIN):
    """Load a W6 predictor checkpoint.

    Args:
        name (str): Run name.

    Returns:
        tuple: (model, mean, scale, meta).
    """
    ck = torch.load(CKPT_DIR / f"pred_{name}.pt", map_location="cpu", weights_only=False)
    m = build_model(ck["model_cfg"])
    m.load_state_dict(ck["model_state"])
    return m.eval(), np.asarray(ck["scaler_mean"]), np.asarray(ck["scaler_scale"]), ck["meta"]


def _logit(model, X: torch.Tensor) -> torch.Tensor:
    """Logits of standardised windows (all windows have 16 real steps)."""
    lengths = torch.full((len(X),), X.shape[1], dtype=torch.long)
    return model(X, lengths)


def integrated_gradients(model, Xz: np.ndarray, base: np.ndarray, steps: int = 32) -> np.ndarray:
    """Integrated gradients of the logit (Riemann midpoint rule).

    Args:
        model: Predictor (eval mode).
        Xz (np.ndarray): Standardised windows ``(n, 16, 5)``.
        base (np.ndarray): Standardised baseline window ``(16, 5)``.
        steps (int): Interpolation steps.

    Returns:
        np.ndarray: Attributions ``(n, 16, 5)``.
    """
    model.eval()           # eval mode: no dropout (CPU RNNs support backward in eval mode)
    x = torch.as_tensor(Xz, dtype=torch.float32)
    b = torch.as_tensor(base, dtype=torch.float32)[None]
    total = torch.zeros_like(x)
    for k in range(steps):
        a = (k + 0.5) / steps
        xi = (b + a * (x - b)).requires_grad_(True)
        g = torch.autograd.grad(_logit(model, xi).sum(), xi)[0]
        total += g
    return ((x - b) * total / steps).detach().numpy()


@torch.no_grad()
def prob(model, Xz: np.ndarray) -> np.ndarray:
    """Fall probabilities of standardised windows."""
    return torch.sigmoid(_logit(model, torch.as_tensor(Xz, dtype=torch.float32))).numpy()


def explain_predictor() -> Dict:
    """Global and case-level explanations of the main fall predictor.

    Returns:
        Dict: Channel / time attribution profiles, validation checks and the
        12 qualitative cases.
    """
    model, mean, scale, meta = load_predictor()
    thr = meta["thr_f1"]
    d = load_split("test")
    rows = usable_rows(d)
    F = np.concatenate([d["cp"], d["action"][:, None]], axis=1)
    Fz = np.clip((F - mean) / scale, -8, 8).astype(np.float32)
    idx = rows[:, None] + np.arange(-15, 1)[None, :]
    y = d["label"][rows]
    preds = np.load(RUNS_DIR / "preds" / f"{MAIN}.npz")["p_test"]
    base = np.clip((np.array([0, 0, 0, 0, exo_to_action(np.zeros(1))[0]]) - mean) / scale, -8, 8)
    base = np.repeat(base[None], 16, axis=0).astype(np.float32)
    rng = np.random.RandomState(0)

    # ---- global profile on random positive / negative windows -----------------
    pos = rng.choice(np.flatnonzero(y == 1), 600, replace=False)
    neg = rng.choice(np.flatnonzero(y == 0), 600, replace=False)
    out = {"channels": CP_COLS, "threshold": thr}
    for lab, sel in (("pos", pos), ("neg", neg)):
        A = integrated_gradients(model, Fz[idx[sel]], base)
        absA = np.abs(A)
        out[f"channel_share_{lab}"] = (absA.sum((0, 1)) / absA.sum()).tolist()
        out[f"time_profile_{lab}"] = (absA.sum((0, 2)) / absA.sum()).tolist()
        out[f"signed_channel_{lab}"] = A.sum(1).mean(0).tolist()
        if lab == "pos":
            A_pos = A
    # completeness check: sum of attributions vs logit difference
    lg = lambda p: np.log(p / (1 - p))  # noqa: E731
    p_sel, p_base = prob(model, Fz[idx[pos[:200]]]), prob(model, base[None])[0]
    out["completeness_error"] = float(np.mean(np.abs(A_pos[:200].sum((1, 2)) - (lg(p_sel) - lg(p_base)))))
    out["recent_share_pos"] = float(np.sum(out["time_profile_pos"][-5:]))   # last 100 ms

    # ---- agreement with biomechanics: XcoM margin -----------------------------
    from scipy.stats import spearmanr
    xc = np.abs(d["xcom_n"][rows])
    sample = rng.choice(len(rows), 20000, replace=False)
    out["spearman_risk_vs_xcom"] = float(spearmanr(preds[sample], xc[sample]).correlation)
    # (over ALL windows both scores are ~0 and their ranking is noise, so we also
    #  compare the ordering of the pre-fall windows and the overlap of the top 2 %)
    out["spearman_pos_vs_xcom"] = float(spearmanr(preds[y == 1], xc[y == 1]).correlation)
    k = int(0.02 * len(preds))
    out["top2_overlap_xcom"] = float(len(set(np.argsort(-preds)[:k]) & set(np.argsort(-xc)[:k])) / k)
    # false alarms that are in fact early warnings (fall within 1.5 s, beyond the 0.5 s label)
    tri_all = load_trials()
    tri_t = tri_all[tri_all.split == "test"].set_index("episode")
    ep_r = d["episode"][rows]
    fell_r = tri_t.loc[ep_r, "fell"].to_numpy()
    to_fall = np.where(fell_r, tri_t.loc[ep_r, "n_steps"].to_numpy() - d["t_idx"][rows], 10 ** 6)
    fp = (preds >= thr) & (y == 0)
    out["fp_count"] = int(fp.sum())
    out["fp_near_fall_share"] = float(np.mean(to_fall[fp] <= 75))

    # ---- occlusion per channel (replace channel by quiet stance) --------------
    Xp = Fz[idx[pos]]
    p0 = prob(model, Xp)
    occ = []
    for c in range(5):
        Xo = Xp.copy()
        Xo[..., c] = base[:, c]
        occ.append(float(np.mean(p0 - prob(model, Xo))))
    out["occlusion_drop_pos"] = occ

    # ---- deletion test: top-k attributed cells vs random cells ----------------
    k = 8
    flat = np.abs(A_pos).reshape(len(A_pos), -1)
    top = np.argsort(-flat, axis=1)[:, :k]
    Xd, Xr = Xp.copy().reshape(len(Xp), -1), Xp.copy().reshape(len(Xp), -1)
    bflat = base.reshape(-1)
    for i in range(len(Xp)):
        Xd[i, top[i]] = bflat[top[i]]
        r = rng.choice(flat.shape[1], k, replace=False)
        Xr[i, r] = bflat[r]
    out["deletion_drop_top"] = float(np.mean(p0 - prob(model, Xd.reshape(Xp.shape))))
    out["deletion_drop_random"] = float(np.mean(p0 - prob(model, Xr.reshape(Xp.shape))))
    out["deletion_k"] = k

    # ---- model-randomisation sanity check (Adebayo et al., 2018) ---------------
    torch.manual_seed(0)                       # reproducible random-weight model
    rnd = build_model(torch.load(CKPT_DIR / f"pred_{MAIN}.pt", map_location="cpu",
                                 weights_only=False)["model_cfg"]).eval()
    A_rnd = integrated_gradients(rnd, Xp[:200], base)
    from scipy.stats import spearmanr as sp
    rho = [sp(np.abs(A_pos[i]).ravel(), np.abs(A_rnd[i]).ravel()).correlation for i in range(200)]
    out["randomisation_spearman"] = float(np.nanmean(rho))

    # ---- 12 qualitative cases ---------------------------------------------------
    alarm = preds >= thr
    tri = load_trials()
    tri = tri[tri.split == "test"].set_index("episode")
    groups = {"TP": np.flatnonzero(alarm & (y == 1)), "FN": np.flatnonzero(~alarm & (y == 1)),
              "FP": np.flatnonzero(alarm & (y == 0)), "TN": np.flatnonzero(~alarm & (y == 0))}
    want = {"TP": 4, "FN": 3, "FP": 3, "TN": 2}
    cases = []
    for g, n in want.items():
        cand = groups[g]
        if g == "TN":   # informative negatives: the patient is being perturbed
            cand = cand[np.abs(d["accel"][rows][cand]) > 1.0]
        if g == "FP":   # spread over different causes: one during a dropout
            drop = cand[d["missing"][rows][cand] > 0]
            cand = np.r_[drop[:1], cand] if len(drop) else cand
        pick = cand[:: max(1, len(cand) // (n * 7))][:n] if len(cand) else []
        for j in pick:
            r = rows[j]
            A = integrated_gradients(model, Fz[idx[j]][None], base)[0]
            ep = int(d["episode"][r])
            steps_to_fall = int(tri.loc[ep, "n_steps"] - d["t_idx"][r]) if tri.loc[ep, "fell"] else None
            cases.append(dict(kind=g, row=int(r), episode=ep, pid=int(d["pid"][r]), prob=float(preds[j]),
                              label=int(y[j]), steps_to_fall=steps_to_fall,
                              fall_side=int(tri.loc[ep, "fall_side"]) if tri.loc[ep, "fell"] else 0,
                              window=F[idx[j]].tolist(), attribution=A.tolist(),
                              channel_share=(np.abs(A).sum(0) / np.abs(A).sum()).tolist(),
                              missing=float(d["missing"][idx[j]].mean()),
                              accel=float(np.abs(d["accel"][idx[j]]).max()),
                              xcom_last=float(d["xcom_n"][r])))
    out["cases"] = cases
    return out


def explain_controllers() -> Dict:
    """Policy maps and local gains of the assist controllers.

    Returns:
        Dict: Grids of torque over (theta, theta_dot) and local gains.
    """
    from w6.controllers import load_controller
    from w6.medical_preprocessing import load_cohort
    coh = load_cohort()
    one = coh[coh.split == "test"].iloc[:1].reset_index(drop=True)
    th = np.linspace(-0.25, 0.25, 41)
    om = np.linspace(-1.0, 1.0, 41)
    TT, OO = np.meshgrid(th, om)
    n = TT.size
    out = {"theta": th.tolist(), "theta_dot": om.tolist()}
    big = __import__("pandas").concat([one] * n, ignore_index=True)
    h, xr = float(one.h[0]), float(one.x_ref[0])
    heel, toe = float(one.x_heel[0]), float(one.x_toe[0])
    from w6.medical_preprocessing import OMEGA_CP
    from w6.balance_env import patient_omega0
    w_ratio = OMEGA_CP / float(patient_omega0(np.array([h]))[0])

    def phys(theta_cp, thdot_cp):
        # inverse of the CartPole-coordinate mapping (for the PD controllers)
        u = theta_cp / 0.2095
        x_com = xr + np.where(u >= 0, u * (toe - xr), u * (xr - heel))
        v = thdot_cp / 0.2095 / w_ratio
        v_com = np.where(v >= 0, v * (toe - xr), v * (xr - heel))
        return x_com, v_com

    x_com, v_com = phys(TT.ravel(), OO.ravel())
    obs = {"cp_full": np.stack([np.zeros(n), np.zeros(n), TT.ravel(), OO.ravel()], axis=1),
           "x_com": x_com, "v_com": v_com, "x_ref": np.full(n, xr), "cmd_prev": np.zeros(n)}
    for name in ("pd", "gravity", "dqn2_zeroshot", "dqn5_finetune_s42", "dqn5_scratch_s42", "ppo_scratch_s42"):
        try:
            c = load_controller(name, big)
        except FileNotFoundError:
            continue
        c.reset(n)
        tau = c.act(obs).reshape(TT.shape)
        out[name] = tau.tolist()
        # effective (secant) gains around quiet stance: 24 % of the sway limit and 0.25 CartPole
        # units of sway velocity (large enough to see the response of discrete DQN policies)
        e, ev = 0.05, 0.25
        pts = np.array([[0, 0], [e, 0], [0, ev]])
        xc, vc = phys(pts[:, 0], pts[:, 1])
        o0 = {"cp_full": np.stack([np.zeros(3), np.zeros(3), pts[:, 0], pts[:, 1]], axis=1),
              "x_com": xc, "v_com": vc, "x_ref": np.full(3, xr), "cmd_prev": np.zeros(3)}
        c2 = load_controller(name, big.iloc[:3].reset_index(drop=True))
        c2.reset(3)
        t = c2.act(o0)
        out[f"{name}_gain_theta"] = float((t[1] - t[0]) / e)
        out[f"{name}_gain_thetadot"] = float((t[2] - t[0]) / ev)
        out[f"{name}_sign_agreement_pd"] = None
    if "pd" in out:
        pdm = np.sign(np.array(out["pd"]))
        for name in ("gravity", "dqn2_zeroshot", "dqn5_finetune_s42", "dqn5_scratch_s42", "ppo_scratch_s42"):
            if name in out:
                out[f"{name}_sign_agreement_pd"] = float(np.mean(np.sign(np.array(out[name])) == pdm))
    out["patient"] = one[["pid", "h", "x_ref", "x_heel", "x_toe"]].to_dict("records")[0]
    return out


def main() -> None:
    """Command-line entry point."""
    R = {"predictor": explain_predictor(), "controllers": explain_controllers()}
    OUT_JSON.write_text(json.dumps(R, indent=1, default=float))
    p = R["predictor"]
    print("channel share (pos):", np.round(p["channel_share_pos"], 3))
    print("recent share:", round(p["recent_share_pos"], 3), "| deletion top vs random:",
          round(p["deletion_drop_top"], 3), round(p["deletion_drop_random"], 3),
          "| randomisation rho:", round(p["randomisation_spearman"], 3),
          "| spearman risk vs XcoM (pre-fall windows):", round(p["spearman_pos_vs_xcom"], 3),
          "| top-2% overlap:", round(p["top2_overlap_xcom"], 3), "| FP near a fall:", round(p["fp_near_fall_share"], 3))
    print(f"saved {OUT_JSON}")


if __name__ == "__main__":
    main()
