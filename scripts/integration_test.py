"""
integration_test.py  —  End-to-end pipeline test for all six workshops.

Each workshop test loads real data/checkpoints and runs the pipeline at minimal
scale (a few episodes / one partition) to catch import errors, shape mismatches
and broken file paths before submitting. A first, fast "repository" check runs
for every call:

* every ``import`` written in ``src/`` and ``scripts/`` resolves from the ``src``
  root (this catches stale module names after moving files, even inside
  functions that the other tests never call);
* every sweep checkpoint listed in ``runs/workshop3/sweep_results.json`` exists;
* the stored Workshop 3 test results contain the W2 policy and the W2 danger
  rate that the Workshop 3 report quotes;
* the installed scikit-learn is the pinned version that reproduces the reports
  (a WARN, not a failure: the pipeline still runs, but tree-model numbers can
  change slightly).

Usage
-----
    python scripts/integration_test.py           # all workshops
    python scripts/integration_test.py --w 1 2   # specific workshops (repository checks always run)
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

PINNED_SKLEARN = "1.6.1"   # must match requirements.txt

PASS = "  PASS"
FAIL = "  FAIL"
SKIP = "  SKIP"
WARN = "  WARN"


def _header(title: str) -> None:
    """Print a section header."""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print("=" * 60)


def _check(label: str, cond: bool, detail: str = "") -> bool:
    """Print PASS / FAIL for one check and return the condition.

    Args:
        label (str): What is being checked.
        cond (bool): Result of the check.
        detail (str): Optional extra information.

    Returns:
        bool: ``cond`` (so checks can be chained with ``ok &= ...``).
    """
    icon = PASS if cond else FAIL
    suffix = f"  ({detail})" if detail else ""
    print(f"{icon}  {label}{suffix}")
    return cond


# ---------------------------------------------------------------------------
# Repository consistency (always run, a few seconds)
# ---------------------------------------------------------------------------

def unresolved_imports() -> list[str]:
    """Find absolute imports in ``src/`` and ``scripts/`` that do not resolve.

    Every script inserts ``src/`` into ``sys.path`` and imports the workshop
    packages as ``w1.*`` ... ``w4.*``. A bare ``import dataset`` or ``from
    sequences import ...`` only works by accident (when the script happens to
    run from that folder), so it is reported. Imports inside functions are
    checked too, because the AST is scanned, not executed.

    Returns:
        list[str]: One "file:line: module" entry per unresolved import.
    """
    bad = []
    files = sorted(list(SRC.rglob("*.py")) + list((ROOT / "scripts").glob("*.py")))
    for f in files:
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            else:
                continue
            for name in names:
                try:
                    found = importlib.util.find_spec(name) is not None
                except (ModuleNotFoundError, ValueError):
                    found = False
                if not found:
                    bad.append(f"{f.relative_to(ROOT)}:{node.lineno}: {name}")
    return bad


def scripts_without_src_path() -> list[str]:
    """Find modules that import the workshop packages but never add ``src/`` to ``sys.path``.

    When a file is run as a script (``python src/w3/env.py``) Python only puts its
    own folder on the path, so ``from w3.common import ...`` works only if the file
    first inserts ``src/`` (the convention of every script of the repository).

    Returns:
        list[str]: Files that import ``w1``-``w4`` without that line.
    """
    marker = "sys.path.insert(0, str(Path(__file__).resolve().parent.parent))"
    bad = []
    for f in sorted(SRC.rglob("*.py")):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        uses_pkg = any(
            (isinstance(n, ast.ImportFrom) and n.level == 0 and (n.module or "").split(".")[0] in {"w1", "w2", "w3", "w4"})
            or (isinstance(n, ast.Import) and any(a.name.split(".")[0] in {"w1", "w2", "w3", "w4"} for a in n.names))
            for n in ast.walk(tree))
        # files directly in src/ (train.py, evaluate.py, ...) insert their own folder instead
        mk = marker if f.parent != SRC else "sys.path.insert(0, str(Path(__file__).resolve().parent))"
        if uses_pkg and mk not in f.read_text(encoding="utf-8"):
            bad.append(str(f.relative_to(ROOT)))
    return bad


def test_repo() -> bool:
    """Static checks that need no training: imports, paths, stored results."""
    _header("Repository — imports, paths, stored results")
    ok = True

    # Run with only src/ (and the installed packages) on the path, as the scripts do
    saved_path = list(sys.path)
    sys.path[:] = [str(SRC)] + [p for p in saved_path
                                if p and Path(p).resolve() not in (ROOT, ROOT / "scripts")
                                and not Path(p).resolve().is_relative_to(SRC)]
    try:
        bad = unresolved_imports()
    finally:
        sys.path[:] = saved_path
    ok &= _check("every import resolves from src/", not bad,
                 "; ".join(bad[:5]) + (" ..." if len(bad) > 5 else ""))
    no_path = scripts_without_src_path()
    ok &= _check("modules importing w1-w4 add src/ to sys.path (run as scripts)", not no_path,
                 ", ".join(no_path))

    sweep_file = ROOT / "runs" / "workshop3" / "sweep_results.json"
    if sweep_file.exists():
        from w3.common import SWEEP_CKPT_DIR
        runs = json.loads(sweep_file.read_text())["runs"]
        missing = [r["checkpoint"] for r in runs
                   if not (SWEEP_CKPT_DIR / Path(r["checkpoint"]).name).exists()]
        ok &= _check(f"W3 sweep checkpoints present ({len(runs)} runs)", not missing,
                     ", ".join(missing[:3]))

    test_file = ROOT / "runs" / "workshop3" / "test_results.json"
    if test_file.exists():
        test = json.loads(test_file.read_text())
        pols = test["conditions"]["nominal"]["policies"]
        names = [p["policy"] for p in pols]
        ok &= _check("W3 test results include the W2 policy and W2 danger rate",
                     "W2 LSTM (look-ahead)" in names and all("w2_danger_rate" in p for p in pols)
                     and "w2_threshold" in test)

    try:
        import sklearn
        if sklearn.__version__ != PINNED_SKLEARN:
            print(f"{WARN}  scikit-learn {sklearn.__version__} installed, reports use {PINNED_SKLEARN}: "
                  "Random Forest / Gradient Boosting numbers may differ slightly "
                  f"(pip install scikit-learn=={PINNED_SKLEARN})")
        else:
            _check(f"scikit-learn {sklearn.__version__} (pinned version)", True)
    except ImportError:
        ok &= _check("scikit-learn installed", False)
    return ok


# ---------------------------------------------------------------------------
# Workshop 1
# ---------------------------------------------------------------------------

def test_w1() -> bool:
    """Data loading, features and the three baselines (threshold from validation)."""
    _header("Workshop 1 — Data + Baselines")
    ok = True

    # 1. Data loading
    try:
        from w1.dataset import load_raw, load_splits
        df = load_raw()
        splits = load_splits()
        ok &= _check("load_raw()", df.shape[0] > 1000, f"{df.shape[0]} rows")
        ok &= _check("load_splits()", set(splits.keys()) == {"train", "val", "test"})
    except Exception:
        print(FAIL + "  load_raw / load_splits")
        traceback.print_exc()
        return False

    # 2. Feature engineering
    try:
        from w1.features import build_features
        df_feat = build_features(df)
        ok &= _check("build_features()", df_feat.shape[1] > df.shape[1],
                     f"{df_feat.shape[1]} columns")
    except Exception:
        print(FAIL + "  build_features")
        traceback.print_exc()
        ok = False

    # 3. Train all three baselines end-to-end (threshold chosen on VALIDATION)
    try:
        from w1.baselines import prepare_data, get_models, fit_model, compute_metrics, best_f1_threshold
        data = prepare_data()
        X_tr, y_tr = data["train"]
        X_va, y_va = data["val"]
        X_te, y_te = data["test"]
        for name, model in get_models().items():
            model = fit_model(name, model, X_tr, y_tr)
            thr = best_f1_threshold(y_va, model.predict_proba(X_va)[:, 1])
            metrics = compute_metrics(y_te, model.predict_proba(X_te)[:, 1], thr)
            ok &= _check(f"baseline {name}  test F1={metrics['f1']:.3f}",
                         metrics["f1"] > 0.5)
    except Exception:
        print(FAIL + "  baselines training")
        traceback.print_exc()
        ok = False

    return ok


# ---------------------------------------------------------------------------
# Workshop 2
# ---------------------------------------------------------------------------

def test_w2() -> bool:
    """Checkpoint, sequence windows (raw, engineered, augmented) and test ROC-AUC."""
    _header("Workshop 2 — LSTM Sequence Model")
    ok = True

    CKPT = ROOT / "checkpoints" / "workshop2" / "model_best.pt"
    if not CKPT.exists():
        print(SKIP + "  checkpoint not found, skipping W2")
        return True

    try:
        import torch
        from w1.dataset import load_raw, load_splits, subset
        from w2.model import build_model
        from w2.sequences import augment_rows, build_all_partitions, compute_features
        from w2.train_lstm import evaluate_loader, make_loaders, set_global_seed

        set_global_seed(42)
        ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
        ok &= _check("checkpoint loaded", "model_state" in ckpt)

        df = load_raw()
        splits = load_splits()
        parts, _ = build_all_partitions(
            df, splits,
            window=int(ckpt["window"]),
            mode=str(ckpt["features"]),
        )
        ok &= _check("build_all_partitions()", len(parts) == 3,
                     f"splits: {list(parts.keys())}")

        # Optional input modes of train_lstm.py (--features engineered, --augment)
        small = subset(df, splits["train"][:5])
        eng = compute_features(small, "engineered")
        ok &= _check("engineered features (--features engineered)", eng.shape[1] == 16,
                     f"{eng.shape[1]} columns")
        aug = augment_rows(small)
        ok &= _check("noise augmentation (--augment)", len(aug) == 2 * len(small),
                     f"{len(small)} -> {len(aug)} rows")

        loaders = make_loaders(parts, batch_size=256, seed=42)
        ok &= _check("make_loaders()", set(loaders.keys()) == {"train", "val", "test"})

        model = build_model(ckpt["model_cfg"])
        model.load_state_dict(ckpt["model_state"])
        ok &= _check("build_model() + load_state_dict()", True)

        crit = torch.nn.BCEWithLogitsLoss()
        y_te, s_te, test_loss = evaluate_loader(
            model, loaders["test"], crit, torch.device("cpu")
        )
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(y_te, s_te)
        ok &= _check(f"evaluate test set  ROC-AUC={auc:.3f}", auc > 0.80,
                     f"{len(y_te)} samples")

    except Exception:
        print(FAIL + "  W2 pipeline")
        traceback.print_exc()
        ok = False

    return ok


# ---------------------------------------------------------------------------
# Workshop 3
# ---------------------------------------------------------------------------

def test_w3() -> bool:
    """Agent, sweep checkpoints, W1/W2 bridges and the six baseline policies."""
    _header("Workshop 3 — DQN Agent")
    ok = True

    CKPT = ROOT / "checkpoints" / "workshop3" / "agent_best.pt"
    if not CKPT.exists():
        print(SKIP + "  checkpoint not found, skipping W3")
        return True

    try:
        import numpy as np
        from w3.agent import DQNAgent
        from w3.baselines import make_baselines
        from w3.common import RUNS_DIR, load_json
        from w3.env import MAX_STEPS, make_env
        from w3.evaluate import AgentPolicy, run_episode, sweep_checkpoint
        from w3.w1_bridge import W1DangerModel
        from w3.w2_bridge import W2DangerModel

        agent = DQNAgent.load(CKPT)
        ok &= _check("DQNAgent.load()", agent is not None)

        env = make_env()
        policy = AgentPolicy(agent, "best")
        lengths, outcomes = [], []
        for seed in range(5):
            ep = run_episode(policy, env, seed=seed)
            lengths.append(ep["length"])
            outcomes.append(ep["outcome"])
        survival = sum(1 for o in outcomes if o == "time_limit") / len(outcomes)
        mean_len = float(np.mean(lengths))
        ok &= _check(f"5 episodes  survival={survival:.0%}  mean_len={mean_len:.0f}",
                     mean_len > 50 and survival == float(np.mean(np.array(lengths) >= MAX_STEPS)))

        # The sweep checkpoints of the selected configuration (used by evaluate.py)
        sweep = load_json(RUNS_DIR / "sweep_results.json")
        best = [r for r in sweep["runs"] if r["config"] == sweep["best_config"]]
        loaded = [DQNAgent.load(sweep_checkpoint(r)) for r in best]
        ok &= _check(f"sweep checkpoints of '{sweep['best_config']}' load", len(loaded) == 3)

        # Supervised models from Workshops 1 and 2, used as policies and metrics
        w1 = W1DangerModel()
        ok &= _check("W1 classifier rebuilt", 0 < w1.threshold < 1, f"threshold {w1.threshold:.3f}")
        w2 = W2DangerModel()
        ok &= _check("W2 LSTM loaded", 0 < w2.threshold < 1, f"threshold {w2.threshold:.3f}")
        policies = make_baselines(w1, w2_model=w2)
        ok &= _check("make_baselines() with W1 and W2 models", len(policies) == 6,
                     ", ".join(p.name for p in policies))
        ep = run_episode(policies[-1], env, seed=0)          # W2-guided policy
        rate = w2.danger_rate(ep["states"], ep["actions"])
        ok &= _check(f"W2 look-ahead episode  length={ep['length']}  W2 danger={rate:.2%}",
                     ep["length"] > 50)
        env.close()

    except Exception:
        print(FAIL + "  W3 pipeline")
        traceback.print_exc()
        ok = False

    return ok


# ---------------------------------------------------------------------------
# Workshop 4
# ---------------------------------------------------------------------------

def test_w4() -> bool:
    """AE checkpoint, reconstruction, frozen W2 encoder and the W3 monitor imports."""
    _header("Workshop 4 — Autoencoder / VAE")
    ok = True

    CKPT = ROOT / "checkpoints" / "workshop4" / "ae_best.pt"
    if not CKPT.exists():
        print(SKIP + "  checkpoint not found, skipping W4")
        return True

    try:
        import torch
        from w4.w4_common import load_w4_data, reconstruction_metrics
        from w4.autoencoder import build_model, infer

        data = load_w4_data()
        n_train = data.train.X.shape[0]
        ok &= _check("load_w4_data()", n_train > 0, f"train rows: {n_train}")

        ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
        ok &= _check("ae_best.pt loaded", "state_dict" in ckpt)

        from w4.w4_common import TrainConfig
        cfg = TrainConfig(**ckpt["config"])
        input_dim = ckpt.get("input_dim", 5)
        model = build_model(cfg, input_dim=input_dim)
        model.load_state_dict(ckpt["state_dict"])
        ok &= _check("build_model() + load_state_dict()", True)

        X_test = data.test.X
        out = infer(model, X_test)
        recon_key = "recon" if "recon" in out else "X_hat"
        ok &= _check("infer() on the test partition", recon_key in out,
                     f"recon shape {out[recon_key].shape}")

        metrics = reconstruction_metrics(X_test, out[recon_key])
        ok &= _check(f"reconstruction_metrics()  MSE={metrics['mse']:.4f}",
                     metrics["mse"] < 10.0)

        # Frozen Workshop 2 encoder (used by evaluate_ae.py and analyze_latent.py)
        from w4.w2_encoder import load_w2
        from w4.w4_common import w2_windows
        _, meta = load_w2()
        X, lengths, episode, _t = w2_windows(meta, "test")
        ok &= _check("W2 windows for the test partition", len(X) == len(data.test.X),
                     f"{X.shape}")

        # Label-free monitoring of the Workshop 3 controllers (monitor_w3.py)
        importlib.import_module("w4.monitor_w3")
        ok &= _check("monitor_w3 imports (W3 policies + W1/W2 bridges)", True)

    except Exception:
        print(FAIL + "  W4 pipeline")
        traceback.print_exc()
        ok = False

    return ok


def test_w5() -> bool:
    """Adversarial-agent GANs: data, networks, closed-loop attack and the result files."""
    _header("Workshop 5 — GANs for adversarial agents (sensor-spoofing attacker vs the W3 DQN)")
    ok = True
    ck = ROOT / "checkpoints" / "workshop5"
    if not (ck / "gan_wgan_best.pt").exists():
        print(SKIP + "  attackers not found, skipping W5")
        return True
    try:
        import numpy as np
        import torch
        from w5.evaluate_gan import fgsm_attack, gan_attack
        from w5.gan import AttackGenerator, Discriminator, disc_input, gradient_penalty
        from w5.w5_common import (EPS, W2Features, attack_outcome, detector_threshold, fit_scaler,
                                  frechet_distance, generate_clean_play, load_dqn, residual_stat,
                                  rollout, windows_of)

        play = generate_clean_play()
        ok &= _check("generate_clean_play(): 200 / 50 / 50 episodes",
                     [len(play[k].L) for k in ("train", "val", "test")] == [200, 50, 50])
        sc = fit_scaler(play["train"])
        X, y, _ = windows_of(play["test"])
        r = residual_stat(X[:2000], sc.res_std)
        ok &= _check(f"clean windows: residual statistic ~1 ({r.mean():.2f})", 0.8 < r.mean() < 1.2)
        G, D = AttackGenerator(), Discriminator()
        d = G(torch.randn(8, 5, 16), torch.randn(8, G.noise_dim))
        ok &= _check("AttackGenerator output bounded in [-1, 1]", d.shape == (8, 4) and float(d.abs().max()) <= 1)
        Xt = torch.as_tensor(X[:8])
        din = disc_input(Xt, *(torch.as_tensor(v) for v in (sc.mean, sc.std, sc.res_std)))
        ok &= _check("disc_input(): 9 channels x 16 steps", tuple(din.shape) == (8, 9, 16))
        gp = gradient_penalty(D, din, din + 0.1 * torch.randn_like(din))
        ok &= _check("gradient_penalty() finite", bool(torch.isfinite(gp)))
        q = load_dqn()
        tau = detector_threshold(play["val"], sc.res_std)
        seeds = np.arange(3000, 3020)
        clean = attack_outcome(rollout(q, seeds), sc.res_std, tau)
        pw = rollout(q, seeds, attacker=gan_attack(ck / "gan_wgan_best.pt", 1))
        wg = attack_outcome(pw, sc.res_std, tau)
        ok &= _check(f"budget respected (max |delta| / eps = {np.abs(pw.R - pw.O).max(axis=(0, 1)).max() / EPS.min():.2f})",
                     bool(np.all(np.abs(pw.R - pw.O) <= EPS + 1e-6)))
        ok &= _check(f"WGAN-GP attacker: failures {wg['fail_rate']:.2f} vs clean {clean['fail_rate']:.2f}",
                     wg["fail_rate"] > clean["fail_rate"])
        fg = attack_outcome(rollout(q, seeds, attacker=fgsm_attack(q)), sc.res_std, tau)
        ok &= _check(f"FGSM detected more often than the WGAN-GP attacker ({fg['detected_rate']:.2f} vs "
                     f"{wg['detected_rate']:.2f})", fg["detected_rate"] >= wg["detected_rate"])
        F1, _ = W2Features()(X[:300])
        ok &= _check("W2 features + Frechet distance", np.isfinite(frechet_distance(F1, F1[::-1])))
        for f in ("gan_vanilla_best.pt", "gan_wgan_best.pt", "gan_cwgan_best.pt", "dqn_robust.pt"):
            ok &= _check(f"checkpoints/workshop5/{f}", (ck / f).exists())
        for f in ("quality_results.json", "augmentation_results.json", "robust_results.json",
                  "logs/selection.json", "cumulative_results.csv", "generated/macros.tex"):
            ok &= _check(f"runs/workshop5/{f}", (ROOT / "runs" / "workshop5" / f).exists())
        aug = json.loads((ROOT / "runs" / "workshop5" / "augmentation_results.json").read_text())
        ok &= _check("augmentation: the 3 brief conditions with 3 seeds",
                     all(len(aug["summary"][c]["seeds"]) == 3 for c in ("real", "real+vanilla", "real+wgan")))
    except Exception:
        print(FAIL + "  W5 pipeline")
        traceback.print_exc()
        ok = False
    return ok


def test_w6() -> bool:
    """Virtual patients, preprocessing, transferred checkpoints, metrics and controllers."""
    _header("Workshop 6 — Medical robotics control adaptation (balance-assist exoskeleton)")
    ok = True
    try:
        import numpy as np
        import torch
        from w6.balance_env import VecBalanceSim, sample_cohort
        from w6.controllers import load_controller, make_qnet
        from w6.interpretability import integrated_gradients, load_predictor
        from w6.medical_metrics import confusion_at, event_metrics
        from w6.medical_preprocessing import NoAssist, OnlinePreprocessor, PDAssist, run_trials

        coh = sample_cohort(24, seed=1)
        ok &= _check("sample_cohort(24)", len(coh) == 24 and set(coh.impairment) ==
                     {"none", "sensory", "delay", "weakness"})
        none = run_trials(coh, NoAssist(), seed=3, difficulty=np.array(["high"] * 24), record=False)
        pd_ = run_trials(coh, PDAssist(coh, 0.3, 0.08), seed=3, difficulty=np.array(["high"] * 24),
                         record=False)
        ok &= _check(f"closed loop: falls none {none['fell'].mean():.2f} vs PD {pd_['fell'].mean():.2f}",
                     pd_["fell"].mean() <= none["fell"].mean())
        sim = VecBalanceSim(coh.iloc[:4].reset_index(drop=True), seed=0)
        prep = OnlinePreprocessor(coh.iloc[:4].reset_index(drop=True))
        for _ in range(80):
            obs = prep.update(sim.step(np.zeros(4)))
        ok &= _check("OnlinePreprocessor -> CartPole coordinates", obs["cp_full"].shape == (4, 4)
                     and np.all(np.abs(obs["cp_full"][:, 2]) < 0.2095))
        q = make_qnet(5, "w3")
        w3 = torch.load(ROOT / "checkpoints" / "workshop3" / "agent_best.pt", map_location="cpu",
                        weights_only=False)["state_dict"]
        ok &= _check("W3 hidden layers copied into the 5-action DQN",
                     torch.equal(q.net[0].weight, w3["net.0.weight"]))
        ck = ROOT / "checkpoints" / "workshop6" / "pred_lstm_finetune_s42.pt"
        ok &= _check("pred_lstm_finetune_s42.pt exists", ck.exists())
        res = ROOT / "runs" / "workshop6" / "medical_results.json"
        ok &= _check("runs/workshop6/medical_results.json", res.exists())
        if ck.exists():
            m, mean, scale, meta = load_predictor()
            X = np.zeros((2, 16, 5), np.float32)
            A = integrated_gradients(m, X + 0.5, X[0], steps=8)
            ok &= _check("integrated_gradients()", A.shape == (2, 16, 5) and np.isfinite(A).all())
        y = np.array([0, 0, 1, 1])
        c = confusion_at(y, np.array([0.1, 0.6, 0.7, 0.2]), 0.5)
        ok &= _check("confusion_at()", c["sensitivity"] == 0.5 and c["specificity"] == 0.5)
        e = event_metrics(np.array([0.0, 0.0, 0.9, 0.9]), np.array([1, 1, 1, 1]), np.arange(4),
                          {1: True}, {1: 4}, 0.5)
        ok &= _check(f"event_metrics(): lead {e['lead_median_s']:.2f} s", abs(e["lead_median_s"] - 0.04) < 1e-9)
        for name in ("pd", "dqn5_finetune_s42", "ppo_scratch_s42"):
            f = ROOT / "checkpoints" / "workshop6" / f"ctrl_{name}.pt"
            if name == "pd" or f.exists():
                ctrl = load_controller(name, coh)
                r = run_trials(coh, ctrl, seed=3, difficulty=np.array(["high"] * 24), record=False)
                ok &= _check(f"controller {name}: fall rate {r['fell'].mean():.2f}", np.isfinite(r["fell"].mean()))
    except Exception:
        print(FAIL + "  W6 pipeline")
        traceback.print_exc()
        ok = False
    return ok


def test_final() -> bool:
    """Final project: physics, perception, game rules, learners, self-play snapshots and results."""
    _header("Final project — Multi-agent game playing (Push-and-Balance + rehab session)")
    ok = True
    try:
        import numpy as np
        import torch
        from agents.heuristics import FixedGuardian, MinimaxPusher, PDBalancer, RandomPusher
        from agents.roles import make_learner
        from environment import physics
        from environment.codebook import get_codebook
        from environment.perception import Perception, w1_features
        from environment.push_balance import GameConfig, PushBalanceEnv
        from environment.rollout import GameRunner, Learners
        from evaluation.gametheory import solve_zero_sum
        from w1.features import build_features
        from w3.env import cartpole_dynamics

        rng = np.random.RandomState(0)
        S = rng.uniform(-0.2, 0.2, (50, 4))
        F = np.where(rng.rand(50) < 0.5, -10.0, 10.0)
        a = physics.step_dynamics(S, F, np.zeros(50), np.zeros(50), physics.PoleParams())
        b = np.stack([cartpole_dynamics(s, f) for s, f in zip(S, F)])
        ok &= _check("physics = W3 dynamics without push / assist", np.abs(a - b).max() < 1e-12)
        a2 = physics.step_dynamics(S, F, np.full(50, 0.8), np.zeros(50), physics.PoleParams())
        ok &= _check("a push to the right tilts the pole to the right", np.all(a2[:, 3] > a[:, 3]))
        cb = get_codebook("gan")
        ok &= _check(f"GAN push vocabulary {cb['waves'].shape}, peak 1",
                     cb["waves"].shape == (8, 32) and np.allclose(np.abs(cb["waves"]).max(axis=1), 1.0))
        # W1 features computed online = W1 pipeline on the same rows
        import pandas as pd
        W = rng.normal(0, 0.05, (1, 16, 5)).astype(np.float32)
        W[0, :, 4] = rng.randint(0, 2, 16)
        df = pd.DataFrame(W[0], columns=["x", "x_dot", "theta", "theta_dot", "action"]).assign(episode=0)
        ref = build_features(df).to_numpy()[-1]
        # W1 rounds the angle limit to 0.2095 rad, the game uses 12 deg exactly (0.20944): margin differs by 6e-5
        ok &= _check("online W1 features = W1 build_features (within 1e-4)", np.allclose(w1_features(W)[0], ref, atol=1e-4))
        perc = Perception(4)
        P = perc.compute()
        ok &= _check("perception: W2 hidden 64 + risk, W4 latent 2", P["w2_h"].shape == (4, 64) and P["z"].shape == (4, 2))
        env = PushBalanceEnv(4, GameConfig(), cb["waves"], seed=0)
        out = env.step(np.ones(4, int), np.zeros(4, int), np.full((4, 1), 1))
        ok &= _check("pusher launch consumes budget, force = peak x shape",
                     np.all(env.budget[:, 0] == 5) and np.allclose(out["f_push"], 0.8 * cb["waves"][0, 0]))
        ok &= _check("constant-sum rewards (team + pusher = shaping 0 at the start)",
                     np.allclose(out["r_team"] + out["r_push"][:, 0], 0.0, atol=1e-6))
        cfg = GameConfig()
        res = GameRunner(cfg, cb["waves"], 16, 1).run([PDBalancer()], [FixedGuardian(0)], [RandomPusher()],
                                                     np.ones(1), np.ones(1), episodes=16)
        ok &= _check(f"PD team vs random pusher: fall rate {res['episodes'].fell.mean():.2f}",
                     len(res["episodes"]) >= 16)
        bal = make_learner("balancer", 2, 8, seed=0)
        pus = make_learner("pusher", 17, 8, seed=1)
        r = GameRunner(cfg, cb["waves"], 8, 2).run([None], [FixedGuardian(0)], [None], np.ones(1), np.ones(1),
                                                   steps=6000, learners=Learners(balancer=bal, pushers=[pus]))
        ok &= _check(f"PPO learners run and update (balancer {bal.updates}, pusher {pus.updates} updates)",
                     bal.updates >= 1 and len(r["episodes"]) > 0)
        A = np.array([[0.0, 1.0], [1.0, 0.0]])
        ne = solve_zero_sum(A)
        ok &= _check("Nash of matching pennies = (1/2, 1/2), value 1/2",
                     np.allclose(ne["row"], 0.5, atol=1e-6) and abs(ne["value"] - 0.5) < 1e-6)
        ck = ROOT / "checkpoints" / "final" / "main_s42"
        ok &= _check("self-play snapshots of main_s42", (ck / "gen1_balancer.pt").exists())
        res_dir = ROOT / "runs" / "final" / "results"
        for f in ("crossplay_main.csv", "gametheory_main.json", "baselines.csv", "ablations.csv"):
            ok &= _check(f"runs/final/results/{f}", (res_dir / f).exists())
        from environment.rehab_session import RehabConfig, RehabSession
        from train_rehab import ConstExo, ConstMonitor, ProtocolTherapist, load_cohort_split, rehab_waves, run_sessions
        env = RehabSession(load_cohort_split("val").iloc[:4], 4, RehabConfig(trial_s=5.0), rehab_waves(), 0)
        rr = run_sessions(env, ConstExo(2), ConstMonitor(1), ProtocolTherapist(p=0.5), 1)["patients"]
        ok &= _check(f"rehab session (4 patients, W6 PD assist): falls {rr.fell.mean():.2f}", len(rr) == 4)
    except Exception:
        print(FAIL + "  final-project pipeline")
        traceback.print_exc()
        ok = False
    return ok


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

TESTS = {1: test_w1, 2: test_w2, 3: test_w3, 4: test_w4, 5: test_w5, 6: test_w6, 7: test_final}


def main() -> None:
    """Run the repository checks and the selected workshop tests."""
    p = argparse.ArgumentParser(description="Integration tests for all workshops (7 = final project)")
    p.add_argument("--w", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6, 7],
                   choices=[1, 2, 3, 4, 5, 6, 7], metavar="N", help="workshops to test (7 = final project)")
    args = p.parse_args()

    results: dict[str, bool] = {}
    t0 = time.time()
    results["Repository"] = test_repo()
    for n in args.w:
        results["Final project" if n == 7 else f"Workshop {n}"] = TESTS[n]()

    elapsed = time.time() - t0
    _header(f"Summary  ({elapsed:.1f}s)")
    all_ok = True
    for name, passed in results.items():
        icon = PASS if passed else FAIL
        print(f"{icon}  {name}")
        all_ok &= passed

    print()
    if all_ok:
        print("All tests passed.")
    else:
        print("Some tests FAILED — see output above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
