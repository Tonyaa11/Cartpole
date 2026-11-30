"""
robust_dqn.py - Adversarial training of the Workshop 3 DQN against the GAN attacker.

Machine Learning - Workshop 5 (Generative Adversarial Networks)
Team 5 angle: "GANs for adversarial agents" - the other side of the game.

Once a GAN attacker exists, the protagonist can train against it, as in
Robust Adversarial Reinforcement Learning (RARL, Pinto et al., 2017) and
adversarial training of deep RL policies (Pattanaik et al., 2018; Zhang et
al., 2020).

Why not plain TD fine-tuning? A first attempt fine-tuned the DQN with the
Workshop 3 algorithm (replay buffer, target network, Huber loss) with the
attacker active in half of the episodes. After 10,000 environment steps the
agent failed in every validation episode, even without attack. The reason is
the agent itself: its Q-values are about 46, but the median gap between its
two actions is only 0.077, so TD updates that move the values by a fraction
of a percent already flip its decisions and break its limit cycle.

The method used instead is state-adversarial regularisation (the SA-DQN idea
of Zhang et al., 2020) with on-policy data (DAgger, Ross et al., 2011):

* teacher = the original W3 DQN (frozen); student = a copy that is trained;
* the student plays the TRAINING episodes in closed loop, half of them under
  the selected WGAN-GP attacker, and every visited state is stored with its
  true reading and the reading the attacker reported (4 rounds);
* loss = MSE(student(true), teacher(true))                   # same behaviour without attack
       + hinge(student(GAN-attacked reading), a*)             # same action under the GAN attack
       + hinge(student(FGSM reading vs the student), a*)      # and under a white-box attack
  where a* = argmax teacher(true reading) and hinge(Q, a) = relu(max_b!=a Q_b - Q_a + KAPPA);
* the checkpoint with the fewest validation failures (clean + WGAN-GP attack +
  FGSM against the student) is kept as ``checkpoints/workshop5/dqn_robust.pt``
  (W3 checkpoint format).

Robustness to the attacker one trained against is not enough (Athalye et al.,
2018), so ``--attack`` trains a NEW WGAN-GP attacker against the robust agent
(adaptive attacker, ``train_gan.py --victim``), and ``--evaluate`` compares
the original and the robust DQN on the 200 test episodes under no attack,
random noise, FGSM (white-box against EACH agent), the original WGAN-GP
attacker (transferred) and the adaptive one.

Output: ``runs/workshop5/robust_results.json``.

Usage
-----
    python src/w5/robust_dqn.py --train
    python src/w5/robust_dqn.py --attack
    python src/w5/robust_dqn.py --evaluate
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from w5.evaluate_gan import TEST_SEEDS, TRAIN_SEEDS, fgsm_attack, gan_attack, uniform_attack  # noqa: E402
from w5.w5_common import (CKPT_DIR, EPS, LOG_DIR, ONSET, RUNS_DIR, SPLIT_SEEDS, W3_CKPT, DATA_DIR,  # noqa: E402
                          attack_outcome, detector_threshold, fit_scaler, generate_clean_play,
                          load_dqn, rollout, save_json, set_seed)

ROBUST_CKPT = CKPT_DIR / "dqn_robust.pt"
ROUNDS, EPOCHS, BATCH, LR, KAPPA, LAMBDA = 4, 3, 512, 1e-4, 1.0, 1.0


def hinge(Q: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """relu(Q_other - Q_a + KAPPA): the action a must win by a margin KAPPA."""
    q_a = Q.gather(1, a[:, None]).squeeze(1)
    q_o = Q.gather(1, (1 - a)[:, None]).squeeze(1)
    return F.relu(q_o - q_a + KAPPA).mean()


def fgsm_on(q: torch.nn.Module, O: torch.Tensor) -> torch.Tensor:
    """White-box FGSM readings against the network being trained."""
    s = O.clone().requires_grad_(True)
    Q = q(s)
    a = Q.argmax(1)
    m = Q.gather(1, a[:, None]).squeeze(1) - Q.gather(1, (1 - a)[:, None]).squeeze(1)
    g, = torch.autograd.grad(m.sum(), s)
    return (O - torch.as_tensor(EPS) * g.sign()).detach()


def train() -> dict:
    """State-adversarial training of a copy of the W3 DQN (see the module docstring).

    Returns:
        dict: Training summary.
    """
    set_seed(42)
    torch.set_num_threads(2)
    ck = torch.load(W3_CKPT, map_location="cpu", weights_only=False)
    teacher = load_dqn()
    student = copy.deepcopy(teacher)
    for p in student.parameters():
        p.requires_grad_(True)
    opt = torch.optim.Adam(student.parameters(), lr=LR)
    val_seeds = np.arange(SPLIT_SEEDS["val"][0], SPLIT_SEEDS["val"][0] + 50)
    O_all, R_all = [], []
    t0, log = time.time(), []
    best = {"score": 9.0}

    def validate():
        student.eval()
        c = float(rollout(student, val_seeds).failed.mean())
        w = float(rollout(student, val_seeds, attacker=gan_attack(CKPT_DIR / "gan_wgan_best.pt", 5)).failed.mean())
        f = float(rollout(student, val_seeds, attacker=fgsm_attack(student)).failed.mean())
        student.train()
        return c, w, f

    c, w, f = validate()
    log.append({"round": 0, "epoch": 0, "val_clean_fail": c, "val_wgan_fail": w, "val_fgsm_fail": f, "time_s": 0.0})
    print(f"  [robust] start: val fail clean {c:.2f} WGAN-GP {w:.2f} FGSM {f:.2f}", flush=True)
    for rnd in range(1, ROUNDS + 1):
        student.eval()
        for att in (None, gan_attack(CKPT_DIR / "gan_wgan_best.pt", 100 + rnd)):
            p = rollout(student, TRAIN_SEEDS, attacker=att)
            for e in range(len(p.L)):
                sl = slice(ONSET if att is not None else 0, p.L[e])
                O_all.append(p.O[e, sl])
                R_all.append(p.R[e, sl])
        student.train()
        O = torch.as_tensor(np.concatenate(O_all))
        R = torch.as_tensor(np.concatenate(R_all))
        with torch.no_grad():
            Qt = teacher(O)
        a_star = Qt.argmax(1)
        for epoch in range(1, EPOCHS + 1):
            perm = torch.randperm(len(O))
            for s in range(0, len(O), BATCH):
                i = perm[s:s + BATCH]
                keep = F.mse_loss(student(O[i]), Qt[i])
                rob = hinge(student(R[i]), a_star[i]) + hinge(student(fgsm_on(student, O[i])), a_star[i])
                loss = keep + LAMBDA * rob
                opt.zero_grad()
                loss.backward()
                opt.step()
            c, w, f = validate()
            log.append({"round": rnd, "epoch": epoch, "n_states": len(O), "loss": float(loss),
                        "val_clean_fail": c, "val_wgan_fail": w, "val_fgsm_fail": f, "time_s": time.time() - t0})
            print(f"  [robust] round {rnd} epoch {epoch} ({len(O):,} states) | val fail clean {c:.2f} "
                  f"WGAN-GP {w:.2f} FGSM {f:.2f} ({time.time() - t0:.0f}s)", flush=True)
            if c + w + f < best["score"]:
                best = {"score": c + w + f, "round": rnd, "epoch": epoch, "clean": c, "wgan": w, "fgsm": f,
                        "n_states": len(O)}
                torch.save({"state_dict": {k: v.clone() for k, v in student.state_dict().items()},
                            "config": ck["config"],
                            "extra": {"fine_tuned_from": "workshop3/agent_best.pt", "attacker": "gan_wgan_best.pt",
                                      "method": "state-adversarial regularisation + DAgger", **best}}, ROBUST_CKPT)
    import pandas as pd
    pd.DataFrame(log).to_csv(LOG_DIR / "robust_dqn.csv", index=False)
    out = {"best": best, "time_s": time.time() - t0,
           "td_finetune_note": "TD fine-tuning (W3 algorithm, lr 1e-4, attacker in half of the episodes) "
                               "failed every validation episode after 10,000 steps: Q ~ 46, median gap 0.077."}
    save_json(out, LOG_DIR / "robust_dqn.json")
    return out


def evaluate() -> dict:
    """Original vs robust DQN under every attacker (test episodes)."""
    torch.set_num_threads(2)
    out = {}
    adaptive = sorted((CKPT_DIR / "runs").glob("wgan_vs_dqn_robust_s*.pt"))
    for agent, path in (("original", W3_CKPT), ("robust", ROBUST_CKPT)):
        q = load_dqn(path)
        play = generate_clean_play() if agent == "original" else \
            generate_clean_play(victim=path, path=DATA_DIR / "clean_play_dqn_robust.npz")
        sc = fit_scaler(play["train"])
        tau = detector_threshold(play["val"], sc.res_std)
        att = {"none": None, "uniform": uniform_attack(1), "fgsm": fgsm_attack(q),
               "wgan (trained vs original)": gan_attack(CKPT_DIR / "gan_wgan_best.pt", 1)}
        if adaptive:
            att["wgan (trained vs robust)"] = gan_attack(adaptive[0], 1)
        out[agent] = {}
        for name, pol in att.items():
            p = rollout(q, TEST_SEEDS, attacker=pol)
            out[agent][name] = {**attack_outcome(p, sc.res_std, tau), "mean_length": float(p.L.mean())}
            print(f"  {agent:8s} {name:28s} fail {out[agent][name]['fail_rate']:.2f} "
                  f"undetected {out[agent][name]['undetected_fail_rate']:.2f}", flush=True)
    save_json(out, RUNS_DIR / "robust_results.json")
    return out


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description="Adversarial training of the DQN against the GAN attacker")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--attack", action="store_true", help="train an adaptive WGAN-GP attacker vs the robust DQN")
    ap.add_argument("--evaluate", action="store_true")
    args = ap.parse_args()
    if args.train:
        train()
    if args.attack:
        from w5.train_gan import train as train_gan
        train_gan("wgan", 42, 100, victim=ROBUST_CKPT)
    if args.evaluate:
        evaluate()


if __name__ == "__main__":
    main()
