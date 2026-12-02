"""
The three learning roles: observations, networks and transfer from earlier workshops.

Machine Learning - Final Project (Team 5: Multi-Agent Game Playing)

| Role     | Observation (Perception / Representation)                       | Actions             | Network / init                  |
|----------|------------------------------------------------------------------|---------------------|---------------------------------|
| Balancer | last noisy reading (x, x_dot, theta, theta_dot)                  | left / right        | W3 QNetwork architecture read as logits Q/T (random init; ``w3init``: W3 DQN weights) |
| Guardian | W2 LSTM hidden state (64) + W2 fall risk + W4 VAE latent (2) + assist flag | standby / assist | MLP 68-128-128-2, from scratch |
| Pusher   | reading / W3 scales (4) + budget, time, assist flag (3) + W2 risk + W4 latent (2) | wait / 8 shapes x 2 directions | MLP 10-128-128-17, from scratch |

Ablation ``perception=False`` replaces the W2 / W4 inputs by the raw reading (guardian:
reading + assist flag; pusher: reading + budget, time, assist flag). Ablation
``linear=True`` uses linear actors (no hidden layer) for the guardian and the pusher.
All learners are PPO actor-critics (``agents/ppo.py``); their frozen snapshots sample from the
actor's logits (mixed strategies).

Every policy (learner, frozen snapshot or heuristic) has the same interface
``act(P, env, idx, eps) -> actions`` so that the training loop can mix them freely in the
opponent pools.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agents.dqn import DQNAgent, mlp  # noqa: E402

from environment.physics import OBS_SCALE  # noqa: E402
from w1.dataset import ROOT_DIR  # noqa: E402
from w3.agent import QNetwork  # noqa: E402

W3_CKPT = ROOT_DIR / "checkpoints" / "workshop3" / "agent_best.pt"


# --------------------------------------------------------------------------- #
# Observation builders
# --------------------------------------------------------------------------- #
def balancer_obs(P: Dict[str, np.ndarray], env, idx: np.ndarray, perception: bool = True) -> np.ndarray:
    """Balancer observation: the last reported reading (W3 input format).

    Args:
        P (Dict[str, np.ndarray]): Perception outputs (all games).
        env: The game (unused, same signature as the other builders).
        idx (np.ndarray): Game indices.
        perception (bool): Unused for the balancer.

    Returns:
        np.ndarray: ``(len(idx), 4)``.
    """
    return P["obs"][idx]


def guardian_obs(P: Dict[str, np.ndarray], env, idx: np.ndarray, perception: bool = True) -> np.ndarray:
    """Guardian observation (W2 + W4 perception, or the raw reading in the ablation).

    Args:
        P (Dict[str, np.ndarray]): Perception outputs.
        env: The game (for the current assist flag).
        idx (np.ndarray): Game indices.
        perception (bool): Use the W2 / W4 modules.

    Returns:
        np.ndarray: ``(len(idx), 68)`` or ``(len(idx), 5)``.
    """
    flag = env.assist_prev[idx, None].astype(np.float32)
    if perception:
        return np.concatenate([P["w2_h"][idx], P["risk"][idx, None], P["z"][idx], flag], axis=1)
    return np.concatenate([P["obs"][idx] / OBS_SCALE, flag], axis=1)


def pusher_obs(P: Dict[str, np.ndarray], env, idx: np.ndarray, j: int = 0, perception: bool = True) -> np.ndarray:
    """Observation of pusher ``j``.

    Args:
        P (Dict[str, np.ndarray]): Perception outputs.
        env: The game (budget, time, assist flag).
        idx (np.ndarray): Game indices.
        j (int): Pusher index.
        perception (bool): Add the W2 risk and the W4 latent.

    Returns:
        np.ndarray: ``(len(idx), 10)`` or ``(len(idx), 7)``.
    """
    parts = [P["obs"][idx] / OBS_SCALE, env.pusher_features(j)[idx]]
    if perception:
        parts += [P["risk"][idx, None], P["z"][idx]]
    return np.concatenate(parts, axis=1).astype(np.float32)


OBS_DIM = {("guardian", True): 68, ("guardian", False): 5, ("pusher", True): 10, ("pusher", False): 7,
           ("balancer", True): 4, ("balancer", False): 4}


# --------------------------------------------------------------------------- #
# Networks
# --------------------------------------------------------------------------- #
def w3_balancer_net(pretrained: bool = True) -> nn.Module:
    """Workshop 3 Q-network (input scaling inside), optionally with the W3 DQN weights.

    Args:
        pretrained (bool): Copy the weights of ``checkpoints/workshop3/agent_best.pt``.

    Returns:
        nn.Module: Q-network with 2 outputs.
    """
    ck = torch.load(W3_CKPT, map_location="cpu", weights_only=False)
    net = QNetwork(hidden_sizes=ck["config"]["hidden_sizes"])
    if pretrained:
        net.load_state_dict(ck["state_dict"])
    return net


class Scale(nn.Module):
    """Divide the input by fixed physical scales (critic of the balancer)."""

    def __init__(self, scale: np.ndarray) -> None:
        super().__init__()
        self.register_buffer("s", torch.as_tensor(scale, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x / self.s


Q_TEMP = 0.05            # Boltzmann temperature that turns the W3 Q-values into policy logits


def balancer_actor(pretrained: bool = True) -> nn.Module:
    """Actor of the balancer: the W3 Q-network whose outputs are read as logits Q / T.

    Args:
        pretrained (bool): Start from the W3 DQN weights.

    Returns:
        nn.Module: ``ScaledLogits`` module.
    """
    from agents.ppo import ScaledLogits
    return ScaledLogits(w3_balancer_net(pretrained), Q_TEMP)


def make_learner(role: str, n_actions: int, n_envs: int, perception: bool = True, linear: bool = False,
                 pretrained: bool = True, seed: int = 0, algo: str = "ppo"):
    """Create the learner of one role.

    Args:
        role (str): ``balancer``, ``guardian`` or ``pusher``.
        n_actions (int): Number of actions.
        n_envs (int): Parallel games (PPO trajectory buffers).
        perception (bool): W2 / W4 inputs (guardian, pusher).
        linear (bool): Linear actor (ablation "no deep network").
        pretrained (bool): Balancer starts from the W3 DQN.
        seed (int): Seed.
        algo (str): ``ppo`` (default) or ``dqn`` (pilot of the report).

    Returns:
        PPOAgent | DQNAgent: The learner.
    """
    torch.manual_seed(seed)
    obs_dim = OBS_DIM[(role, perception)]
    hidden = [] if linear else [128, 128]
    if algo == "dqn":
        net = w3_balancer_net(pretrained) if role == "balancer" else mlp(obs_dim, n_actions, hidden)
        return DQNAgent(net, obs_dim, n_actions, lr=1e-4 if role == "balancer" else 5e-4, seed=seed)
    from agents.ppo import PPOAgent, make_ppo
    if role == "balancer":
        actor = balancer_actor(pretrained)
        critic = nn.Sequential(Scale(OBS_SCALE), mlp(4, 1, [128, 128]))
        return PPOAgent(actor, critic, n_envs, lr=1e-4, ent_coef=0.001, horizon=4096, seed=seed)
    horizon = 4096 if role == "guardian" else 1024
    return make_ppo(obs_dim, n_actions, n_envs, hidden, seed=seed, lr=3e-4, ent_coef=0.01, horizon=horizon,
                    minibatch=256 if role == "guardian" else 128)


# --------------------------------------------------------------------------- #
# Policies (common interface)
# --------------------------------------------------------------------------- #
class NetPolicy:
    """Policy of a network for one role: greedy (DQN) or sampled from the logits (PPO actor).

    PPO learns *stochastic* policies, i.e. mixed strategies; their frozen snapshots keep
    sampling from the same distribution in the opponent pools and in the evaluation. Taking the
    arg-max instead changes the policy (a balancer that dithers between left and right becomes a
    bang-bang controller) and makes the outcomes of a pairing almost deterministic. Q-networks
    (the W3 / W6 DQNs) stay greedy.

    Args:
        role (str): Role name.
        net (nn.Module): Q-network (greedy) or actor returning logits (stochastic).
        perception (bool): Observation variant.
        name (str): Label for logs.
        stochastic (bool): Sample actions from ``softmax(logits)`` (Gumbel-max trick, own RNG).
        seed (int): Seed of the sampling RNG (reset per evaluation game batch, see :meth:`reseed`).
    """

    def __init__(self, role: str, net: nn.Module, perception: bool = True, name: str = "",
                 stochastic: bool = False, seed: int = 0) -> None:
        self.role, self.net, self.perception, self.name = role, net, perception, name or role
        self.stochastic = stochastic
        self.rng = np.random.RandomState(seed)

    def reseed(self, seed: int) -> None:
        """Restart the sampling RNG (reproducible evaluation).

        Args:
            seed (int): New seed.
        """
        self.rng = np.random.RandomState(seed)

    def obs(self, P, env, idx, j: int = 0) -> np.ndarray:
        """Role observation.

        Args:
            P (dict): Perception outputs.
            env: Game.
            idx (np.ndarray): Game indices.
            j (int): Pusher index.

        Returns:
            np.ndarray: Observations.
        """
        if self.role == "balancer":
            return balancer_obs(P, env, idx)
        if self.role == "guardian":
            return guardian_obs(P, env, idx, self.perception)
        return pusher_obs(P, env, idx, j, self.perception)

    @torch.no_grad()
    def act(self, P, env, idx, j: int = 0, eps: float = 0.0) -> np.ndarray:
        """Actions for the games ``idx``.

        Args:
            P (dict): Perception outputs.
            env: Game.
            idx (np.ndarray): Game indices.
            j (int): Pusher index.
            eps (float): Exploration.

        Returns:
            np.ndarray: Actions.
        """
        if len(idx) == 0:
            return np.zeros(0, dtype=int)
        q = self.net(torch.as_tensor(self.obs(P, env, idx, j), dtype=torch.float32))
        if self.stochastic:                          # Gumbel-max: a ~ softmax(logits)
            u = self.rng.uniform(1e-12, 1.0, size=tuple(q.shape))
            return (q.numpy() - np.log(-np.log(u))).argmax(axis=1)
        a = q.argmax(dim=1).numpy()
        if eps > 0:
            rand = self.rng.rand(len(a)) < eps
            a = np.where(rand, self.rng.randint(0, q.shape[1], len(a)), a)
        return a


def save_policy(path: Path, net: nn.Module, role: str, perception: bool, linear: bool, meta: dict) -> None:
    """Save a policy snapshot.

    Args:
        path (Path): Output ``.pt``.
        net (nn.Module): Q-network.
        role (str): Role.
        perception (bool): Observation variant.
        linear (bool): Linear network.
        meta (dict): Extra information (generation, steps, ...).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "role": role, "perception": perception,
                "linear": linear, "n_actions": list(net.parameters())[-1].shape[0], "meta": meta}, path)


def load_policy(path: Path, stochastic: bool = True) -> NetPolicy:
    """Load a policy snapshot written by :func:`save_policy`.

    Args:
        path (Path): Snapshot.
        stochastic (bool): Sample from the actor's logits (PPO snapshots; default) or act greedily.

    Returns:
        NetPolicy: Frozen policy.
    """
    ck = torch.load(path, map_location="cpu", weights_only=False)
    role, perc = ck["role"], ck["perception"]
    if role == "balancer":
        if any(k.startswith("q.") for k in ck["state_dict"]):
            from agents.ppo import ScaledLogits
            n_out = ck["state_dict"][[k for k in ck["state_dict"] if k.endswith("weight")][-1]].shape[0]
            net = ScaledLogits(QNetwork(n_actions=n_out, hidden_sizes=[128, 128]), Q_TEMP)
        else:
            net = w3_balancer_net(False)
    else:
        net = mlp(OBS_DIM[(role, perc)], ck["n_actions"], [] if ck["linear"] else [128, 128])
    net.load_state_dict(ck["state_dict"])
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return NetPolicy(role, net, perc, name=path.stem, stochastic=stochastic)
