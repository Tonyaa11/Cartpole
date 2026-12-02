"""
Double DQN learner shared by the three roles.

Machine Learning - Final Project (Team 5: Multi-Agent Game Playing)

Standard ingredients of Workshop 3 (experience replay, target network, Huber loss, gradient
clipping, epsilon-greedy exploration) plus Double-DQN targets (van Hasselt et al., 2016) and
one extension needed by the pusher: **SMDP transitions**. A pusher decision starts an
*option* that lasts k steps (wait = 5 steps, push = 32 steps); the replay stores the
discounted return of the option and its discount ``gamma^k``:

    y = R_option + gamma^k * (1 - done) * Q_target(s', argmax_a Q(s', a))

(Sutton, Precup and Singh, 1999). For one-step roles ``k = 1`` and the update is the usual one.
"""

from __future__ import annotations

import copy
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(in_dim: int, n_out: int, hidden: List[int]) -> nn.Sequential:
    """ReLU MLP with a linear output layer (Q-values are unbounded).

    Args:
        in_dim (int): Input size.
        n_out (int): Output size.
        hidden (List[int]): Hidden widths (empty = linear model).

    Returns:
        nn.Sequential: The network.
    """
    layers, prev = [], in_dim
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ReLU()]
        prev = h
    layers.append(nn.Linear(prev, n_out))
    return nn.Sequential(*layers)


class Replay:
    """Circular replay buffer of (s, a, R, s', done, discount).

    Args:
        cap (int): Capacity.
        obs_dim (int): Observation size.
        seed (int): Sampling seed.
    """

    def __init__(self, cap: int, obs_dim: int, seed: int = 0) -> None:
        self.cap, self.i, self.full = cap, 0, False
        self.s = np.zeros((cap, obs_dim), dtype=np.float32)
        self.s2 = np.zeros((cap, obs_dim), dtype=np.float32)
        self.a = np.zeros(cap, dtype=np.int64)
        self.r = np.zeros(cap, dtype=np.float32)
        self.d = np.zeros(cap, dtype=np.float32)
        self.g = np.zeros(cap, dtype=np.float32)
        self.rng = np.random.RandomState(seed)

    def __len__(self) -> int:
        return self.cap if self.full else self.i

    def add(self, s, a, r, s2, d, g) -> None:
        """Add a batch of transitions.

        Args:
            s (np.ndarray): States ``(b, obs_dim)``.
            a (np.ndarray): Actions ``(b,)``.
            r (np.ndarray): (Option) returns ``(b,)``.
            s2 (np.ndarray): Next states ``(b, obs_dim)``.
            d (np.ndarray): 1 if the episode terminated (no bootstrap).
            g (np.ndarray): Discount of the bootstrap term (gamma^k).
        """
        b = len(a)
        if b == 0:
            return
        idx = (self.i + np.arange(b)) % self.cap
        self.s[idx], self.a[idx], self.r[idx] = s, a, r
        self.s2[idx], self.d[idx], self.g[idx] = s2, d, g
        self.full = self.full or (self.i + b >= self.cap)
        self.i = (self.i + b) % self.cap

    def sample(self, b: int):
        """Uniform mini-batch as tensors.

        Args:
            b (int): Batch size.

        Returns:
            tuple: (s, a, r, s2, d, g) tensors.
        """
        idx = self.rng.randint(0, len(self), b)
        T = torch.as_tensor
        return T(self.s[idx]), T(self.a[idx]), T(self.r[idx]), T(self.s2[idx]), T(self.d[idx]), T(self.g[idx])


class DQNAgent:
    """Double DQN with a replay buffer and a hard-updated target network.

    Args:
        net (nn.Module): Q-network (observation -> Q-values).
        obs_dim (int): Observation size.
        n_actions (int): Number of actions.
        lr (float): Adam learning rate.
        gamma (float): Discount (only used to document; option discounts come with the data).
        buffer (int): Replay capacity.
        batch (int): Mini-batch size.
        target_every (int): Gradient updates between target-network copies.
        grad_clip (float): Max gradient norm.
        seed (int): Seed (replay sampling, exploration).
    """

    def __init__(self, net: nn.Module, obs_dim: int, n_actions: int, lr: float = 5e-4,
                 gamma: float = 0.99, buffer: int = 100_000, batch: int = 256,
                 target_every: int = 1000, grad_clip: float = 10.0, seed: int = 0) -> None:
        self.q = net
        self.q_t = copy.deepcopy(net)
        for p in self.q_t.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.replay = Replay(buffer, obs_dim, seed)
        self.n_actions, self.gamma, self.batch = n_actions, gamma, batch
        self.target_every, self.grad_clip = target_every, grad_clip
        self.rng = np.random.RandomState(seed + 17)
        self.updates = 0
        self.last_loss = float("nan")

    @torch.no_grad()
    def act(self, obs: np.ndarray, eps: float = 0.0, idx=None, greedy: bool = False) -> np.ndarray:
        """Epsilon-greedy actions for a batch of observations.

        Args:
            obs (np.ndarray): ``(b, obs_dim)``.
            eps (float): Exploration probability.
            idx: Game slots (unused; interface shared with ``PPOAgent``).
            greedy (bool): Ignore ``eps``.

        Returns:
            np.ndarray: ``(b,)`` actions.
        """
        if greedy:
            eps = 0.0
        if len(obs) == 0:
            return np.zeros(0, dtype=int)
        a = self.q(torch.as_tensor(obs, dtype=torch.float32)).argmax(dim=1).numpy()
        if eps > 0:
            rand = self.rng.rand(len(a)) < eps
            a = np.where(rand, self.rng.randint(0, self.n_actions, len(a)), a)
        return a

    def store(self, s, a, r, s2, d, g, idx=None) -> None:
        """Add transitions to the replay buffer (interface shared with ``PPOAgent``)."""
        self.replay.add(s, a, r, s2, d, g)

    def end_episode(self, idx) -> None:
        """No-op (replay transitions carry their own termination flags)."""

    def reset_buffers(self) -> None:
        """Empty the replay buffer (new opponents)."""
        self.replay = Replay(self.replay.cap, self.replay.s.shape[1], int(self.rng.randint(1 << 30)))

    @torch.no_grad()
    def q_values(self, obs: np.ndarray) -> np.ndarray:
        """Q-values of a batch (analysis only).

        Args:
            obs (np.ndarray): ``(b, obs_dim)``.

        Returns:
            np.ndarray: ``(b, n_actions)``.
        """
        return self.q(torch.as_tensor(obs, dtype=torch.float32)).numpy()

    def update(self, n: int = 1) -> Optional[float]:
        """Run ``n`` gradient steps (no-op until the buffer holds one batch).

        Args:
            n (int): Number of updates.

        Returns:
            Optional[float]: Last loss.
        """
        if len(self.replay) < max(self.batch, 1000):
            return None
        for _ in range(n):
            s, a, r, s2, d, g = self.replay.sample(self.batch)
            with torch.no_grad():
                a2 = self.q(s2).argmax(dim=1, keepdim=True)            # Double DQN: online argmax
                y = r + g * (1.0 - d) * self.q_t(s2).gather(1, a2).squeeze(1)
            q = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
            loss = F.smooth_l1_loss(q, y)
            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.q.parameters(), self.grad_clip)
            self.opt.step()
            self.updates += 1
            if self.updates % self.target_every == 0:
                self.q_t.load_state_dict(self.q.state_dict())
        self.last_loss = float(loss.detach())
        return self.last_loss

    def frozen_copy(self) -> nn.Module:
        """Snapshot of the online network for the opponent pool.

        Returns:
            nn.Module: Deep copy in eval mode without gradients.
        """
        net = copy.deepcopy(self.q).eval()
        for p in net.parameters():
            p.requires_grad_(False)
        return net
