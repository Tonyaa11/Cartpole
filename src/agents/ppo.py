"""
PPO actor-critic learner shared by the three roles (independent PPO, one learner per agent).

Machine Learning - Final Project (Team 5: Multi-Agent Game Playing)

Why PPO and not the DQN of Workshop 3: in the pilot (``runs/final/pilot_dqn``) a Double DQN
with replay needed more than 100k steps to balance a plain cart-pole from scratch and, starting
from the W3 DQN, did not improve against pushers within 150k steps per phase, while the
opponents kept changing. On-policy PPO (Schulman et al., 2017) with GAE (Schulman et al., 2016)
copes better with this non-stationarity: it never replays transitions collected against
older opponents. Independent PPO is a strong baseline in cooperative and competitive MARL
(de Witt et al., 2020; Yu et al., 2022).

Details
-------
* separate actor (logits) and critic (value) MLPs; advantages normalised per batch;
  clipped surrogate (0.2), value loss 0.5, entropy bonus, gradient-norm clip 0.5;
* **SMDP-GAE** for the pusher: a decision's reward is the discounted sum over its option
  and its discount is gamma^k, so ``delta = R + gamma^k V(s') - V(s)`` and the GAE recursion
  multiplies by ``lambda * gamma^k``;
* trajectories are kept **per game slot** (the runner passes game indices), so GAE runs
  over each game's own sequence of decisions; an update happens every ``horizon`` decisions;
* **transfer from W3**: the balancer's actor *is* the W3 Q-network, its logits being
  ``Q(s, a) / T`` (Boltzmann policy of the W3 DQN, T = ``q_temp``); the critic starts from
  scratch.
"""

from __future__ import annotations

import copy
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from agents.dqn import mlp


class ScaledLogits(nn.Module):
    """Wraps a Q-network so that its outputs become policy logits ``Q / T``."""

    def __init__(self, qnet: nn.Module, temperature: float) -> None:
        super().__init__()
        self.q, self.T = qnet, temperature

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.q(x) / self.T


class PPOAgent:
    """Discrete-action PPO learner with per-game trajectory buffers.

    Args:
        actor (nn.Module): Observation -> logits.
        critic (nn.Module): Observation -> value (output shape (b, 1)).
        n_envs (int): Number of game slots (trajectory buffers).
        lr (float): Adam learning rate of the actor.
        gamma (float): Discount of one control step (used only for logging).
        lr_critic (float): Adam learning rate of the critic.
        reward_scale (float): Rewards are multiplied by it inside the learner (keeps value
            targets of order 1-10; survival rewards would otherwise reach ~100).
        lam (float): GAE lambda.
        clip (float): PPO clip range.
        epochs (int): Optimisation epochs per update.
        minibatch (int): Mini-batch size.
        ent_coef (float): Entropy bonus.
        horizon (int): Decisions collected (over all games) between updates.
        seed (int): Seed.
    """

    def __init__(self, actor: nn.Module, critic: nn.Module, n_envs: int, lr: float = 3e-4, gamma: float = 0.99,
                 lam: float = 0.95, clip: float = 0.2, epochs: int = 8, minibatch: int = 256,
                 ent_coef: float = 0.01, horizon: int = 4096, seed: int = 0, lr_critic: float = 1e-3,
                 reward_scale: float = 0.1) -> None:
        self.actor, self.critic = actor, critic
        # separate optimisers and gradient clipping: the value loss must not swamp the policy gradient
        self.opt_pi = torch.optim.Adam(actor.parameters(), lr=lr)
        self.opt_v = torch.optim.Adam(critic.parameters(), lr=lr_critic)
        self.reward_scale = reward_scale
        self.n_envs, self.gamma, self.lam, self.clip = n_envs, gamma, lam, clip
        self.epochs, self.minibatch, self.ent_coef, self.horizon = epochs, minibatch, ent_coef, horizon
        self.gen = torch.Generator().manual_seed(seed)
        self.rng = np.random.RandomState(seed)
        self.reset_buffers()
        self.updates, self.stats = 0, {}

    # ------------------------------------------------------------------ #
    def reset_buffers(self) -> None:
        """Drop all collected data (start of a phase or after an update)."""
        self.open = [None] * self.n_envs          # pending decision per game: (obs, a, logp, v)
        self.traj: List[list] = [[] for _ in range(self.n_envs)]
        self.count = 0

    @torch.no_grad()
    def act(self, obs: np.ndarray, eps: float = 0.0, idx: Optional[np.ndarray] = None,
            greedy: bool = False) -> np.ndarray:
        """Sample actions (and remember log-probabilities and values for the update).

        Args:
            obs (np.ndarray): ``(b, obs_dim)``.
            eps (float): Ignored (exploration comes from the stochastic policy).
            idx (Optional[np.ndarray]): Game slots of the rows (needed while training).
            greedy (bool): Most likely action, nothing recorded (evaluation).

        Returns:
            np.ndarray: ``(b,)`` actions.
        """
        if len(obs) == 0:
            return np.zeros(0, dtype=int)
        o = torch.as_tensor(obs, dtype=torch.float32)
        logits = self.actor(o)
        if greedy or idx is None:
            return logits.argmax(dim=1).numpy()
        dist = torch.distributions.Categorical(logits=logits)
        a = dist.sample()
        logp = dist.log_prob(a).numpy()
        v = self.critic(o).squeeze(-1).numpy()
        a = a.numpy()
        for r, i in enumerate(idx):
            self.open[i] = (obs[r].copy(), int(a[r]), float(logp[r]), float(v[r]))
        return a

    def store(self, s, a, r, s2, d, g, idx: np.ndarray) -> None:
        """Close the pending decisions of games ``idx`` with their (option) reward.

        Args:
            s, a: Unused (kept by :meth:`act`), present for interface compatibility.
            r (np.ndarray): Option returns ``(b,)``.
            s2 (np.ndarray): Next observations ``(b, obs_dim)`` (bootstrap at truncation).
            d (np.ndarray): 1 if the episode terminated.
            g (np.ndarray): Discount gamma^k of the option.
            idx (np.ndarray): Game slots.
        """
        for k, i in enumerate(idx):
            if self.open[i] is None:
                continue
            o, ai, lp, v = self.open[i]
            self.traj[i].append([o, ai, lp, v, float(r[k]), float(g[k]), float(d[k]), s2[k].copy()])
            self.open[i] = None
            self.count += 1

    def end_episode(self, idx: np.ndarray) -> None:
        """Mark the end of the current trajectory segment of games ``idx`` (reset happened).

        Args:
            idx (np.ndarray): Game slots.
        """
        for i in idx:
            if self.traj[i]:
                self.traj[i][-1].append("end")

    # ------------------------------------------------------------------ #
    def update(self, n: int = 1) -> Optional[float]:
        """Run a PPO update when ``horizon`` decisions have been collected.

        Args:
            n (int): Ignored (interface compatibility with ``DQNAgent``).

        Returns:
            Optional[float]: Policy loss of the last mini-batch, or None if no update.
        """
        if self.count < self.horizon:
            return None
        O, A, LP, ADV, RET = [], [], [], [], []
        for i in range(self.n_envs):
            tr = self.traj[i]
            if not tr:
                continue
            obs = np.stack([t[0] for t in tr]).astype(np.float32)
            nxt = np.stack([t[7] for t in tr]).astype(np.float32)
            with torch.no_grad():
                v_next = self.critic(torch.as_tensor(nxt)).squeeze(-1).numpy()
            v = np.array([t[3] for t in tr])
            r = np.array([t[4] for t in tr]) * self.reward_scale
            g = np.array([t[5] for t in tr])
            d = np.array([t[6] for t in tr])
            ends = np.array([len(t) > 8 for t in tr])
            # bootstrap value of the next decision: the stored value of the next record when the
            # segment continues; V(s') of the stored next observation at an episode end / cut
            adv = np.zeros(len(tr))
            last = 0.0
            for t in reversed(range(len(tr))):
                if t == len(tr) - 1 or ends[t]:
                    nv, cont = v_next[t], 0.0
                else:
                    nv, cont = v[t + 1], 1.0
                delta = r[t] + g[t] * (1.0 - d[t]) * nv - v[t]
                last = delta + g[t] * self.lam * (1.0 - d[t]) * cont * last
                adv[t] = last
            O.append(obs)
            A.append(np.array([t[1] for t in tr]))
            LP.append(np.array([t[2] for t in tr]))
            ADV.append(adv)
            RET.append(adv + v)
        O = torch.as_tensor(np.concatenate(O))
        A = torch.as_tensor(np.concatenate(A), dtype=torch.long)
        LP = torch.as_tensor(np.concatenate(LP), dtype=torch.float32)
        ADV = torch.as_tensor(np.concatenate(ADV), dtype=torch.float32)
        RET = torch.as_tensor(np.concatenate(RET), dtype=torch.float32)
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        N = len(O)
        for _ in range(self.epochs):
            perm = torch.as_tensor(self.rng.permutation(N))
            for s in range(0, N, self.minibatch):
                b = perm[s:s + self.minibatch]
                dist = torch.distributions.Categorical(logits=self.actor(O[b]))
                ratio = (dist.log_prob(A[b]) - LP[b]).exp()
                pg = -torch.min(ratio * ADV[b], ratio.clamp(1 - self.clip, 1 + self.clip) * ADV[b]).mean()
                ent = dist.entropy().mean()
                self.opt_pi.zero_grad()
                (pg - self.ent_coef * ent).backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                self.opt_pi.step()
                vl = F.mse_loss(self.critic(O[b]).squeeze(-1), RET[b])
                self.opt_v.zero_grad()
                vl.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                self.opt_v.step()
        self.updates += 1
        self.stats = dict(pg=pg.item(), vl=vl.item(), ent=ent.item(), n=N)
        # keep the pending (open) decisions; drop the used trajectories
        self.traj = [[] for _ in range(self.n_envs)]
        self.count = 0
        return self.stats["pg"]

    def frozen_copy(self) -> nn.Module:
        """Snapshot of the actor for the opponent pool (greedy at evaluation).

        Returns:
            nn.Module: Deep copy in eval mode without gradients.
        """
        net = copy.deepcopy(self.actor).eval()
        for p in net.parameters():
            p.requires_grad_(False)
        return net

    @property
    def q(self) -> nn.Module:
        """The actor (saved as the role's policy network)."""
        return self.actor


def make_ppo(obs_dim: int, n_actions: int, n_envs: int, hidden: List[int], actor: Optional[nn.Module] = None,
             seed: int = 0, **kw) -> PPOAgent:
    """Build a PPO learner with MLP actor / critic (or a given actor, e.g. the W3 network).

    Args:
        obs_dim (int): Observation size.
        n_actions (int): Number of actions.
        n_envs (int): Game slots.
        hidden (List[int]): Hidden widths ([] = linear).
        actor (Optional[nn.Module]): Pre-built actor (transfer).
        seed (int): Seed.
        **kw: PPO hyperparameters.

    Returns:
        PPOAgent: The learner.
    """
    torch.manual_seed(seed)
    actor = actor if actor is not None else mlp(obs_dim, n_actions, hidden)
    if not isinstance(actor, ScaledLogits) and len(hidden) > 0:
        last = [m for m in actor.modules() if isinstance(m, nn.Linear)][-1]
        last.weight.data.mul_(0.01)                 # near-uniform initial policy
        nn.init.zeros_(last.bias)
    critic = mlp(obs_dim, 1, hidden if hidden else [64, 64])
    return PPOAgent(actor, critic, n_envs, seed=seed, **kw)
