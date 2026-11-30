"""
gan.py - Attacker generator, discriminator and critic for the adversarial-agent GAN.

Machine Learning - Workshop 5 (Generative Adversarial Networks)
Team 5 angle: "GANs for adversarial agents".

The GENERATOR is the policy of an adversarial agent. At every control step it
reads the last 16 true sensor readings of the CartPole (and the actions taken
before them) plus a noise vector z, and outputs the perturbation it injects
into the readings the Workshop 3 DQN receives. The DISCRIMINATOR is the
monitor it has to fool: it sees 16-step windows of REPORTED readings and
decides whether they come from normal operation (real) or from an attack
(generated).

Generator G (history window + z -> perturbation)
    window 5 x 16 --Conv1d s2--> 32 x 8 --Conv1d s2--> 64 x 4 --flatten--> 256
    [256, z (16), condition] --Linear--> 128 --ReLU--> --Linear--> 4 --Tanh
    The Tanh output in [-1, 1] is multiplied by the attack budget EPS (per
    state variable), so the perturbation can never exceed the budget. For
    tabular-like data the brief asks for fully-connected layers; the two
    convolutions only summarise the 16-step history (as the discriminator does).

Discriminator D / Critic C (reported window -> score), the SAME network
    input  = 5 scaled channels (x, x_dot, theta, theta_dot, action)
             + 4 physics-residual channels  r_k = s_hat_{k+1} - f(s_hat_k, a_k)
             (+ 1 label channel for the conditional GAN)
    9 x 16 --Conv1d s2--> 64 x 8 --Conv1d s2--> 128 x 4 --Linear--> 1
    LeakyReLU(0.2), no batch normalisation (the WGAN-GP penalty is defined per
    sample; Gulrajani et al., 2017). The residual channels give the network the
    information of a classic bad-data detector, so the generator must learn
    perturbations that are physically consistent, not just small. The vanilla
    discriminator returns a LOGIT (the sigmoid lives inside BCEWithLogitsLoss,
    which is mathematically the "Sigmoid output + BCE" of the brief); the
    critic returns an unbounded real score. Only the loss differs.

Conditional variant (optional cGAN item)
    The condition c in {-1, +1} is the push direction the attacker wants to
    force (left / right). It is concatenated to the generator input and given to
    the discriminator as a constant channel. For real windows the label is the
    majority push direction of the window, so D learns which windows are
    consistent with each label.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

NOISE_DIM = 16       # size of the noise vector z (the "style" of an attack)
WINDOW = 16          # time steps per window
IN_CH = 5            # x, x_dot, theta, theta_dot, action (scaled)
RES_CH = 4           # physics-residual channels seen by the discriminator


def init_weights(module: nn.Module) -> None:
    """DCGAN initialisation: N(0, 0.02) for convolutions and linear layers.

    Args:
        module (nn.Module): Layer visited by ``model.apply``.
    """
    if isinstance(module, (nn.Conv1d, nn.ConvTranspose1d, nn.Linear)):
        nn.init.normal_(module.weight, 0.0, 0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm1d):
        nn.init.normal_(module.weight, 1.0, 0.02)
        nn.init.zeros_(module.bias)


class AttackGenerator(nn.Module):
    """Adversarial agent: maps (history window, z[, c]) to a bounded perturbation.

    Args:
        noise_dim (int): Size of z.
        cond_dim (int): Size of the condition (0 = unconditional, 1 = target direction).
    """

    def __init__(self, noise_dim: int = NOISE_DIM, cond_dim: int = 0) -> None:
        super().__init__()
        self.noise_dim, self.cond_dim = noise_dim, cond_dim
        self.encoder = nn.Sequential(                                   # history summary
            nn.Conv1d(IN_CH, 32, kernel_size=4, stride=2, padding=1),    # 16 -> 8
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(32, 64, kernel_size=4, stride=2, padding=1),       # 8 -> 4
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(64 * 4 + noise_dim + cond_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 4),
            nn.Tanh(),                                                  # in [-1, 1] x EPS
        )
        self.apply(init_weights)

    def forward(self, w: torch.Tensor, z: torch.Tensor, c: torch.Tensor | None = None) -> torch.Tensor:
        """Perturbation for the LAST step of each history window.

        Args:
            w (torch.Tensor): Scaled history windows (batch, 5, 16).
            z (torch.Tensor): Noise (batch, noise_dim).
            c (torch.Tensor | None): Condition (batch, cond_dim).

        Returns:
            torch.Tensor: Perturbation in units of the budget, (batch, 4) in [-1, 1].
        """
        h = [self.encoder(w).flatten(1), z]
        if self.cond_dim:
            h.append(c)
        return self.head(torch.cat(h, dim=1))


class Discriminator(nn.Module):
    """Convolutional discriminator / critic over reported windows.

    Used as the vanilla-GAN discriminator (output = logit) and as the WGAN-GP
    critic (output = unbounded score).

    Args:
        in_channels (int): 9 (5 window + 4 residual) or 10 with a label channel.
    """

    def __init__(self, in_channels: int = IN_CH + RES_CH) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=4, stride=2, padding=1),    # 16 -> 8
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(64, 128, kernel_size=4, stride=2, padding=1),            # 8 -> 4
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.out = nn.Linear(128 * 4, 1)
        self.apply(init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Score windows.

        Args:
            x (torch.Tensor): Discriminator input (batch, in_channels, 16).

        Returns:
            torch.Tensor: One score per window, shape (batch,).
        """
        return self.out(self.features(x).flatten(1)).squeeze(1)


def disc_input(X: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, res_std: torch.Tensor,
               label: torch.Tensor | None = None) -> torch.Tensor:
    """Build the discriminator input from reported windows (differentiable).

    Args:
        X (torch.Tensor): Reported windows in physical units (batch, 16, 5).
        mean, std (torch.Tensor): State scaling (4,).
        res_std (torch.Tensor): Clean residual std (4,).
        label (torch.Tensor | None): Condition (batch,) in {-1, +1} or None.

    Returns:
        torch.Tensor: (batch, 9 or 10, 16), channels first.
    """
    from w5.w5_common import dynamics_torch
    S, A = X[..., :4], X[..., 4]
    res = (S[:, 1:] - dynamics_torch(S[:, :-1], A[:, :-1])) / res_std      # (b, 15, 4)
    res = torch.cat([torch.zeros_like(res[:, :1]), res], dim=1)            # pad step 0
    parts = [(S - mean) / std, (2.0 * A - 1.0)[..., None], res]
    if label is not None:
        parts.append(label[:, None, None].expand(-1, X.shape[1], 1))
    return torch.cat(parts, dim=-1).transpose(1, 2).contiguous()


def gradient_penalty(critic: nn.Module, real: torch.Tensor, fake: torch.Tensor,
                     lam: float = 10.0) -> torch.Tensor:
    """WGAN-GP penalty  lambda * E[(||grad_xhat C(xhat)||_2 - 1)^2].

    x_hat = eps * x + (1 - eps) * x_tilde with eps ~ U[0, 1] per sample, i.e.
    random points on the lines between real and generated samples, where the
    critic should be 1-Lipschitz (Gulrajani et al., 2017).

    Args:
        critic (nn.Module): The critic.
        real (torch.Tensor): Real batch (batch, C, ...).
        fake (torch.Tensor): Generated batch (same shape, detached).
        lam (float): Penalty weight (lambda = 10 in the paper and the brief).

    Returns:
        torch.Tensor: Scalar penalty (differentiable w.r.t. the critic).
    """
    shape = [real.size(0)] + [1] * (real.dim() - 1)
    eps = torch.rand(shape, device=real.device)
    x_hat = (eps * real + (1.0 - eps) * fake).requires_grad_(True)
    scores = critic(x_hat)
    grads = torch.autograd.grad(outputs=scores.sum(), inputs=x_hat,
                                create_graph=True, retain_graph=True)[0]
    norms = grads.flatten(1).norm(2, dim=1)
    return lam * ((norms - 1.0) ** 2).mean()


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters.

    Args:
        model (nn.Module): Any network.

    Returns:
        int: Parameter count.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    g, cg, d = AttackGenerator(), AttackGenerator(cond_dim=1), Discriminator()
    w = torch.randn(8, IN_CH, WINDOW)
    z = torch.randn(8, NOISE_DIM)
    print("G:", tuple(g(w, z).shape), f"{count_parameters(g):,} params")
    print("cG:", tuple(cg(w, z, torch.ones(8, 1)).shape), f"{count_parameters(cg):,} params")
    x = torch.randn(8, IN_CH + RES_CH, WINDOW)
    print("D:", tuple(d(x).shape), f"{count_parameters(d):,} params")
    print("GP:", float(gradient_penalty(d, x, torch.randn_like(x))))
    print(np.round(g(w, z)[0].detach().numpy(), 3))
