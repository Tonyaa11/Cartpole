"""
gan.py - Generator, Discriminator and Critic for labelled CartPole windows.

Machine Learning - Workshop 5 (Generative Adversarial Networks)

The samples are short multivariate time series (16 steps x 5 channels) plus a
label channel, so the networks follow the DCGAN guidelines (Radford et al.,
2015) with 1-D convolutions over time instead of 2-D convolutions over pixels:

Generator G (noise -> window)
    z (32-D) --Linear--> 128 x 4 --ConvT1d--> 64 x 8 --ConvT1d--> 32 x 16
    --Conv1d--> 6 x 16 --Tanh
    Batch normalisation + ReLU between layers (DCGAN). The six output channels
    are x, x_dot, theta, theta_dot, action and the label (all in [-1, 1]).

Discriminator D / Critic C (window -> score), the SAME network for both
    6 x 16 --Conv1d s2--> 64 x 8 --Conv1d s2--> 128 x 4 --Linear--> 1
    LeakyReLU(0.2), no batch normalisation: the gradient penalty of WGAN-GP is
    defined per sample, and batch norm would mix the samples of a batch
    (Gulrajani et al., 2017). The vanilla discriminator returns a LOGIT (the
    sigmoid lives inside ``BCEWithLogitsLoss`` for numerical stability, which is
    mathematically the "Sigmoid output + BCE" of the brief); the critic returns
    an unbounded real score. The only difference between them is the loss.

Conditional variant (optional cGAN item)
    ``ConditionalGenerator`` receives z concatenated with the label and outputs
    only the five physical channels; the given label is appended as channel 6,
    so the same discriminator architecture is reused unchanged.
"""

from __future__ import annotations

import torch
import torch.nn as nn

NOISE_DIM = 32     # size of the latent noise vector z
OUT_CH = 6         # 5 physical channels + 1 label channel
WINDOW = 16        # time steps


def init_weights(module: nn.Module) -> None:
    """DCGAN initialisation: N(0, 0.02) for (transposed) convolutions and linears.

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


class Generator(nn.Module):
    """Maps a noise vector to a labelled 16-step window (channels first).

    Args:
        noise_dim (int): Size of z.
        out_channels (int): Generated channels (6 = 5 physical + label).
        cond_dim (int): Size of a conditioning vector appended to z (0 = none).
    """

    def __init__(self, noise_dim: int = NOISE_DIM, out_channels: int = OUT_CH,
                 cond_dim: int = 0) -> None:
        super().__init__()
        self.noise_dim, self.cond_dim = noise_dim, cond_dim
        self.project = nn.Sequential(                 # z -> 128 channels x 4 steps
            nn.Linear(noise_dim + cond_dim, 128 * 4),
            nn.BatchNorm1d(128 * 4),
            nn.ReLU(inplace=True),
        )
        self.upsample = nn.Sequential(
            nn.ConvTranspose1d(128, 64, kernel_size=4, stride=2, padding=1),   # 4 -> 8
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(64, 32, kernel_size=4, stride=2, padding=1),    # 8 -> 16
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, out_channels, kernel_size=3, padding=1),             # 16 -> 16
            nn.Tanh(),                                 # data scaled to [-1, 1]
        )
        self.apply(init_weights)

    def forward(self, z: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        """Generate windows.

        Args:
            z (torch.Tensor): Noise (batch, noise_dim).
            cond (torch.Tensor | None): Conditioning vector (batch, cond_dim).

        Returns:
            torch.Tensor: Windows (batch, out_channels, 16) in [-1, 1].
        """
        if self.cond_dim:
            z = torch.cat([z, cond], dim=1)
        h = self.project(z).view(-1, 128, 4)
        return self.upsample(h)


class ConditionalGenerator(nn.Module):
    """Class-conditional generator: the label is an input, not an output.

    Produces the five physical channels and appends the requested label as the
    constant sixth channel, so the discriminator input layout is unchanged.
    """

    def __init__(self, noise_dim: int = NOISE_DIM) -> None:
        super().__init__()
        self.noise_dim = noise_dim
        self.net = Generator(noise_dim, out_channels=OUT_CH - 1, cond_dim=1)

    def forward(self, z: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        """Generate windows of the requested class.

        Args:
            z (torch.Tensor): Noise (batch, noise_dim).
            label (torch.Tensor): Labels in {-1, +1}, shape (batch,).

        Returns:
            torch.Tensor: Windows (batch, 6, 16); channel 6 is the given label.
        """
        x = self.net(z, label.view(-1, 1))
        lab = label.view(-1, 1, 1).expand(-1, 1, x.shape[-1])
        return torch.cat([x, lab], dim=1)


class Discriminator(nn.Module):
    """Convolutional discriminator / critic over labelled windows.

    Used as the vanilla-GAN discriminator (its output is a logit) and as the
    WGAN-GP critic (its output is an unbounded score).

    Args:
        in_channels (int): Input channels (6).
    """

    def __init__(self, in_channels: int = OUT_CH) -> None:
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
            x (torch.Tensor): Windows (batch, 6, 16).

        Returns:
            torch.Tensor: One score per window, shape (batch,).
        """
        return self.out(self.features(x).flatten(1)).squeeze(1)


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
    g, cg, d = Generator(), ConditionalGenerator(), Discriminator()
    z = torch.randn(8, NOISE_DIM)
    x = g(z)
    xc = cg(z, torch.tensor([1.0, -1.0] * 4))
    print("G:", tuple(x.shape), f"{count_parameters(g):,} params")
    print("cG:", tuple(xc.shape), f"{count_parameters(cg):,} params")
    print("D:", tuple(d(x).shape), f"{count_parameters(d):,} params")
    print("GP:", gradient_penalty(d, x.detach(), xc.detach()).item())
