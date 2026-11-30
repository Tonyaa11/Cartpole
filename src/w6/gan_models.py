"""
gan_models.py - Generators of the Workshop 6 GANs (pre-fall windows and perturbations).

Machine Learning - Workshop 6 (Medical Robotics Control Adaptation, Team 5)

Workshop 5 built GANs whose generator is an adversarial AGENT (it perturbs the
sensor readings of the CartPole DQN) and whose critic is a monitor of 16-step
windows. Workshop 6 needs two generators that map noise to SIGNALS instead:

* ``ConditionalGenerator``: noise + label -> a labelled 16-step patient window
  (5 channels in CartPole coordinates), used to synthesise pre-fall windows
  for the class-imbalance experiment;
* ``Generator(out_channels=1)``: noise -> a 16-sample platform-acceleration
  waveform, the action space of the adversarial perturbation agent of the
  stress test.

Both follow the DCGAN guidelines (Radford et al., 2015) with 1-D transposed
convolutions over time. Their critics are the Workshop 5 ``Discriminator``
architecture, warm-started from the Workshop 5 critic (``adversarial.py``).

Generator (noise -> window)
    z (32-D) --Linear--> 128 x 4 --ConvT1d--> 64 x 8 --ConvT1d--> 32 x 16
    --Conv1d--> C x 16 --Tanh       (batch normalisation + ReLU between layers)
"""

from __future__ import annotations

import torch
import torch.nn as nn

from w5.gan import init_weights

NOISE_DIM = 32     # size of the latent noise vector z
OUT_CH = 6         # 5 physical channels + 1 label channel


class Generator(nn.Module):
    """Maps a noise vector to a 16-step signal (channels first).

    Args:
        noise_dim (int): Size of z.
        out_channels (int): Generated channels.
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
        """Generate signals.

        Args:
            z (torch.Tensor): Noise (batch, noise_dim).
            cond (torch.Tensor | None): Conditioning vector (batch, cond_dim).

        Returns:
            torch.Tensor: Signals (batch, out_channels, 16) in [-1, 1].
        """
        if self.cond_dim:
            z = torch.cat([z, cond], dim=1)
        h = self.project(z).view(-1, 128, 4)
        return self.upsample(h)


class ConditionalGenerator(nn.Module):
    """Class-conditional generator: the label is an input, not an output.

    Produces the five physical channels and appends the requested label as the
    constant sixth channel, so the critic input layout is (window, label).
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
