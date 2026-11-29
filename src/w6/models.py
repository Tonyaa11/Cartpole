"""
models.py - Networks used in the medical adaptation (Workshop 6).

Machine Learning - Workshop 6 (Medical Domain Adaptation & Clinical Integration)

PneumoCNN (main classifier)
    Four convolutional blocks [Conv3x3-BN-ReLU] x 2 + MaxPool (16-32-64-128
    channels), global average pooling, dropout 0.3 and a linear head that
    outputs one logit (pneumonia). 0.29 M parameters: a deliberately small
    network for 4.7 k training images on a CPU. ``encoder`` is everything up to
    the pooled 128-D feature vector, so it can be shared with the autoencoder.
    The last block (``encoder.blocks[3]``) is the Grad-CAM target layer.

ConvAutoencoder (Workshop 4 technique, transferred)
    The SAME encoder as PneumoCNN plus a mirrored decoder (bilinear upsampling
    + convolutions). Trained to reconstruct X-rays without labels, it provides
    (a) a medical-specific pre-training of the encoder (Raghu et al., 2019) and
    (b) an anomaly detector when trained on normal images only (as Workshop 4
    did with the "safe" CartPole windows).

RowLSTM (Workshop 2 weights, transferred)
    Reads the image as a sequence of rows (top -> bottom). A linear adapter maps
    each row (W pixels) to the 5 input channels of the Workshop 2 LSTM, whose two
    layers (64 hidden units) are copied from ``checkpoints/workshop2/model_best.pt``
    and either frozen or fine-tuned; a new head classifies the last hidden state.

XrayGenerator / XrayCritic (Workshop 5 technique, transferred)
    The DCGAN layout of Workshop 5 in 2-D: noise (128) -> 4x4x256 -> ... ->
    64x64x1 with transposed convolutions, BN and ReLU, Tanh output; the critic
    mirrors it with strided convolutions and LeakyReLU, no batch norm (WGAN-GP).
"""

from __future__ import annotations

import torch
import torch.nn as nn

CHANNELS = (16, 32, 64, 128)


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    """[Conv3x3-BN-ReLU] x 2 followed by 2x2 max pooling (halves H and W).

    Args:
        c_in (int): Input channels.
        c_out (int): Output channels.

    Returns:
        nn.Sequential: The block.
    """
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class Encoder(nn.Module):
    """Convolutional feature extractor shared by the classifier and the autoencoder."""

    def __init__(self, channels=CHANNELS) -> None:
        super().__init__()
        chans = (1,) + tuple(channels)
        self.blocks = nn.ModuleList([conv_block(chans[i], chans[i + 1]) for i in range(len(channels))])
        self.out_channels = channels[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Feature map of the last block, shape (n, 128, H/16, W/16)."""
        for b in self.blocks:
            x = b(x)
        return x


class PneumoCNN(nn.Module):
    """Pneumonia classifier: encoder + global average pooling + linear head."""

    def __init__(self, channels=CHANNELS, dropout: float = 0.3) -> None:
        super().__init__()
        self.encoder = Encoder(channels)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(self.encoder.out_channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logit of pneumonia, shape (n,)."""
        return self.head(self.encoder(x)).squeeze(1)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Pooled 128-D representation (used for FID and latent clustering)."""
        return self.head[1](self.head[0](self.encoder(x)))


class ConvAutoencoder(nn.Module):
    """Autoencoder whose encoder is identical to PneumoCNN's."""

    def __init__(self, channels=CHANNELS) -> None:
        super().__init__()
        self.encoder = Encoder(channels)
        rev = tuple(reversed(channels)) + (channels[0],)
        layers = []
        for i in range(len(channels)):
            layers += [nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                       nn.Conv2d(rev[i], rev[i + 1], 3, padding=1, bias=False),
                       nn.BatchNorm2d(rev[i + 1]), nn.ReLU(inplace=True)]
        layers += [nn.Conv2d(channels[0], 1, 3, padding=1)]          # linear output (standardised pixels)
        self.decoder = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruction, same shape as the input."""
        return self.decoder(self.encoder(x))


class RowLSTM(nn.Module):
    """Image classifier built around the Workshop 2 LSTM (rows as time steps).

    Args:
        width (int): Pixels per row (image width).
        hidden (int): LSTM hidden size (64 in Workshop 2).
        layers (int): LSTM layers (2 in Workshop 2).
        in_channels (int): Inputs per step expected by the LSTM (5 in Workshop 2).
        dropout (float): Dropout between LSTM layers (0.2 in Workshop 2).
    """

    def __init__(self, width: int, hidden: int = 64, layers: int = 2, in_channels: int = 5,
                 dropout: float = 0.2) -> None:
        super().__init__()
        self.adapter = nn.Sequential(nn.Linear(width, in_channels), nn.LayerNorm(in_channels))
        self.rnn = nn.LSTM(in_channels, hidden, num_layers=layers, batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logit of pneumonia, shape (n,)."""
        seq = self.adapter(x.squeeze(1))              # (n, H rows, 5 channels)
        _, (h, _) = self.rnn(seq)
        return self.head(h[-1]).squeeze(1)


class XrayGenerator(nn.Module):
    """DCGAN generator for 64 x 64 grayscale X-rays (Tanh output in [-1, 1])."""

    def __init__(self, noise_dim: int = 128, base: int = 32) -> None:
        super().__init__()
        self.noise_dim = noise_dim
        self.project = nn.Sequential(nn.Linear(noise_dim, base * 8 * 4 * 4), nn.BatchNorm1d(base * 8 * 4 * 4),
                                     nn.ReLU(inplace=True))
        def up(i, o):  # noqa: E306
            return [nn.ConvTranspose2d(i, o, 4, 2, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]
        self.net = nn.Sequential(*up(base * 8, base * 4), *up(base * 4, base * 2), *up(base * 2, base),
                                 nn.ConvTranspose2d(base, 1, 4, 2, 1), nn.Tanh())
        self.base = base

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Images (n, 1, 64, 64)."""
        return self.net(self.project(z).view(-1, self.base * 8, 4, 4))


class XrayCritic(nn.Module):
    """WGAN-GP critic for 64 x 64 X-rays (no batch norm, unbounded score)."""

    def __init__(self, base: int = 32) -> None:
        super().__init__()
        def down(i, o):  # noqa: E306
            return [nn.Conv2d(i, o, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True)]
        self.net = nn.Sequential(*down(1, base), *down(base, base * 2), *down(base * 2, base * 4),
                                 *down(base * 4, base * 8))
        self.out = nn.Linear(base * 8 * 4 * 4, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Critic score, shape (n,)."""
        return self.out(self.net(x).flatten(1)).squeeze(1)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    x = torch.randn(4, 1, 64, 64)
    for m in (PneumoCNN(), ConvAutoencoder(), RowLSTM(64), XrayCritic()):
        out = m(x)
        print(f"{type(m).__name__:16s} out {tuple(out.shape)} | {count_parameters(m):,} params")
    g = XrayGenerator()
    print(f"XrayGenerator    out {tuple(g(torch.randn(4, 128)).shape)} | {count_parameters(g):,} params")
