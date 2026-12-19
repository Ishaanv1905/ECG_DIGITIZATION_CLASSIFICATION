"""A compact 1D residual network for 12-lead ECGs."""

import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int):
        super().__init__()
        padding = kernel_size // 2
        self.body = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_channels, out_channels, kernel_size, 1, padding, bias=False),
            nn.BatchNorm1d(out_channels),
        )
        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels and stride == 1
            else nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.body(x) + self.shortcut(x))


class ResNet1d(nn.Module):
    """Takes (batch, leads, samples) in millivolts and returns one logit per class.

    The input scaling is a single mean and standard deviation stored with the weights.
    Scaling each ECG or lead separately would erase absolute voltage, which is how
    hypertrophy is diagnosed.
    """

    def __init__(
        self,
        n_leads: int = 12,
        n_classes: int = 5,
        widths: tuple[int, ...] = (64, 128, 256),
        kernel_size: int = 7,
        dropout: float = 0.3,
        mean: float = 0.0,
        std: float = 1.0,
    ):
        super().__init__()
        self.register_buffer("mean", torch.tensor(float(mean)))
        self.register_buffer("std", torch.tensor(float(std)))
        self.stem = nn.Sequential(
            nn.Conv1d(n_leads, widths[0], kernel_size, padding=kernel_size // 2, bias=False),
            nn.BatchNorm1d(widths[0]),
            nn.ReLU(inplace=True),
        )
        blocks, in_channels = [], widths[0]
        for width in widths:
            blocks += [
                ResidualBlock(in_channels, width, kernel_size, stride=2),
                ResidualBlock(width, width, kernel_size, stride=1),
            ]
            in_channels = width
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * in_channels, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.blocks(self.stem((x - self.mean) / self.std))
        return self.head(torch.cat([x.mean(dim=2), x.amax(dim=2)], dim=1))
