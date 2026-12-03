"""Dilated 1D-ResNet with an explicit channel-availability mask."""

from __future__ import annotations

import torch
import torch.nn as nn


class DilatedResBlock(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        padding = dilation * 2
        self.conv1 = nn.Conv1d(channels, channels, 5, padding=padding, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, 5, padding=padding, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + residual)


class DilatedResNet1D(nn.Module):
    def __init__(self, n_slots: int = 12, base: int = 32, n_blocks: int = 6) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(n_slots, base, 7, padding=3),
            nn.BatchNorm1d(base),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.blocks = nn.ModuleList(
            [DilatedResBlock(base, 2 ** (i % 4)) for i in range(n_blocks)]
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(base, 1)

    def forward(self, x, mask=None):
        if mask is not None:
            x = x * mask.view(-1, x.shape[1], 1)
        out = self.stem(x)
        for block in self.blocks:
            out = block(out)
        return self.head(self.pool(out).squeeze(-1))

    def freeze_encoder(self, frozen: bool = True) -> None:
        for parameter in list(self.stem.parameters()) + [p for b in self.blocks for p in b.parameters()]:
            parameter.requires_grad = not frozen

    def freeze_first_n(self, n: int) -> None:
        self.freeze_encoder(False)
        for block in self.blocks[:n]:
            for parameter in block.parameters():
                parameter.requires_grad = False

    def encoder_parameters(self):
        return list(self.stem.parameters()) + [p for b in self.blocks for p in b.parameters()]
