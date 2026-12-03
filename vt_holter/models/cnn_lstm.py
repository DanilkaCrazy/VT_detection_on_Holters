"""Experimental CNN-LSTM track (use after downsampling to 100–250 Hz)."""

from __future__ import annotations

import torch
import torch.nn as nn


class CNNLSTM1D(nn.Module):
    def __init__(self, n_slots: int = 12, base: int = 16, hidden: int = 32) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_slots, base, 7, padding=3), nn.ReLU(), nn.MaxPool1d(4)
        )
        self.lstm = nn.LSTM(base, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x, mask=None):
        if mask is not None:
            x = x * mask.view(-1, x.shape[1], 1)
        out = self.conv(x).transpose(1, 2)
        output, _ = self.lstm(out)
        return self.head(output[:, -1])
