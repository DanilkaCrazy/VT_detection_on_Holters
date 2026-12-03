"""Deterministic sliding windows with absolute time coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from ..config import PipelineConfig


@dataclass(frozen=True)
class Window:
    index: int
    start: float
    end: float


def sliding_windows(n_samples: int, cfg: PipelineConfig) -> List[Window]:
    """Split a recording into 10 s windows with a configurable overlap."""

    size, stride = cfg.window_samples, cfg.stride_samples
    if n_samples < size:
        return []
    count = 1 + (n_samples - size) // stride
    fs = cfg.fs_target
    return [
        Window(index=i, start=i * stride / fs, end=(i * stride + size) / fs)
        for i, index in enumerate(range(0, count * stride, stride))
    ]
