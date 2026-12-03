"""Signal-quality gates with unusable / uncertain / usable states.

Thresholds follow Fotsing et al. (2023) but are rescaled to a 10-second window:
an outright rejection requires flatline or excessive missing data, while
morphology scores downgrade to ``UNCERTAIN`` instead of discarding potentially
diagnostic wide-QRS episodes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List

import numpy as np


class QualityState(str, Enum):
    USABLE = "usable"
    UNCERTAIN = "uncertain"
    UNUSABLE = "unusable"


@dataclass
class QualityResult:
    state: QualityState
    reasons: List[str] = field(default_factory=list)
    iscore: float = 0.0
    ascore: float = 0.0
    hr_estimate: float = 0.0


def _chunk_correlation(signal: np.ndarray, n_chunks: int = 10) -> float:
    chunks = np.array_split(np.nan_to_num(signal, nan=0.0), n_chunks)
    chunks = [c - np.mean(c) for c in chunks if np.std(c) > 1e-9]
    if len(chunks) < 2:
        return 0.0
    scores = []
    for i in range(len(chunks)):
        for j in range(i + 1, len(chunks)):
            denom = np.linalg.norm(chunks[i]) * np.linalg.norm(chunks[j])
            if denom > 1e-12:
                scores.append(float(np.dot(chunks[i], chunks[j]) / denom))
    return float(np.mean(scores)) if scores else 0.0


def assess_quality(window: np.ndarray, mask: np.ndarray, fs: float = 500.0) -> QualityResult:
    """Score a unified 12-slot window and decide its usability."""

    x = np.asarray(window, dtype=float)
    active = np.flatnonzero(np.asarray(mask) > 0)
    reasons: List[str] = []
    if active.size == 0:
        return QualityResult(QualityState.UNUSABLE, ["no_usable_channels"])

    data = x[active]
    nan_ratio = float(np.isnan(data).mean())
    flat_channels = int(np.sum(np.nanmax(np.abs(np.diff(data, axis=-1)), axis=-1) < 1e-6))
    if nan_ratio >= 0.2:
        return QualityResult(QualityState.UNUSABLE, ["nan_ratio"], 0.0, 0.0, 0.0)
    if flat_channels == data.shape[0]:
        return QualityResult(QualityState.UNUSABLE, ["flatline"])

    scores = [_chunk_correlation(row) for row in data]
    iscore = float(np.clip(np.mean(scores), 0.0, 1.0)) if scores else 0.0
    # Cluster correction: in the ambiguous band a morphology-consistent cluster
    # can restore confidence (Fotsing iScore -> aScore). Wide QRS is preserved.
    ascore = iscore
    if 0.65 <= iscore <= 0.75:
        ascore = min(1.0, max(iscore, float(np.mean(sorted(scores)[-2:]))))
        reasons.append("iscore_cluster_review")

    crossings = int(np.mean([np.sum(np.diff(np.signbit(np.nan_to_num(row))) != 0) for row in data]))
    hr_estimate = float(crossings / 2.0 * 60.0 / (x.shape[-1] / fs)) if x.shape[-1] else 0.0
    if crossings < max(10, int(0.1 * x.shape[-1])):
        reasons.append("few_zero_crossings")
    if hr_estimate > 240:
        reasons.append("high_hr_check_morphology")

    if nan_ratio > 0.05 or flat_channels > 0 or ascore < 0.40:
        return QualityResult(QualityState.UNCERTAIN, reasons, iscore, ascore, hr_estimate)
    return QualityResult(QualityState.USABLE, reasons, iscore, ascore, hr_estimate)
