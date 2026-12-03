"""Turn a sequence of window probabilities into clinically meaningful events."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
from scipy.ndimage import median_filter

from ..config import PipelineConfig
from ..preprocessing.quality import QualityState
from .window import Window


@dataclass
class VTEvent:
    event_id: str
    record_id: str
    start_time: float
    end_time: float
    duration_seconds: float
    max_probability: float
    mean_probability: float
    quality_status: str
    model_version: str
    review_status: str = "pending"
    onset_uncertain: bool = False


def _active_mask(quality_states: Optional[Sequence[QualityState]], n: int) -> np.ndarray:
    """UNCERTAIN windows stay in the run but are flagged for expert review.

    Only UNUSABLE windows veto a detection: with 2–3 Holter channels a single
    noisy slot must not suppress a genuine wide-QRS VT episode.
    """

    if quality_states is None:
        return np.ones(n, dtype=bool)
    return np.array([state is not QualityState.UNUSABLE for state in quality_states], dtype=bool)


def merge_events(
    probabilities,
    windows: Sequence[Window],
    cfg: PipelineConfig,
    quality_states: Optional[Sequence[QualityState]] = None,
    record_id: str = "",
    smooth: bool = False,
    gap_merge: bool = True,
) -> List[VTEvent]:
    """Apply tau_on/tau_off, minimum run length, gap merging and min duration."""

    probs = np.asarray(probabilities, dtype=float)
    if probs.size != len(windows):
        raise ValueError("probabilities and windows must have the same length")
    active = _active_mask(quality_states, probs.size)
    values = median_filter(probs, size=3, mode="nearest") if smooth else probs
    high = (values >= cfg.tau_on) & active

    runs: List[List[int]] = []
    index = 0
    while index < probs.size:
        if not high[index]:
            index += 1
            continue
        start = index
        while index + 1 < probs.size:
            if high[index + 1]:
                index += 1
                continue
            # Hysteresis may only continue a run that already has enough
            # above-threshold windows; it must never create one.
            if (
                active[index + 1]
                and values[index + 1] >= cfg.tau_off
                and index - start + 1 >= cfg.min_consecutive
            ):
                index += 1
                continue
            break
        if index - start + 1 >= cfg.min_consecutive:
            runs.append(list(range(start, index + 1)))
        index += 1

    if gap_merge and len(runs) > 1:
        merged: List[List[int]] = [runs[0]]
        for run in runs[1:]:
            previous = merged[-1]
            gap = windows[run[0]].start - windows[previous[-1]].end
            if gap <= cfg.max_gap_s:
                previous.extend(run)
            else:
                merged.append(run)
        runs = merged

    events: List[VTEvent] = []
    for number, run in enumerate(runs, start=1):
        start_time = float(windows[run[0]].start)
        end_time = float(windows[run[-1]].end)
        duration = end_time - start_time
        if duration < cfg.min_event_s:
            continue
        segment = probs[run]
        uncertain = (
            quality_states is not None
            and any(quality_states[index] is QualityState.UNCERTAIN for index in run)
        )
        events.append(
            VTEvent(
                event_id=f"VT_{number:06d}",
                record_id=record_id,
                start_time=start_time,
                end_time=end_time,
                duration_seconds=duration,
                max_probability=float(np.max(segment)),
                mean_probability=float(np.mean(segment)),
                quality_status="reviewed" if uncertain else "good",
                model_version=cfg.model_version,
                onset_uncertain=uncertain,
            )
        )
    return events
