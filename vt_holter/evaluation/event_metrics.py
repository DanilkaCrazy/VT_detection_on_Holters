"""Event-level metrics for long Holter recordings."""

from __future__ import annotations

from typing import List, Sequence, Tuple

from ..detection.events import VTEvent

PSEUDO_STATUSES = frozenset({"pseudo", "pseudo_accepted"})


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def event_metrics(
    predicted: Sequence[VTEvent],
    truth_intervals: Sequence[Tuple[float, float]],
    hours: float,
    tolerance_s: float = 10.0,
) -> dict:
    """Greedy one-to-one matching with onset/offset tolerance.

    Pseudo-labelled events never count as detections, and unmatched predictions
    become false alarms per recording hour.
    """

    candidates = [event for event in predicted if event.review_status not in PSEUDO_STATUSES]
    used = set()
    onset_errors: List[float] = []
    offset_errors: List[float] = []
    latencies: List[float] = []

    for event in candidates:
        # Tolerance is a hard gate: filter first, then pick the best candidate.
        acceptable = []
        for index, (start, end) in enumerate(truth_intervals):
            if index in used:
                continue
            if abs(event.start_time - start) > tolerance_s:
                continue
            if abs(event.end_time - end) > tolerance_s:
                continue
            overlap = max(0.0, min(event.end_time, end) - max(event.start_time, start))
            acceptable.append((overlap, index))
        if not acceptable:
            continue
        best_overlap, best_index = max(acceptable)
        if best_overlap <= 0:
            continue
        true_start, true_end = truth_intervals[best_index]
        used.add(best_index)
        onset_errors.append(abs(event.start_time - true_start))
        offset_errors.append(abs(event.end_time - true_end))
        latencies.append(max(0.0, event.start_time - true_start))

    tp = len(used)
    fn = len(truth_intervals) - tp
    fp = len(candidates) - tp
    sensitivity = _safe_div(tp, tp + fn)
    precision = _safe_div(tp, tp + fp)
    f1 = _safe_div(2 * precision * sensitivity, precision + sensitivity)
    seconds = max(float(hours), 0.0) * 3600.0
    covered = min(1.0, _safe_div(sum(e.duration_seconds for e in candidates), seconds))
    return {
        "event_sensitivity": sensitivity,
        "event_precision": precision,
        "event_f1": f1,
        "tp_events": tp,
        "fp_events": fp,
        "fn_events": fn,
        "false_alarms_per_hour": _safe_div(fp, hours),
        "onset_error": float(sum(onset_errors) / len(onset_errors)) if onset_errors else 0.0,
        "offset_error": float(sum(offset_errors) / len(offset_errors)) if offset_errors else 0.0,
        "detection_latency": float(sum(latencies) / len(latencies)) if latencies else 0.0,
        "coverage": covered,
    }
