"""Candidate mining in unlabelled Holter recordings."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np

from .config import PipelineConfig
from .data.holter import HolterRecord, read_holter
from .detection.detector import VTDetector
from .detection.events import VTEvent, merge_events
from .detection.window import sliding_windows
from .preprocessing.leads import LeadMapper
from .preprocessing.quality import QualityState, assess_quality
from .preprocessing.unify import unify
from .training.registry import load_model


def mine_candidates(
    events: Iterable[VTEvent],
    min_probability: float = 0.7,
    states: Sequence[QualityState] | None = None,
) -> List[VTEvent]:
    """Keep high-confidence candidates and mark them for expert review."""

    result = []
    for event in events:
        if event.max_probability < min_probability:
            continue
        result.append(replace(event, review_status="pending"))
    return result


def mine_holter_windows(
    record_path: str | Path,
    weights_path: str | Path,
    output_dir: str | Path,
    cfg: PipelineConfig | None = None,
    tau: float | None = None,
    min_consecutive: int | None = None,
) -> dict:
    """Scan a Holter record and export the fragments approved by the classifier.

    Only windows with probability >= tau (default: config tau_on = 0.85) and
    usable signal quality are accepted; they are then merged into events.
    """

    cfg = cfg or PipelineConfig.from_yaml()
    tau = cfg.tau_on if tau is None else tau
    if min_consecutive is not None:
        cfg = cfg.with_overrides(min_consecutive=min_consecutive)

    bundle = load_model(weights_path, cfg)
    detector = VTDetector(bundle.model, cfg, bundle.temperature)
    record = read_holter(record_path)
    mapper = LeadMapper()
    mask = mapper.mask(record.lead_names)
    windows = sliding_windows(int(record.duration_seconds * cfg.fs_target), cfg)

    probabilities, states, fragments = [], [], []
    for window in windows:
        start = int(window.start * record.fs)
        end = int(window.end * record.fs)
        segment = HolterRecord(
            record_name=record.record_name, patient_id=record.patient_id,
            signals=record.signals[:, start:end], fs=record.fs,
            lead_names=record.lead_names, duration_seconds=(end - start) / record.fs,
        )
        x = unify(segment, cfg, amplitude_mode=cfg.amplitude_mode, mapper=mapper)
        quality = assess_quality(x, mask)
        probability = float(detector.predict(x[None, ...], mask[None, ...])[0])
        probabilities.append(probability)
        states.append(quality.state)
        if probability >= tau and quality.state is QualityState.USABLE:
            fragments.append({
                "record_id": record.record_name,
                "window_index": window.index,
                "start_s": window.start,
                "end_s": window.end,
                "probability": probability,
                "quality": quality.state.value,
            })

    events = merge_events(
        probabilities, windows, cfg, quality_states=states, record_id=record.record_name
    )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "approved_windows.jsonl").write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in fragments) + "\n",
        encoding="utf-8",
    )
    (destination / "mined_events.json").write_text(
        json.dumps([asdict(event) for event in events], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {
        "record_id": record.record_name,
        "n_windows": len(windows),
        "tau": tau,
        "n_approved_windows": len(fragments),
        "n_events": len(events),
        "mean_probability": float(np.mean(probabilities)) if probabilities else 0.0,
    }
