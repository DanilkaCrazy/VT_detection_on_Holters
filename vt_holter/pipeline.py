"""End-to-end CLI: WFDB record -> unified windows -> VT events -> JSON report."""

from __future__ import annotations

import argparse
import inspect
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Sequence

from .config import PipelineConfig
from .data.holter import HolterRecord, read_holter
from .detection.events import merge_events
from .detection.window import sliding_windows
from .evaluation.event_metrics import event_metrics
from .evaluation.report import write_report
from .preprocessing.leads import LeadMapper
from .preprocessing.quality import assess_quality
from .preprocessing.unify import unify


def _slice(record: HolterRecord, start_s: float, end_s: float) -> HolterRecord:
    start, end = int(start_s * record.fs), int(end_s * record.fs)
    return HolterRecord(
        record_name=record.record_name,
        patient_id=record.patient_id,
        signals=record.signals[:, start:end],
        fs=record.fs,
        lead_names=record.lead_names,
        duration_seconds=(end - start) / record.fs,
    )


def _predict(detector: Callable, x, mask):
    """Call a one-argument stub or a two-argument (batched) model scorer."""

    try:
        arity = len(inspect.signature(detector).parameters)
    except (TypeError, ValueError):
        arity = 1
    if arity >= 2:
        return detector(x[None, ...], mask[None, ...])
    return detector(x)


def run_pipeline(
    input_path: str | Path,
    output_dir: str | Path,
    cfg: PipelineConfig | None = None,
    detector: Callable | None = None,
    truth_intervals: Sequence[tuple] | None = None,
    weights: str | Path | None = None,
) -> dict:
    """Scan one long recording and persist events plus event-level metrics."""

    cfg = cfg or PipelineConfig.from_yaml()
    if detector is None:
        if weights is None:
            raise ValueError("A detector or model --weights is required; refusing silent zero scores")
        from .detection.detector import VTDetector
        from .training.registry import load_model

        bundle = load_model(weights, cfg)
        detector = VTDetector(bundle.model, cfg, bundle.temperature).predict
    output_dir = Path(output_dir)
    record = read_holter(input_path)
    mapper = LeadMapper()
    mask = mapper.mask(record.lead_names)
    windows = sliding_windows(int(record.duration_seconds * cfg.fs_target), cfg)

    probabilities, states = [], []
    for window in windows:
        segment = _slice(record, window.start, window.end)
        x = unify(segment, cfg, amplitude_mode=cfg.amplitude_mode, mapper=mapper)
        states.append(assess_quality(x, mask).state)
        probabilities.append(float(_predict(detector, x, mask)))

    events = merge_events(
        probabilities, windows, cfg, quality_states=states, record_id=record.record_name,
        smooth=True,
    )
    metrics = event_metrics(
        events, truth_intervals or [], record.duration_seconds / 3600.0
    )
    report = {
        "record_id": record.record_name,
        "model_version": cfg.model_version,
        "ontology_version": cfg.ontology_version,
        "n_windows": len(windows),
        "events": [asdict(event) for event in events],
        "metrics": metrics,
    }
    write_report(report, output_dir / "report.json")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="VT event detection in long ECG recordings")
    parser.add_argument("--config", default=None, help="YAML config path")
    parser.add_argument("--input", required=True, help="WFDB record base path")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--weights", default=None, help="Optional model weights path")
    args = parser.parse_args()
    if args.weights is None:
        parser.error("--weights is required (a trained model must be supplied)")
    cfg = PipelineConfig.from_yaml(args.config)
    report = run_pipeline(args.input, args.output, cfg=cfg, weights=args.weights)
    print(f"Detected {len(report['events'])} candidate VT events")


if __name__ == "__main__":
    main()
