"""Build window-level VT training data from the unified corpus, then train a classifier.

Only event-level VT annotations are used as positives. Record-level VT (e.g.
CPSC2018_extra Q1083) is kept for source-level analysis but is NOT converted
into fake episode boundaries.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np
import wfdb

from ..config import PipelineConfig
from ..data.holter import HolterRecord, vt_intervals
from ..models.resnet1d import DilatedResNet1D
from ..ontology import Ontology
from ..preprocessing.leads import LeadMapper
from ..preprocessing.unify import unify
from .registry import ModelBundle, save_bundle
from .source import train_source
from .transfer import pos_weight_ratio

HARD_NEGATIVES = frozenset({"VFL", "VF", "PVC", "BBB", "BIGEMINY", "SVT", "PACED"})


@dataclass
class WindowSample:
    record_id: str
    start_s: float
    label: int
    canonical_label: str
    source_dataset: str
    window: np.ndarray


def _load_record(path: Path) -> HolterRecord | None:
    try:
        record = wfdb.rdrecord(str(path.with_suffix("")))
    except Exception:
        return None
    return HolterRecord(
        record_name=record.record_name,
        patient_id=record.record_name,
        signals=np.asarray(record.p_signal, dtype=float).T,
        fs=float(record.fs),
        lead_names=tuple(record.sig_name or []),
        duration_seconds=float(record.sig_len) / float(record.fs),
    )


def _window_at(record: HolterRecord, cfg: PipelineConfig, start_s: float, mapper: LeadMapper):
    start = int(start_s * record.fs)
    end = start + int(cfg.window_s * record.fs)
    segment = HolterRecord(
        record_name=record.record_name, patient_id=record.patient_id,
        signals=record.signals[:, start:end], fs=record.fs,
        lead_names=record.lead_names, duration_seconds=(end - start) / record.fs,
    )
    mask = mapper.mask(record.lead_names)
    return unify(segment, cfg, amplitude_mode=cfg.amplitude_mode, mapper=mapper), mask


def build_windows(
    root: Path,
    manifest_path: Path,
    cfg: PipelineConfig,
    max_per_class: int = 200,
    seed: int = 42,
) -> List[WindowSample]:
    """Extract balanced 10-s windows using the unified manifest."""

    ontology = Ontology()
    mapper = LeadMapper()
    rng = np.random.default_rng(seed)
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    positives = [r for r in rows if r["canonical_label"] == "VT" and r["annotation_level"] == "event"]
    # Two-lead Holter-like sources keep the first window extraction cheap and
    # avoid mixing 12-lead clinical records into the target-domain training set.
    holter_sources = {"vfdb", "mitbih", "nsrdb", "shdb-af"}
    hard = [r for r in rows if r["canonical_label"] in HARD_NEGATIVES
            and r["source_dataset"] in holter_sources]
    normal = [r for r in rows if r["canonical_label"] in {"NSR", "NONVT"}
              and r["source_dataset"] in holter_sources]

    cached: dict[str, HolterRecord] = {}
    samples: List[WindowSample] = []

    def get_record(row: dict) -> HolterRecord | None:
        candidates = list(root.glob(f"**/{row['record_id']}.hea"))
        if not candidates:
            return None
        if candidates[0].stem not in cached:
            cached[candidates[0].stem] = _load_record(candidates[0])
        return cached[candidates[0].stem]

    for row in positives[:max_per_class]:
        record = get_record(row)
        if record is None:
            continue
        annotation = wfdb.rdann(str(next(root.glob(f"**/{row['record_id']}.atr")).with_suffix("")), "atr")
        intervals = vt_intervals(annotation, record.fs, ontology, total_samples=int(record.duration_seconds * record.fs))
        matching = [iv for iv in intervals if abs(iv[0] - row["event_start"]) < 0.1]
        if not matching:
            continue
        start, end = matching[0]
        centre = min(start + max(0.0, (end - start) / 2), record.duration_seconds - cfg.window_s)
        window, _ = _window_at(record, cfg, centre, mapper)
        samples.append(WindowSample(row["record_id"], centre, 1, "VT", row["source_dataset"], window))

    for row in hard[:max_per_class]:
        record = get_record(row)
        if record is None or record.duration_seconds < cfg.window_s:
            continue
        start_s = float(row["event_start"]) if row.get("event_start") is not None else float(
            rng.uniform(0, record.duration_seconds - cfg.window_s)
        )
        start_s = min(start_s, record.duration_seconds - cfg.window_s)
        window, _ = _window_at(record, cfg, start_s, mapper)
        samples.append(WindowSample(row["record_id"], start_s, 0, row["canonical_label"],
                                    row["source_dataset"], window))

    for row in normal[:max_per_class]:
        record = get_record(row)
        if record is None or record.duration_seconds < cfg.window_s:
            continue
        start_s = float(row["event_start"]) if row.get("event_start") is not None else float(
            rng.uniform(0, record.duration_seconds - cfg.window_s)
        )
        start_s = min(start_s, record.duration_seconds - cfg.window_s)
        window, _ = _window_at(record, cfg, start_s, mapper)
        samples.append(WindowSample(row["record_id"], start_s, 0, "NSR", row["source_dataset"], window))

    add_record_negatives(samples, root, cfg, positives, ontology, mapper, rng)
    return samples


def _labelled_intervals(annotation, fs: float, ontology: Ontology, labels, total_samples):
    """Return (start, end, label) for selected WFDB rhythm annotations."""

    samples = np.asarray(annotation.sample, dtype=int)
    notes = list(annotation.aux_note or [])
    positions = [
        i for i, note in enumerate(notes)
        if ontology._normalise(str(note)) in ontology._tables["wfdb"]
    ]
    result = []
    for order, index in enumerate(positions):
        label = ontology.canonical(str(notes[index]), "wfdb")
        if label not in labels:
            continue
        start = float(samples[index]) / fs
        end = (
            float(samples[positions[order + 1]]) / fs
            if order + 1 < len(positions) else float(total_samples) / fs
        )
        if end > start:
            result.append((start, end, label))
    return result


def add_record_negatives(
    samples: List[WindowSample],
    root: Path,
    cfg: PipelineConfig,
    positives: Sequence[dict],
    ontology: Ontology,
    mapper: LeadMapper,
    rng: np.random.Generator,
    per_record: int = 3,
) -> List[WindowSample]:
    """Sample normal and mimic windows from the same long records."""

    seen_records = {row["record_id"] for row in positives}
    for record_id in seen_records:
        candidates = list(root.glob(f"**/{record_id}.hea"))
        if not candidates:
            continue
        record = _load_record(candidates[0])
        if record is None:
            continue
        annotation_path = candidates[0].with_suffix(".atr")
        if not annotation_path.exists():
            continue
        annotation = wfdb.rdann(str(annotation_path.with_suffix("")), "atr")
        abnormal = _labelled_intervals(
            annotation, record.fs, ontology,
            {"VT", "VF", "VFL", "PVC", "BIGEMINY"}, int(record.duration_seconds * record.fs),
        )
        mimics = [iv for iv in abnormal if iv[2] in {"VF", "VFL", "PVC", "BIGEMINY"}]
        normal_slots = []
        for attempt in range(per_record * 5):
            start = float(rng.uniform(0, max(0.0, record.duration_seconds - cfg.window_s)))
            if all(start + cfg.window_s < a or start > b for a, b, _ in abnormal):
                normal_slots.append(start)
            if len(normal_slots) >= per_record:
                break
        for start in normal_slots:
            window, _ = _window_at(record, cfg, start, mapper)
            samples.append(WindowSample(record_id, start, 0, "NSR", "holter_negative", window))
        for start, _, label in mimics[:per_record]:
            start = min(start, record.duration_seconds - cfg.window_s)
            window, _ = _window_at(record, cfg, start, mapper)
            samples.append(WindowSample(record_id, start, 0, label, "holter_mimic", window))
    return samples


def split_by_record(samples: Sequence[WindowSample], seed: int = 42):
    records = sorted({sample.record_id for sample in samples})
    rng = np.random.default_rng(seed)
    rng.shuffle(records)
    n_test = max(1, int(0.15 * len(records)))
    n_val = max(1, int(0.15 * len(records)))
    assignment = {}
    for index, record in enumerate(records):
        assignment[record] = "test" if index < n_test else "val" if index < n_test + n_val else "train"
    groups = {"train": [], "val": [], "test": []}
    for sample in samples:
        groups[assignment[sample.record_id]].append(sample)
    return groups["train"], groups["val"], groups["test"]


def train_classifier(
    samples: Sequence[WindowSample],
    cfg: PipelineConfig,
    output_dir: Path,
    epochs: int = 3,
    base: int = 16,
    n_blocks: int = 4,
) -> dict:
    """Train a dilated 1D-ResNet on the window corpus and save a model bundle."""

    from torch import from_numpy

    train, val, test = split_by_record(samples, cfg.seed)
    model = DilatedResNet1D(n_slots=cfg.n_slots, base=base, n_blocks=n_blocks)
    X = from_numpy(np.stack([sample.window for sample in train]).astype(np.float32))
    y = from_numpy(np.array([sample.label for sample in train], dtype=np.float32)).view(-1, 1)
    batches = []
    batch_size = 8
    for start in range(0, len(train), batch_size):
        batches.append((X[start:start + batch_size], y[start:start + batch_size]))
    labels = np.array([sample.label for sample in train])
    history = train_source(model, batches, cfg, epochs=epochs, learning_rate=1e-3)
    output_dir.mkdir(parents=True, exist_ok=True)
    bundle = ModelBundle(
        model=model,
        config_hash=f"{cfg.window_samples}:{cfg.fs_target}:{cfg.seed}",
        dataset_version=f"unified_corpus_{len(samples)}w",
        ontology_version=cfg.ontology_version,
        model_version=cfg.model_version,
        model_kwargs={"base": base, "n_blocks": n_blocks},
    )
    save_bundle(bundle, output_dir / "vt_classifier.pt")
    (output_dir / "training_report.json").write_text(
        json.dumps({
            "n_samples": len(samples),
            "n_train": len(train), "n_val": len(val), "n_test": len(test),
            "positives": int(sum(s.label for s in samples)),
            "pos_weight": pos_weight_ratio(labels),
            "loss_history": history,
            "split_unit": "record_id (patient proxy)",
        }, indent=2),
        encoding="utf-8",
    )
    return {"n_samples": len(samples), "n_train": len(train), "loss_history": history}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a VT window classifier")
    parser.add_argument("--root", required=True, help="raw data root")
    parser.add_argument("--manifest", required=True, help="unified corpus JSONL")
    parser.add_argument("--output", required=True, help="model output directory")
    parser.add_argument("--max-per-class", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    cfg = PipelineConfig.from_yaml()
    samples = build_windows(Path(args.root), Path(args.manifest), cfg, max_per_class=args.max_per_class)
    result = train_classifier(samples, cfg, Path(args.output), epochs=args.epochs)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
