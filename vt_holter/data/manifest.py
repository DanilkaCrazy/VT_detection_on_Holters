"""Versioned corpus manifest with explicit supervision levels and splits."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..ontology import Ontology


@dataclass(frozen=True)
class CorpusRecord:
    """One record (or one event-bearing record) in the VT corpus."""

    source_dataset: str
    record_id: str
    patient_id: str
    sampling_rate: float
    lead_names: Sequence[str]
    units: str = "mV"
    gain: float = 1.0
    raw_label: str = ""
    canonical_label: str = "OTHER"
    annotation_level: str = "unknown"
    event_start: Optional[float] = None
    event_end: Optional[float] = None
    annotation_source: str = ""
    label_confidence: Optional[float] = None
    inclusion_status: str = "included"
    cohort_split: str = "unassigned"


def build_manifest(
    rows: Iterable[dict[str, Any]], ontology: Ontology | None = None
) -> List[CorpusRecord]:
    """Normalise raw rows, resolve labels and drop exact duplicate records."""

    ontology = ontology or Ontology()
    records: List[CorpusRecord] = []
    seen: set[Tuple[str, str]] = set()
    for row in rows:
        data = dict(row)
        key = (
            str(data.get("source_dataset", "")),
            str(data.get("record_id", "")),
            str(data.get("raw_label", "")),
            data.get("event_start"),
            data.get("event_end"),
        )
        if key in seen:
            continue
        seen.add(key)
        source = str(data.pop("label_source", ""))
        raw = str(data.get("raw_label", ""))
        if "canonical_label" not in data or data["canonical_label"] is None:
            data["canonical_label"] = ontology.canonical(raw, source)
        if "annotation_level" not in data or data["annotation_level"] is None:
            data["annotation_level"] = ontology.annotation_level(raw, source)
        lead_names = data.get("lead_names", ())
        if isinstance(lead_names, str):
            lead_names = (lead_names,)
        data["lead_names"] = tuple(lead_names)
        known = {k: v for k, v in data.items() if k in CorpusRecord.__dataclass_fields__}
        records.append(CorpusRecord(**known))
    return records


def event_intervals(record: CorpusRecord) -> List[Tuple[float, float]]:
    """Return event boundaries only when supervision really is event-level."""

    if record.annotation_level != "event":
        return []
    if record.event_start is None or record.event_end is None:
        return []
    return [(float(record.event_start), float(record.event_end))]


def is_pseudo(record: CorpusRecord) -> bool:
    return str(record.annotation_source).lower() == "model_pseudo"


def patient_split(
    records: Sequence[CorpusRecord],
    test_size: float = 0.15,
    val_size: float = 0.15,
    seed: int = 42,
) -> Tuple[List[CorpusRecord], List[CorpusRecord], List[CorpusRecord]]:
    """Split whole patients into train/val/test and stamp ``cohort_split``."""

    eligible = [
        record for record in records
        if record.inclusion_status == "included"
        and str(record.annotation_source).lower() != "model_pseudo"
    ]
    patients = sorted({record.patient_id for record in eligible})
    rng = np.random.default_rng(seed)
    rng.shuffle(patients)
    n_test = int(round(len(patients) * test_size))
    n_val = int(round(len(patients) * val_size))
    assignment = {}
    for index, patient in enumerate(patients):
        if index < n_test:
            assignment[patient] = "test"
        elif index < n_test + n_val:
            assignment[patient] = "val"
        else:
            assignment[patient] = "train"
    groups = {name: [] for name in ("train", "val", "test")}
    for record in eligible:
        split = assignment[record.patient_id]
        groups[split].append(replace(record, cohort_split=split))
    return groups["train"], groups["val"], groups["test"]


def dataset_holdout(records: Sequence[CorpusRecord], holdout: str) -> Tuple[List, List]:
    """Dataset-wise holdout: never mix a whole source dataset into training."""

    train = [r for r in records if r.source_dataset != holdout]
    held = [r for r in records if r.source_dataset == holdout]
    return train, held
