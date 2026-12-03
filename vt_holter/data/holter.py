"""Long-record WFDB reader with rhythm-interval extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import wfdb

from ..ontology import Ontology


@dataclass
class HolterRecord:
    """A long ECG recording in canonical (leads × samples) layout."""

    record_name: str
    patient_id: str
    signals: np.ndarray
    fs: float
    lead_names: Sequence[str]
    duration_seconds: float


def read_holter(path: str | Path, ontology: Ontology | None = None) -> HolterRecord:
    """Load a WFDB record; lead axis is transposed to ``(n_leads, n_samples)``."""

    record = wfdb.rdrecord(str(path))
    signals = np.asarray(record.p_signal, dtype=float).T
    fs = float(record.fs)
    comments = list(record.comments or [])
    patient_id = next(
        (c.split(":", 1)[1].strip() for c in comments if c.lower().startswith("patient_id")),
        record.record_name,
    )
    return HolterRecord(
        record_name=record.record_name,
        patient_id=patient_id,
        signals=signals,
        fs=fs,
        lead_names=tuple(record.sig_name or []),
        duration_seconds=float(record.sig_len) / fs,
    )


def vt_intervals(
    annotations,
    fs: float,
    ontology: Ontology | None = None,
    total_samples: Optional[int] = None,
) -> List[Tuple[float, float]]:
    """Convert ``(VT`` rhythm annotations into ``(start_s, end_s)`` intervals.

    An interval ends at the next rhythm annotation, since WFDB marks changes of
    rhythm rather than episode offsets. VF/VFL are deliberately not merged.
    """

    ontology = ontology or Ontology()
    samples = np.asarray(annotations.sample, dtype=int)
    notes = list(annotations.aux_note or [])
    # Beat annotations have no aux_note and must not truncate a rhythm interval.
    rhythm_positions = [
        i for i, note in enumerate(notes)
        if ontology._normalise(str(note)) in ontology._tables["wfdb"]
    ]
    intervals: List[Tuple[float, float]] = []
    for position, index in enumerate(rhythm_positions):
        token = str(notes[index])
        if ontology.canonical(token, source="wfdb") != "VT":
            continue
        start = float(samples[index]) / float(fs)
        if position + 1 < len(rhythm_positions):
            end_sample = int(samples[rhythm_positions[position + 1]])
        elif total_samples is not None:
            end_sample = int(total_samples)
        else:
            continue
        end = float(end_sample) / float(fs)
        if end > start:
            intervals.append((start, end))
    return intervals
