"""Build the VT corpus manifest by auditing real WFDB headers and annotations."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd
import wfdb

from ..ontology import Ontology
from .holter import vt_intervals
from .manifest import build_manifest


def _row(dataset: str, record_id: str, patient_id: str, fs: float, leads, raw, source, ontology):
    return {
        "source_dataset": dataset,
        "record_id": record_id,
        "patient_id": patient_id,
        "sampling_rate": fs,
        "lead_names": tuple(leads or []),
        "raw_label": raw,
        "label_source": source,
        "canonical_label": ontology.canonical(raw, source),
        "annotation_level": ontology.annotation_level(raw, source),
        "annotation_source": "dataset_annotation",
        "inclusion_status": "included",
        "event_start": None,
        "event_end": None,
    }


def scan_rhythm_annotations(
    root: str | Path, dataset: str, ontology: Ontology | None = None
) -> List[dict]:
    """Extract one manifest row per VT rhythm annotation in a WFDB dataset."""

    ontology = ontology or Ontology()
    root = Path(root)
    rows: List[dict] = []
    for annotation in sorted(root.rglob("*.atr")):
        base = annotation.with_suffix("")
        try:
            header = wfdb.rdheader(str(base))
            ann = wfdb.rdann(str(base), "atr")
        except Exception:
            continue
        intervals = vt_intervals(ann, header.fs, ontology, total_samples=header.sig_len)
        for start, end in intervals:
            row = _row(
                dataset, header.record_name, header.record_name, header.fs,
                header.sig_name, "VT", "wfdb", ontology,
            )
            row.update(event_start=start, event_end=end)
            rows.append(row)
    return rows


def scan_snomed_headers(
    root: str | Path, dataset: str, ontology: Ontology | None = None
) -> List[dict]:
    """Extract record-level diagnostic labels from `#Dx:` WFDB header comments."""

    ontology = ontology or Ontology()
    rows: List[dict] = []
    for header_path in sorted(Path(root).rglob("*.hea")):
        try:
            text = header_path.read_text(encoding="utf-8", errors="replace")
            header = wfdb.rdheader(str(header_path.with_suffix("")))
        except Exception:
            continue
        codes = []
        for line in text.splitlines():
            match = re.match(r"^#\s*Dx\s*:\s*(.*)$", line.strip(), flags=re.I)
            if match:
                codes.extend(
                    code.strip() for code in re.split(r"[,\s;]+", match.group(1)) if code.strip()
                )
        for code in codes:
            row = _row(
                dataset, header.record_name, header.record_name, header.fs,
                header.sig_name, code, "snomed", ontology,
            )
            rows.append(row)
    return rows


def scan_ptbxl_scp(root: str | Path, ontology: Ontology | None = None) -> List[dict]:
    """Read PTB-XL diagnostic statements once and emit one row per SCP code."""

    ontology = ontology or Ontology()
    root = Path(root)
    database = root / "ptbxl_database.csv"
    statements = root / "scp_statements.csv"
    if not database.exists():
        return []
    rhythm_codes = set()
    if statements.exists():
        table = pd.read_csv(statements, index_col=0)
        for code, row in table.iterrows():
            if row.get("rhythm") == 1:
                rhythm_codes.add(str(code))
    frame = pd.read_csv(database, usecols=["ecg_id", "patient_id", "scp_codes"])
    rows: List[dict] = []
    for record in frame.itertuples(index=False):
        try:
            codes = ast.literal_eval(str(record.scp_codes))
        except (ValueError, SyntaxError):
            continue
        if not isinstance(codes, dict):
            continue
        for code in codes:
            if str(code) not in rhythm_codes:
                continue
            row = _row(
                "ptbxl", str(record.ecg_id), str(record.patient_id), 500.0,
                (), str(code), "scp", ontology,
            )
            row["annotation_source"] = "scp_statement"
            rows.append(row)
    return rows


def build_corpus(
    root: str | Path,
    datasets: Dict[str, str] | None = None,
    ontology: Ontology | None = None,
) -> List:
    """Assemble a deduplicated manifest from the configured source datasets."""

    ontology = ontology or Ontology()
    datasets = datasets or {
        "vfdb": "rhythm", "mitbih": "rhythm", "incart": "rhythm",
        "chapman": "snomed", "cpsc2018": "snomed", "cpsc2018_extra": "snomed",
        "ptbxl": "scp",
    }
    root = Path(root)
    raw: List[dict] = []
    for name, kind in datasets.items():
        folder = root / name
        if not folder.exists():
            continue
        if kind == "rhythm":
            raw.extend(scan_rhythm_annotations(folder, name, ontology))
        elif kind == "snomed":
            raw.extend(scan_snomed_headers(folder, name, ontology))
        elif kind == "scp":
            search_root = folder / "physionet.org" / "files" / "ptb-xl" / "1.0.3"
            raw.extend(scan_ptbxl_scp(search_root if search_root.exists() else folder, ontology))
    return build_manifest(raw, ontology)
