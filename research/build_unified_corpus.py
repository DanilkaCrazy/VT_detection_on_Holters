"""Build the unified VT corpus JSONL from all available heterogeneous datasets."""

from __future__ import annotations

import argparse
import collections
import json
from dataclasses import asdict
from pathlib import Path

from vt_holter.data.builder import build_corpus
from vt_holter.ontology import Ontology

DEFAULT_ROOT = Path(
    r"D:\ИТМО\Разработка нейросетевого алгоритма детекции и классификации нарушений ритма сердца"
    r"\ECG_detection\ECG_detection\data\raw"
)
OUT = Path(__file__).resolve().parent / "unified_vt_corpus.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    args = parser.parse_args()

    ontology = Ontology()
    records = build_corpus(Path(args.root), ontology=ontology)
    with OUT.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")

    by_dataset = collections.Counter(r.source_dataset for r in records)
    by_label = collections.Counter(r.canonical_label for r in records)
    by_level = collections.Counter(r.annotation_level for r in records)
    vt = [r for r in records if r.canonical_label == "VT"]
    vt_by_dataset = collections.Counter(r.source_dataset for r in vt)
    summary = {
        "records": len(records),
        "by_dataset": dict(by_dataset),
        "by_label": dict(by_label),
        "by_annotation_level": dict(by_level),
        "VT_total": len(vt),
        "VT_by_dataset": dict(vt_by_dataset),
        "VT_event_level": sum(1 for r in vt if r.annotation_level == "event"),
        "ontology_version": ontology.version,
    }
    (OUT.with_suffix(".summary.json")).write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
