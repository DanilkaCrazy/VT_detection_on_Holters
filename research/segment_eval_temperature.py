"""Evaluate the already-trained 7x256 model on held-out records with a chosen T."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
import wfdb

from vt_holter.config import PipelineConfig
from vt_holter.evaluation.event_metrics import event_metrics
from vt_holter.segment_vt import SegmentCNN, mine_segments, segment_config

ROOT = Path(
    r"D:\ИТМО\Разработка нейросетевого алгоритма детекции и классификации нарушений ритма сердца"
    r"\ECG_detection\ECG_detection\data\raw"
)
BASE = Path(__file__).resolve().parent / "segment_vt"
MANIFEST = Path(__file__).resolve().parent / "unified_vt_corpus.jsonl"
SPLIT = Path(__file__).resolve().parent / "vt_dataset" / "split.csv"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--tau", type=float, default=0.9)
    args = parser.parse_args()

    cfg = segment_config(PipelineConfig.from_yaml())
    model = SegmentCNN(n_leads=cfg.n_slots)
    payload = torch.load(BASE / "segment_classifier.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(payload["state_dict"])
    rows = [json.loads(line) for line in MANIFEST.read_text(encoding="utf-8").splitlines()]
    with SPLIT.open(encoding="utf-8") as handle:
        held_out = sorted({r["record_id"] for r in csv.DictReader(handle)
                           if r["split"] == "test"})
    out = []
    for record_id in held_out:
        header = next(ROOT.glob(f"**/{record_id}.hea"), None)
        if header is None:
            continue
        events, mining = mine_segments(header.with_suffix(""), model, cfg, tau=args.tau,
                                       temperature=args.temperature)
        truth = [(r["event_start"], r["event_end"]) for r in rows
                 if r["record_id"] == record_id and r["canonical_label"] == "VT"
                 and r["annotation_level"] == "event" and r["event_start"] is not None]
        raw = wfdb.rdheader(str(header.with_suffix("")))
        metrics = event_metrics(events, truth, raw.sig_len / raw.fs / 3600.0,
                                tolerance_s=cfg.window_s)
        out.append({"record_id": record_id, "truth": len(truth), "n_events": len(events),
                    "sensitivity": metrics["event_sensitivity"],
                    "fa_per_hour": metrics["false_alarms_per_hour"], **mining})
    print(json.dumps({"temperature": args.temperature, "tau": args.tau, "records": out},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
