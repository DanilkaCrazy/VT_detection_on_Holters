"""Mine held-out records with the 5-second VT model and compare with the 10-second model."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from vt_holter.config import PipelineConfig
from vt_holter.detection.events import VTEvent
from vt_holter.evaluation.event_metrics import event_metrics
from vt_holter.mining import mine_holter_windows

ROOT = Path(
    r"D:\ИТМО\Разработка нейросетевого алгоритма детекции и классификации нарушений ритма сердца"
    r"\ECG_detection\ECG_detection\data\raw"
)
DATASET = Path(__file__).resolve().parent / "vt_dataset_5s"
WEIGHTS = DATASET / "vt_classifier.pt"
MANIFEST = Path(__file__).resolve().parent / "unified_vt_corpus.jsonl"
OUT = Path(__file__).resolve().parent / "vt_pseudo_mined_5s"

cfg = PipelineConfig.from_yaml().with_overrides(window_s=5.0, min_event_s=5.0, tau_off=0.45)
stats = json.loads((DATASET / "dataset_stats.json").read_text(encoding="utf-8"))
tau = float(stats["tau_on_validation"])

with (DATASET / "split.csv").open(encoding="utf-8") as handle:
    test_records = sorted({row["record_id"] for row in csv.DictReader(handle) if row["split"] == "test"})

rows = [json.loads(line) for line in MANIFEST.read_text(encoding="utf-8").splitlines()]
summary, pseudo_lines = [], []
for record_id in test_records:
    header = next(ROOT.glob(f"**/{record_id}.hea"), None)
    if header is None:
        continue
    report = mine_holter_windows(header.with_suffix(""), WEIGHTS, OUT / record_id, cfg=cfg, tau=tau)
    fragments = [
        json.loads(line) for line in
        (OUT / record_id / "approved_windows.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for fragment in fragments:
        fragment.update(annotation_source="model_pseudo", review_status="pending",
                        label="VT", tau=tau)
        pseudo_lines.append(json.dumps(fragment, ensure_ascii=False))
    truth = [(r["event_start"], r["event_end"]) for r in rows
             if r["record_id"] == record_id and r["canonical_label"] == "VT"
             and r["annotation_level"] == "event" and r["event_start"] is not None]
    events = [VTEvent(**item) for item in json.loads(
        (OUT / record_id / "mined_events.json").read_text(encoding="utf-8")
    )]
    import wfdb
    raw = wfdb.rdheader(str(header.with_suffix("")))
    metrics = event_metrics(events, truth, raw.sig_len / raw.fs / 3600.0)
    summary.append({
        "record_id": record_id,
        "n_windows": report["n_windows"],
        "n_approved": report["n_approved_windows"],
        "n_events": report["n_events"],
        "truth_events": len(truth),
        "event_sensitivity": metrics["event_sensitivity"],
        "false_alarms_per_hour": metrics["false_alarms_per_hour"],
        "onset_error": metrics["onset_error"],
    })

(OUT / "pseudo_windows.jsonl").write_text(
    "\n".join(pseudo_lines) + ("\n" if pseudo_lines else ""), encoding="utf-8"
)
(OUT / "mining_summary.json").write_text(
    json.dumps({"tau": tau, "window_s": 5, "test_records": summary,
                "total_pseudo_windows": len(pseudo_lines)}, indent=2, ensure_ascii=False),
    encoding="utf-8",
)
print(json.dumps({"tau": tau, "records": len(summary), "pseudo_windows": len(pseudo_lines),
                  "event_sensitivity_mean": round(
                      sum(s["event_sensitivity"] for s in summary) / max(1, len(summary)), 3)},
                 indent=2))
