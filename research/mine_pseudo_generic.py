"""Generic miner: held-out records -> pseudo-labelled VT fragments + event metrics."""

from __future__ import annotations

import argparse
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
MANIFEST = Path(__file__).resolve().parent / "unified_vt_corpus.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--window-s", type=float, default=10.0)
    parser.add_argument("--min-event-s", type=float, default=15.0)
    parser.add_argument("--min-consecutive", type=int, default=3)
    args = parser.parse_args()

    dataset = Path(args.dataset)
    out = Path(args.out)
    stats = json.loads((dataset / "dataset_stats.json").read_text(encoding="utf-8"))
    tau = float(stats["tau_on_validation"])
    cfg = PipelineConfig.from_yaml().with_overrides(
        window_s=args.window_s, min_event_s=args.min_event_s,
        min_consecutive=args.min_consecutive, tau_off=tau,
    )
    with (dataset / "split.csv").open(encoding="utf-8") as handle:
        test_records = sorted({row["record_id"] for row in csv.DictReader(handle)
                               if row["split"] == "test"})
    rows = [json.loads(line) for line in MANIFEST.read_text(encoding="utf-8").splitlines()]
    summary, pseudo_lines = [], []
    for record_id in test_records:
        header = next(ROOT.glob(f"**/{record_id}.hea"), None)
        if header is None:
            continue
        report = mine_holter_windows(header.with_suffix(""), dataset / "vt_classifier.pt",
                                     out / record_id, cfg=cfg, tau=tau)
        fragments = [json.loads(line) for line in
                     (out / record_id / "approved_windows.jsonl").read_text(
                         encoding="utf-8").splitlines() if line.strip()]
        for fragment in fragments:
            fragment.update(annotation_source="model_pseudo", review_status="pending",
                            label="VT", tau=tau)
            pseudo_lines.append(json.dumps(fragment, ensure_ascii=False))
        truth = [(r["event_start"], r["event_end"]) for r in rows
                 if r["record_id"] == record_id and r["canonical_label"] == "VT"
                 and r["annotation_level"] == "event" and r["event_start"] is not None]
        events = [VTEvent(**item) for item in json.loads(
            (out / record_id / "mined_events.json").read_text(encoding="utf-8"))]
        import wfdb
        raw = wfdb.rdheader(str(header.with_suffix("")))
        metrics = event_metrics(events, truth, raw.sig_len / raw.fs / 3600.0)
        summary.append({
            "record_id": record_id, "n_windows": report["n_windows"],
            "n_approved": report["n_approved_windows"], "n_events": report["n_events"],
            "truth_events": len(truth),
            "event_sensitivity": metrics["event_sensitivity"],
            "false_alarms_per_hour": metrics["false_alarms_per_hour"],
            "onset_error": metrics["onset_error"],
        })
    (out / "pseudo_windows.jsonl").write_text(
        "\n".join(pseudo_lines) + ("\n" if pseudo_lines else ""), encoding="utf-8")
    (out / "mining_summary.json").write_text(
        json.dumps({"tau": tau, "window_s": args.window_s, "test_records": summary,
                    "total_pseudo_windows": len(pseudo_lines)}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    print(json.dumps({"tau": tau, "window_s": args.window_s, "records": len(summary),
                      "pseudo_windows": len(pseudo_lines),
                      "event_sensitivity_mean": round(
                          sum(s["event_sensitivity"] for s in summary) / max(1, len(summary)), 3)},
                     indent=2))


if __name__ == "__main__":
    main()
