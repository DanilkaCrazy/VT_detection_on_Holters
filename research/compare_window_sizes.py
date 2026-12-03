"""Compare 10/20/30-second windows for VT detection on held-out Holter records."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
import wfdb

from vt_holter.config import PipelineConfig
from vt_holter.dataset_vt import (
    collect_windows, record_split, train_and_calibrate, write_dataset,
)
from vt_holter.detection.events import VTEvent
from vt_holter.evaluation.event_metrics import event_metrics
from vt_holter.mining import mine_holter_windows
from vt_holter.training.calibration import expected_calibration_error

ROOT = Path(
    r"D:\ИТМО\Разработка нейросетевого алгоритма детекции и классификации нарушений ритма сердца"
    r"\ECG_detection\ECG_detection\data\raw"
)
MANIFEST = Path(__file__).resolve().parent / "unified_vt_corpus.jsonl"
OUT = Path(__file__).resolve().parent / "window_size_comparison"


def val_ece(model, items, cfg):
    x = torch.as_tensor(np.stack([i.window for i in items]).astype(np.float32))
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(x).squeeze(-1)).numpy()
    y = np.array([i.label for i in items])
    return expected_calibration_error(probs, y)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in MANIFEST.read_text(encoding="utf-8").splitlines()]
    summary = []
    for window_s in (10.0, 20.0, 30.0):
        cfg = PipelineConfig.from_yaml().with_overrides(
            window_s=window_s, min_event_s=window_s, min_consecutive=2,
            stride_ratio=0.5, tau_off=0.45,
        )
        dataset_dir = OUT / f"dataset_{int(window_s)}s"
        windows = collect_windows(ROOT, MANIFEST, cfg)
        groups = record_split(windows, cfg.seed)
        model, tau, report = train_and_calibrate(groups, cfg, epochs=12)
        stats = write_dataset(groups, cfg, dataset_dir, model, tau, report)
        stats["val_ece"] = val_ece(model, groups["val"], cfg)
        (dataset_dir / "dataset_stats.json").write_text(
            json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

        mined_dir = OUT / f"mined_{int(window_s)}s"
        mining_records = []
        with (dataset_dir / "split.csv").open(encoding="utf-8") as handle:
            test_records = sorted({r["record_id"] for r in csv.DictReader(handle)
                                   if r["split"] == "test"})
        for record_id in test_records:
            header = next(ROOT.glob(f"**/{record_id}.hea"), None)
            if header is None:
                continue
            mine_cfg = cfg.with_overrides(tau_off=tau)
            result = mine_holter_windows(header.with_suffix(""), dataset_dir / "vt_classifier.pt",
                                         mined_dir / record_id, cfg=mine_cfg, tau=tau)
            truth = [(r["event_start"], r["event_end"]) for r in rows
                     if r["record_id"] == record_id and r["canonical_label"] == "VT"
                     and r["annotation_level"] == "event" and r["event_start"] is not None]
            events = [VTEvent(**item) for item in json.loads(
                (mined_dir / record_id / "mined_events.json").read_text(encoding="utf-8"))]
            raw = wfdb.rdheader(str(header.with_suffix("")))
            metrics = event_metrics(events, truth, raw.sig_len / raw.fs / 3600.0,
                                    tolerance_s=window_s)
            mining_records.append({
                "record_id": record_id,
                "n_events": result["n_events"],
                "truth_events": len(truth),
                "event_sensitivity": metrics["event_sensitivity"],
                "false_alarms_per_hour": metrics["false_alarms_per_hour"],
                "onset_error": metrics["onset_error"],
            })
        summary.append({
            "window_s": window_s,
            "n_windows": stats["n_windows"],
            "positives": stats["positives"],
            "tau": tau,
            "val_auprc": stats["best_val_auprc"],
            "val_ece": stats["val_ece"],
            "event_sensitivity_mean": round(
                sum(r["event_sensitivity"] for r in mining_records) / max(1, len(mining_records)), 3),
            "false_alarms_per_hour_mean": round(
                sum(r["false_alarms_per_hour"] for r in mining_records) / max(1, len(mining_records)), 3),
            "records": mining_records,
        })
        (OUT / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"window={int(window_s)}s tau={tau:.3f} AUPRC={stats['best_val_auprc']:.3f} "
              f"ECE={stats['val_ece']:.3f} sens={summary[-1]['event_sensitivity_mean']:.3f}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
