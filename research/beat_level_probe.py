"""Probe: beat-level features (RR + QRS width) for short VT episodes."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import butter, filtfilt, find_peaks
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

from vt_holter.config import PipelineConfig
from vt_holter.ontology import Ontology
from vt_holter.training.calibration import choose_threshold

ROOT = Path(
    r"D:\ИТМО\Разработка нейросетевого алгоритма детекции и классификации нарушений ритма сердца"
    r"\ECG_detection\ECG_detection\data\raw"
)
MANIFEST = Path(__file__).resolve().parent / "unified_vt_corpus.jsonl"
SPLIT = Path(__file__).resolve().parent / "vt_dataset" / "split.csv"
OUT = Path(__file__).resolve().parent / "beat_level_probe"
SEGMENT_S = 3.0


def features(signal: np.ndarray, fs: float) -> np.ndarray:
    x = np.nan_to_num(np.asarray(signal, dtype=float))
    if x.ndim > 1:
        best, best_score = x[0], -np.inf
        for row in x:
            try:
                b, a = butter(3, [5 / (fs / 2), min(20, 0.45 * fs) / (fs / 2)], btype="band")
                filtered = filtfilt(b, a, row)
                score = float(np.std(filtered))
                if score > best_score:
                    best, best_score = filtered, score
            except Exception:
                continue
        x = best
    b, a = butter(3, [5 / (fs / 2), min(20, 0.45 * fs) / (fs / 2)], btype="band")
    x = filtfilt(b, a, x)
    peaks, _ = find_peaks(np.abs(x), distance=int(0.25 * fs), prominence=0.3 * np.nanstd(x))
    rr = np.diff(peaks) / fs
    widths = []
    for peak in peaks:
        height = abs(x[peak])
        if height < 1e-9:
            continue
        window = np.abs(x[max(0, peak - int(0.2 * fs)):min(len(x), peak + int(0.2 * fs))])
        indices = np.flatnonzero(window > 0.2 * height)
        widths.append(len(indices) / fs)
    return np.array([
        len(peaks), float(np.mean(rr)) if len(rr) else 0.0,
        float(np.std(rr)) if len(rr) else 0.0,
        float(np.std(rr) / np.mean(rr)) if len(rr) and np.mean(rr) > 0 else 0.0,
        float(np.mean(widths)) if widths else 0.0,
        float(np.std(widths)) if widths else 0.0,
        float(np.ptp(x)),
    ], dtype=float)


def segment_at(record, start_s: float):
    start, end = int(start_s * record.fs), int((start_s + SEGMENT_S) * record.fs)
    return record.p_signal[start:end].T


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = PipelineConfig.from_yaml()
    rows = [json.loads(line) for line in MANIFEST.read_text(encoding="utf-8").splitlines()]
    ontology = Ontology()
    with SPLIT.open(encoding="utf-8") as handle:
        splits = {row["record_id"]: row["split"] for row in csv.DictReader(handle)}
    vt_records = sorted({r["record_id"] for r in rows
                         if r["canonical_label"] == "VT" and r["annotation_level"] == "event"})
    X_train, y_train, X_val, y_val, X_test, y_test = [], [], [], [], [], []
    record_info = {}
    for record_id in vt_records:
        header = next(ROOT.glob(f"**/{record_id}.hea"), None)
        if header is None:
            continue
        base = header.with_suffix("")
        record = wfdb.rdrecord(str(base))
        ann = wfdb.rdann(str(base), "atr")
        samples = np.asarray(ann.sample, dtype=int)
        notes = list(ann.aux_note or [])
        positions = [i for i, n in enumerate(notes)
                     if ontology._normalise(str(n)) in ontology._tables["wfdb"]]
        intervals = []
        for order, index in enumerate(positions):
            label = ontology.canonical(str(notes[index]), "wfdb")
            start = float(samples[index]) / record.fs
            end = (float(samples[positions[order + 1]]) / record.fs
                   if order + 1 < len(positions) else record.sig_len / record.fs)
            intervals.append((start, end, label))
        record_info[record_id] = (intervals, record.sig_len / record.fs)
        split = splits.get(record_id, "test")
        for start, end, label in intervals:
            centre = (start + end) / 2
            if centre + SEGMENT_S / 2 > record.sig_len / record.fs:
                continue
            vector = features(segment_at(record, centre - SEGMENT_S / 2), record.fs)
            if split == "test":
                X_test.append(vector); y_test.append(1 if label == "VT" else 0)
            elif split == "val":
                X_val.append(vector); y_val.append(1 if label == "VT" else 0)
            else:
                X_train.append(vector); y_train.append(1 if label == "VT" else 0)

    model = XGBClassifier(n_estimators=200, max_depth=4, random_state=cfg.seed,
                          eval_metric="logloss", scale_pos_weight=3.0)
    model.fit(np.array(X_train), np.array(y_train))
    if X_val:
        val_probs = model.predict_proba(np.array(X_val))[:, 1]
        tau = choose_threshold(val_probs, np.array(y_val))
    else:
        tau = 0.5
    test_probs = model.predict_proba(np.array(X_test))[:, 1]
    print("train/val/test:", len(y_train), len(y_val), len(y_test), "tau:", round(tau, 3),
          "test AUPRC:", round(float(average_precision_score(y_test, test_probs)), 3))
    summary = []
    for record_id in vt_records:
        if splits.get(record_id) != "test":
            continue
        header = next(ROOT.glob(f"**/{record_id}.hea"), None)
        record = wfdb.rdrecord(str(header.with_suffix("")))
        intervals, duration = record_info[record_id]
        truth = [(a, b) for a, b, label in intervals if label == "VT"]
        hits = 0
        for start, end in truth:
            centre = (start + end) / 2
            if centre + SEGMENT_S / 2 > duration:
                continue
            prob = model.predict_proba(
                features(segment_at(record, centre - SEGMENT_S / 2), record.fs)[None, :]
            )[0, 1]
            hits += int(prob >= tau)
        summary.append({"record_id": record_id, "truth": len(truth), "hits": hits})
    print(json.dumps(summary, indent=2))
    (OUT / "probe.json").write_text(
        json.dumps({"tau": tau, "train": len(y_train), "val": len(y_val),
                    "test": len(y_test), "records": summary},
                   indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
