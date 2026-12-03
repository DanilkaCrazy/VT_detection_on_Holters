"""Detailed ECG-FM probe evaluation: event boundaries and onset-only matching."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
import wfdb

from vt_holter.config import PipelineConfig
from vt_holter.data.holter import read_holter
from vt_holter.detection.events import VTEvent, merge_events
from vt_holter.detection.window import sliding_windows
from vt_holter.pretrained.ecg_fm import ECG_FM_Encoder
from vt_holter.pretrained.probe import ECG_FM_Probe
from vt_holter.preprocessing.leads import LeadMapper
from vt_holter.preprocessing.unify import bandpass, resample_to

ROOT = Path(
    r"D:\ИТМО\Разработка нейросетевого алгоритма детекции и классификации нарушений ритма сердца"
    r"\ECG_detection\ECG_detection\data\raw"
)
BASE = Path(__file__).resolve().parent / "ecgfm_probe"
PROBE = None
CKPT = Path(__file__).resolve().parent / "pretrained" / "mimic_iv_ecg_physionet_pretrained.pt"
MANIFEST = Path(__file__).resolve().parent / "unified_vt_corpus.jsonl"
SPLIT = Path(__file__).resolve().parent / "vt_dataset" / "split.csv"


def onset_sensitivity(events, truth, tolerance):
    used = set()
    for event in events:
        for index, (start, _) in enumerate(truth):
            if index not in used and abs(event.start_time - start) <= tolerance:
                used.add(index)
                break
    return len(used) / len(truth) if truth else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tau", type=float, default=0.9)
    parser.add_argument("--min-consecutive", type=int, default=2)
    parser.add_argument("--tolerance", type=float, default=10.0)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--probe", default="research/ecgfm_probe")
    args = parser.parse_args()

    cfg = PipelineConfig.from_yaml().with_overrides(min_consecutive=args.min_consecutive)
    probe_dir = Path(args.probe)
    payload = torch.load(probe_dir / "probe.pt", map_location="cpu", weights_only=True)
    probe = ECG_FM_Probe(ECG_FM_Encoder.from_checkpoint(CKPT, pool=payload.get("pool", "mean")))
    if "encoder" in payload:
        probe.encoder.load_state_dict(payload["encoder"])
    probe.head.load_state_dict(payload["head"])
    temperature = args.temperature if args.temperature is not None else float(payload["temperature"])
    probe.eval()

    rows = [json.loads(line) for line in MANIFEST.read_text(encoding="utf-8").splitlines()]
    with SPLIT.open(encoding="utf-8") as handle:
        held_out = sorted({r["record_id"] for r in csv.DictReader(handle) if r["split"] == "test"})
    mapper = LeadMapper()
    out = []
    for record_id in held_out:
        header = next(ROOT.glob(f"**/{record_id}.hea"), None)
        if header is None:
            continue
        record = read_holter(header.with_suffix(""))
        windows = sliding_windows(int(record.duration_seconds * cfg.fs_target), cfg)
        probabilities = []
        centres = []
        for window in windows:
            start, end = int(window.start * record.fs), int(window.end * record.fs)
            sig = resample_to(record.signals[:, start:end], record.fs, cfg.fs_target)
            sig = bandpass(sig, cfg.fs_target, cfg.band_low, cfg.band_high)
            x = torch.as_tensor(mapper.place(sig, record.lead_names)[None, ...], dtype=torch.float32)
            with torch.no_grad():
                probabilities.append(float(torch.sigmoid(probe(x).squeeze(-1)[0] / temperature)))
                centres.append((window.start + window.end) / 2)
        events = merge_events(probabilities, windows, cfg.with_overrides(tau_on=args.tau),
                              record_id=record_id)
        truth = [(r["event_start"], r["event_end"]) for r in rows
                 if r["record_id"] == record_id and r["canonical_label"] == "VT"
                 and r["annotation_level"] == "event" and r["event_start"] is not None]
        covered = 0
        for start, end in truth:
            if any(p >= args.tau and start <= centre <= end
                   for centre, p in zip(centres, probabilities)):
                covered += 1
        out.append({
            "record_id": record_id,
            "truth": [[round(a, 1), round(b, 1)] for a, b in truth],
            "events": [[round(e.start_time, 1), round(e.end_time, 1)] for e in events],
            "sensitivity_onset_only": onset_sensitivity(events, truth, args.tolerance),
            "episodes_with_approved_window": covered,
            "sensitivity_by_approved_windows": covered / len(truth) if truth else 0.0,
            "n_above_tau": sum(p >= args.tau for p in probabilities),
            "max_probability": round(max(probabilities), 3),
        })
    print(json.dumps({"tau": args.tau, "min_consecutive": args.min_consecutive,
                      "records": out}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
