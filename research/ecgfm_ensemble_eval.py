"""Ensemble of frozen and fine-tuned ECG-FM probes: max probability per window."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import torch
import wfdb

from vt_holter.config import PipelineConfig
from vt_holter.data.holter import read_holter
from vt_holter.detection.window import sliding_windows
from vt_holter.pretrained.ecg_fm import ECG_FM_Encoder
from vt_holter.pretrained.probe import ECG_FM_Probe
from vt_holter.preprocessing.leads import LeadMapper
from vt_holter.preprocessing.unify import bandpass, resample_to

ROOT = Path(
    r"D:\ИТМО\Разработка нейросетевого алгоритма детекции и классификации нарушений ритма сердца"
    r"\ECG_detection\ECG_detection\data\raw"
)
CKPT = Path(__file__).resolve().parent / "pretrained" / "mimic_iv_ecg_physionet_pretrained.pt"
MANIFEST = Path(__file__).resolve().parent / "unified_vt_corpus.jsonl"
SPLIT = Path(__file__).resolve().parent / "vt_dataset" / "split.csv"
PROBES = [Path(__file__).resolve().parent / "ecgfm_probe",
          Path(__file__).resolve().parent / "ecgfm_probe_ft"]
TEMPERATURES = [None, 0.222]


def build(probe_dir, temperature):
    payload = torch.load(probe_dir / "probe.pt", map_location="cpu", weights_only=True)
    encoder = ECG_FM_Encoder.from_checkpoint(CKPT, pool=payload.get("pool", "mean"))
    if "encoder" in payload:
        encoder.load_state_dict(payload["encoder"])
    model = ECG_FM_Probe(encoder)
    model.head.load_state_dict(payload["head"])
    model.eval()
    return model, temperature if temperature is not None else float(payload["temperature"])


def main() -> None:
    cfg = PipelineConfig.from_yaml()
    models = [build(path, temperature) for path, temperature in zip(PROBES, TEMPERATURES)]
    rows = [json.loads(line) for line in MANIFEST.read_text(encoding="utf-8").splitlines()]
    with SPLIT.open(encoding="utf-8") as handle:
        held_out = sorted({r["record_id"] for r in csv.DictReader(handle) if r["split"] == "test"})
    mapper = LeadMapper()
    results = []
    for record_id in held_out:
        header = next(ROOT.glob(f"**/{record_id}.hea"), None)
        if header is None:
            continue
        record = read_holter(header.with_suffix(""))
        windows = sliding_windows(int(record.duration_seconds * cfg.fs_target), cfg)
        probabilities = []
        for window in windows:
            start, end = int(window.start * record.fs), int(window.end * record.fs)
            sig = resample_to(record.signals[:, start:end], record.fs, cfg.fs_target)
            sig = bandpass(sig, cfg.fs_target, cfg.band_low, cfg.band_high)
            x = torch.as_tensor(mapper.place(sig, record.lead_names)[None, ...], dtype=torch.float32)
            values = []
            with torch.no_grad():
                for model, temperature in models:
                    values.append(float(torch.sigmoid(model(x).squeeze(-1)[0] / temperature)))
            probabilities.append(max(values))
        truth = [(r["event_start"], r["event_end"]) for r in rows
                 if r["record_id"] == record_id and r["canonical_label"] == "VT"
                 and r["annotation_level"] == "event" and r["event_start"] is not None]
        centres = [(w.start + w.end) / 2 for w in windows]
        covered = sum(any(p >= 0.9 and a <= c <= b for c, p in zip(centres, probabilities))
                      for a, b in truth)
        results.append({"record_id": record_id, "truth": len(truth),
                        "covered": covered,
                        "coverage": covered / len(truth) if truth else 0.0,
                        "max_probability": round(max(probabilities), 3),
                        "n_above_tau": sum(p >= 0.9 for p in probabilities)})
    print(json.dumps({"ensemble": "max(frozen, fine-tuned)", "tau": 0.9, "records": results},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
