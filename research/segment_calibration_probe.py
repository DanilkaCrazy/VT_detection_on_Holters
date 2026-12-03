"""Check whether tau>=0.9 is attainable for the 7x256 segment model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from sklearn.metrics import precision_score, recall_score

from vt_holter.config import PipelineConfig
from vt_holter.dataset_vt import collect_windows, record_split
from vt_holter.segment_vt import SegmentCNN, _segment_tensor, segment_config
from vt_holter.training.calibration import expected_calibration_error, fit_temperature

ROOT = Path(
    r"D:\ИТМО\Разработка нейросетевого алгоритма детекции и классификации нарушений ритма сердца"
    r"\ECG_detection\ECG_detection\data\raw"
)
MANIFEST = Path(__file__).resolve().parent / "unified_vt_corpus.jsonl"
WEIGHTS = Path(__file__).resolve().parent / "segment_vt" / "segment_classifier.pt"

cfg = segment_config(PipelineConfig.from_yaml())
windows = collect_windows(ROOT, MANIFEST, cfg)
groups = record_split(windows, cfg.seed)
model = SegmentCNN(n_leads=cfg.n_slots)
payload = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
model.load_state_dict(payload["state_dict"])
x_val, y_val = _segment_tensor(groups["val"])
with torch.no_grad():
    logits = model(x_val).squeeze(-1).numpy()
truth = y_val.numpy().reshape(-1).astype(int)
temperature = fit_temperature(logits, truth)
raw = expit(logits)
calibrated = expit(logits / temperature)
result = {
    "temperature": temperature,
    "raw_max": float(raw.max()),
    "calibrated_max": float(calibrated.max()),
    "raw_ece": expected_calibration_error(raw, truth),
    "calibrated_ece": expected_calibration_error(calibrated, truth),
    "thresholds": {},
}
for tau in (0.3, 0.5, 0.7, 0.8, 0.9):
    prediction = (calibrated >= tau).astype(int)
    result["thresholds"][str(tau)] = {
        "precision": float(precision_score(truth, prediction, zero_division=0)),
        "recall": float(recall_score(truth, prediction, zero_division=0)),
        "n_positive": int(prediction.sum()),
    }
print(json.dumps(result, indent=2))
