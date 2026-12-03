"""VT classifier following the 7x256 @ 200 Hz protocol from the literature.

A continuous recording is split into 10-second windows, each truncated to
7 segments of 256 samples (8.96 s at 200 Hz), band-pass filtered 0.5-40 Hz
(Butterworth order 4), and classified by a per-segment CNN with aggregation.
The decision threshold is fixed at tau >= 0.9 as requested.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn as nn
import wfdb
from scipy.special import expit
from sklearn.metrics import average_precision_score

from .config import PipelineConfig
from .data.holter import HolterRecord, read_holter, vt_intervals
from .dataset_vt import VTWindow, collect_windows, record_split
from .detection.events import VTEvent, merge_events
from .detection.window import sliding_windows
from .evaluation.event_metrics import event_metrics
from .preprocessing.leads import LeadMapper
from .preprocessing.unify import bandpass, resample_to
from .training.calibration import expected_calibration_error, fit_temperature
from .training.registry import ModelBundle, save_bundle

N_SEGMENTS = 7
SEGMENT_SAMPLES = 256
SEGMENT_FS = 200


def segment_config(cfg: PipelineConfig | None = None) -> PipelineConfig:
    """Configuration for the 7x256 protocol (8.96 s at 200 Hz)."""

    cfg = cfg or PipelineConfig.from_yaml()
    return cfg.with_overrides(
        fs_target=SEGMENT_FS,
        window_s=N_SEGMENTS * SEGMENT_SAMPLES / SEGMENT_FS,
        band_low=0.5,
        band_high=40.0,
        min_event_s=8.96,
        min_consecutive=2,
    )


def to_segments(window: np.ndarray, cfg: PipelineConfig | None = None) -> np.ndarray:
    """Reshape a unified (leads x samples) window into (7, leads, 256)."""

    cfg = cfg or segment_config()
    expected = N_SEGMENTS * SEGMENT_SAMPLES
    x = np.asarray(window, dtype=float)
    if x.shape[-1] < expected:
        pad = np.zeros(x.shape[:-1] + (expected - x.shape[-1]), dtype=float)
        x = np.concatenate([x, pad], axis=-1)
    x = x[..., :expected]
    return x.reshape(x.shape[0], N_SEGMENTS, SEGMENT_SAMPLES).transpose(1, 0, 2)


class SegmentCNN(nn.Module):
    """Per-segment CNN + mean aggregation over the 7 segments."""

    def __init__(self, n_leads: int = 12, base: int = 16) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(n_leads, base, 5, padding=2), nn.BatchNorm1d(base), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(base, base, 5, padding=2), nn.BatchNorm1d(base), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Linear(base, 1)

    def forward(self, x, mask=None):
        # x: (batch, 7, leads, 256)
        batch, segments, leads, samples = x.shape
        flat = x.reshape(batch * segments, leads, samples)
        if mask is not None:
            flat = flat * mask.reshape(-1, leads, 1).repeat_interleave(segments, dim=0)
        embedding = self.encoder(flat).reshape(batch, segments, -1)
        aggregated = embedding.mean(dim=1)
        return self.head(aggregated)


def _segment_tensor(items: Sequence[VTWindow]) -> tuple[torch.Tensor, torch.Tensor]:
    x = np.stack([to_segments(item.window) for item in items]).astype(np.float32)
    y = np.array([item.label for item in items], dtype=np.float32).reshape(-1, 1)
    return torch.as_tensor(x), torch.as_tensor(y)


def train_segment_model(
    groups: Dict[str, List[VTWindow]], cfg: PipelineConfig, epochs: int = 12,
    tau: float = 0.9,
) -> tuple[SegmentCNN, dict]:
    """Train with validation monitoring and evaluate at the fixed tau."""

    torch.manual_seed(cfg.seed)
    model = SegmentCNN(n_leads=cfg.n_slots)
    x_train, y_train = _segment_tensor(groups["train"])
    x_val, y_val = _segment_tensor(groups["val"])
    positives = float(np.sum(y_train.numpy()))
    negatives = float(len(y_train) - positives)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([negatives / max(positives, 1.0)]))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(cfg.seed)
    history = []
    best_auprc, best_state = -1.0, None
    for epoch in range(epochs):
        model.train()
        permutation = rng.permutation(len(groups["train"]))
        losses = []
        for start in range(0, len(permutation), 8):
            indices = permutation[start:start + 8]
            optimizer.zero_grad()
            logits = model(x_train[indices]).squeeze(-1)
            loss = criterion(logits, y_train[indices].view(-1))
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            probabilities = torch.sigmoid(model(x_val).squeeze(-1)).numpy()
        truth = y_val.numpy().reshape(-1).astype(int)
        auprc = float(average_precision_score(truth, probabilities)) if len(set(truth)) > 1 else 0.0
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)), "val_auprc": auprc})
        if auprc > best_auprc:
            best_auprc = auprc
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_probabilities = torch.sigmoid(model(x_val).squeeze(-1)).numpy()
    truth = y_val.numpy().reshape(-1).astype(int)
    with torch.no_grad():
        val_logits = model(x_val).squeeze(-1).numpy()
    temperature = fit_temperature(val_logits, truth)
    calibrated = expit(val_logits / temperature)
    report = {
        "epochs": epochs,
        "tau": tau,
        "temperature": temperature,
        "val_auprc": best_auprc,
        "val_ece_raw": expected_calibration_error(val_probabilities, truth),
        "val_ece_calibrated": expected_calibration_error(calibrated, truth),
        "val_precision_at_tau": float(np.mean(truth[calibrated >= tau] == 1))
        if np.any(calibrated >= tau) else 0.0,
        "val_recall_at_tau": float(np.mean(calibrated[truth == 1] >= tau)),
        "history": history,
    }
    return model, report


@torch.no_grad()
def predict_segments(model: SegmentCNN, x: np.ndarray, mask: np.ndarray,
                     temperature: float = 1.0) -> float:
    model.eval()
    tensor = torch.as_tensor(to_segments(x)[None, ...], dtype=torch.float32)
    mask_tensor = torch.as_tensor(mask[None, ...], dtype=torch.float32)
    logit = model(tensor, mask_tensor)[0, 0]
    return float(torch.sigmoid(logit / max(float(temperature), 1e-6)))


def mine_segments(
    record_path: str | Path, model: SegmentCNN, cfg: PipelineConfig, tau: float = 0.9,
    temperature: float = 1.0,
) -> tuple[list[VTEvent], dict]:
    """Scan a long record with 8.96-s windows at 200 Hz."""

    cfg = cfg.with_overrides(tau_on=tau)
    record = read_holter(record_path)
    mapper = LeadMapper()
    mask = mapper.mask(record.lead_names)
    n_samples = int(record.duration_seconds * cfg.fs_target)
    windows = sliding_windows(n_samples, cfg)
    probabilities, states = [], []
    for window in windows:
        start = int(window.start * record.fs)
        end = int(window.end * record.fs)
        segment = HolterRecord(
            record_name=record.record_name, patient_id=record.patient_id,
            signals=record.signals[:, start:end], fs=record.fs,
            lead_names=record.lead_names, duration_seconds=(end - start) / record.fs,
        )
        unified = resample_to(segment.signals, segment.fs, cfg.fs_target)
        unified = bandpass(unified, cfg.fs_target, cfg.band_low, cfg.band_high)
        placed = mapper.place(unified, record.lead_names)
        probability = predict_segments(model, placed, mask, temperature)
        probabilities.append(probability)
        states.append(None)
    events = merge_events(probabilities, windows, cfg, record_id=record.record_name)
    report = {
        "n_windows": len(windows),
        "mean_probability": float(np.mean(probabilities)) if probabilities else 0.0,
        "max_probability": float(np.max(probabilities)) if probabilities else 0.0,
        "n_above_tau": int(sum(p >= tau for p in probabilities)),
    }
    return events, report


def main() -> None:
    parser = argparse.ArgumentParser(description="7x256 @200Hz VT classifier")
    parser.add_argument("--root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--tau", type=float, default=0.9)
    parser.add_argument("--temperature", type=float, default=None,
                        help="override calibrated temperature")
    parser.add_argument("--split-csv", default=None, help="split.csv for held-out evaluation")
    args = parser.parse_args()

    cfg = segment_config()
    manifest = Path(args.manifest)
    root = Path(args.root)
    output = Path(args.output)
    windows = collect_windows(root, manifest, cfg)
    groups = record_split(windows, cfg.seed)
    model, report = train_segment_model(groups, cfg, epochs=args.epochs, tau=args.tau)
    output.mkdir(parents=True, exist_ok=True)
    save_bundle(
        ModelBundle(model=model, config_hash="7x256@200", dataset_version="vt_segments",
                    ontology_version=cfg.ontology_version, model_version=cfg.model_version,
                    model_kwargs={"n_leads": cfg.n_slots},
                    temperature=float(report["temperature"])),
        output / "segment_classifier.pt",
    )
    (output / "training_report.json").write_text(
        json.dumps({**report, "n_windows": len(windows)}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if args.split_csv:
        rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
        with Path(args.split_csv).open(encoding="utf-8") as handle:
            held_out = sorted({r["record_id"] for r in csv.DictReader(handle)
                               if r["split"] == "test"})
        evaluation = []
        for record_id in held_out:
            header = next(root.glob(f"**/{record_id}.hea"), None)
            if header is None:
                continue
            temperature = args.temperature
            if temperature is None:
                payload = torch.load(output / "segment_classifier.pt", map_location="cpu",
                                     weights_only=True)
                temperature = float(payload.get("temperature", 1.0))
            events, mining = mine_segments(header.with_suffix(""), model, cfg, tau=args.tau,
                                           temperature=temperature)
            truth = [(r["event_start"], r["event_end"]) for r in rows
                     if r["record_id"] == record_id and r["canonical_label"] == "VT"
                     and r["annotation_level"] == "event" and r["event_start"] is not None]
            raw = wfdb.rdheader(str(header.with_suffix("")))
            metrics = event_metrics(events, truth, raw.sig_len / raw.fs / 3600.0,
                                    tolerance_s=cfg.window_s)
            evaluation.append({"record_id": record_id,
                               "truth_events": len(truth),
                               "n_events": len(events),
                               "event_sensitivity": metrics["event_sensitivity"],
                               "false_alarms_per_hour": metrics["false_alarms_per_hour"],
                               **mining})
        (output / "heldout_evaluation.json").write_text(
            json.dumps(evaluation, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({"tau": args.tau, "records": evaluation}, indent=2, ensure_ascii=False))
    print(json.dumps({"tau": args.tau, "val_auprc": report["val_auprc"],
                      "val_precision_at_tau": report["val_precision_at_tau"],
                      "val_recall_at_tau": report["val_recall_at_tau"],
                      "n_windows": len(windows)}, indent=2))


if __name__ == "__main__":
    main()
