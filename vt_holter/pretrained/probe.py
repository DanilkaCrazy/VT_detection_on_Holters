"""ECG-FM frozen encoder + linear probe for VT detection."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import wfdb
from scipy.special import expit
from sklearn.metrics import average_precision_score

from ..config import PipelineConfig
from ..data.holter import read_holter
from ..detection.events import merge_events
from ..detection.window import sliding_windows
from ..evaluation.event_metrics import event_metrics
from ..preprocessing.leads import LeadMapper
from ..preprocessing.unify import bandpass, resample_to
from ..training.calibration import expected_calibration_error, fit_temperature
from .ecg_fm import ECG_FM_Encoder

ROOT = Path(
    r"D:\ИТМО\Разработка нейросетевого алгоритма детекции и классификации нарушений ритма сердца"
    r"\ECG_detection\ECG_detection\data\raw"
)
CKPT = Path(__file__).resolve().parents[2] / "research" / "pretrained" / "mimic_iv_ecg_physionet_pretrained.pt"


class ECG_FM_Probe(nn.Module):
    def __init__(self, encoder: ECG_FM_Encoder, freeze: bool = True) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.out_dim, 1)
        if freeze:
            for parameter in self.encoder.parameters():
                parameter.requires_grad = False

    def encoder_embedding(self, x: torch.Tensor) -> torch.Tensor:
        half = x.size(-1) // 2
        first = self.encoder(x[..., :half])
        second = self.encoder(x[..., half:2 * half])
        return (first + second) / 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder_embedding(x))


def load_dataset(path: Path, cfg: PipelineConfig):
    X = np.load(path / "X.npy", mmap_mode="r")
    y = np.load(path / "y.npy")
    with (path / "split.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    indices = {name: np.array([int(r["index"]) for r in rows if r["split"] == name])
               for name in ("train", "val", "test")}
    records = {int(r["index"]): r["record_id"] for r in rows}
    return X, y, indices, records


def _embed_all(model: ECG_FM_Probe, X, indices):
    model.eval()
    embeddings = {}
    with torch.no_grad():
        for name, batch in indices.items():
            chunks = []
            for start in range(0, len(batch), 8):
                x = torch.as_tensor(np.asarray(X[batch[start:start + 8]]), dtype=torch.float32)
                chunks.append(model.encoder_embedding(x).detach())
            embeddings[name] = torch.cat(chunks, dim=0) if chunks else torch.empty((0, model.head.in_features))
    return embeddings


def train_probe(model: ECG_FM_Probe, X, y, indices, cfg, epochs=20, fine_tune=False):
    if fine_tune:
        embeddings = None
        parameters = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(parameters, lr=1e-5)
    else:
        embeddings = _embed_all(model, X, indices)
        optimizer = torch.optim.Adam(model.head.parameters(), lr=1e-3)
    positives = float(np.sum(y[indices["train"]] == 1))
    negatives = float(len(indices["train"]) - positives)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([negatives / max(positives, 1)]))
    history = []
    rng = np.random.default_rng(cfg.seed)
    train_embeddings = embeddings["train"] if embeddings is not None else None
    train_targets = torch.as_tensor(y[indices["train"]], dtype=torch.float32)

    def val_logits():
        model.eval()
        with torch.no_grad():
            if embeddings is not None:
                return model.head(embeddings["val"]).squeeze(-1).numpy()
            chunks = []
            for start in range(0, len(indices["val"]), 8):
                batch = indices["val"][start:start + 8]
                x = torch.as_tensor(np.asarray(X[batch]), dtype=torch.float32)
                chunks.append(model(x).squeeze(-1).detach().numpy())
            return np.concatenate(chunks)

    for epoch in range(epochs):
        model.train()
        permutation = rng.permutation(len(indices["train"]))
        losses = []
        batch_size = 8 if fine_tune else 32
        for start in range(0, len(permutation), batch_size):
            batch = permutation[start:start + batch_size]
            if embeddings is not None:
                logits = model.head(train_embeddings[batch]).squeeze(-1)
            else:
                x = torch.as_tensor(np.asarray(X[batch]), dtype=torch.float32)
                logits = model(x).squeeze(-1)
            loss = criterion(logits, train_targets[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        logits_val = val_logits()
        truth = y[indices["val"]].astype(int)
        auprc = float(average_precision_score(truth, logits_val))
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)), "val_auprc": auprc})
    val_logits_final = val_logits()
    truth = y[indices["val"]].astype(int)
    temperature = fit_temperature(val_logits_final, truth)
    calibrated = expit(val_logits_final / temperature)
    return temperature, {
        "history": history,
        "temperature": temperature,
        "val_auprc": float(average_precision_score(truth, val_logits_final)),
        "val_ece_raw": expected_calibration_error(expit(val_logits_final), truth),
        "val_ece_calibrated": expected_calibration_error(calibrated, truth),
        "precision_at_0.9": float(np.mean(truth[calibrated >= 0.9] == 1)) if np.any(calibrated >= 0.9) else 0.0,
        "recall_at_0.9": float(np.mean(calibrated[truth == 1] >= 0.9)),
        "max_val_probability": float(calibrated.max()),
    }


@torch.no_grad()
def mine_record(model: ECG_FM_Probe, record_path, cfg, tau, temperature):
    record = read_holter(record_path)
    mapper = LeadMapper()
    windows = sliding_windows(int(record.duration_seconds * cfg.fs_target), cfg)
    probabilities = []
    for window in windows:
        start, end = int(window.start * record.fs), int(window.end * record.fs)
        sig = resample_to(record.signals[:, start:end], record.fs, cfg.fs_target)
        sig = bandpass(sig, cfg.fs_target, cfg.band_low, cfg.band_high)
        x = torch.as_tensor(mapper.place(sig, record.lead_names)[None, ...], dtype=torch.float32)
        probabilities.append(float(torch.sigmoid(model(x).squeeze(-1)[0] / temperature)))
    events = merge_events(probabilities, windows, cfg.with_overrides(tau_on=tau),
                          record_id=record.record_name)
    return events, {
        "n_windows": len(windows),
        "mean_probability": float(np.mean(probabilities)) if probabilities else 0.0,
        "max_probability": float(np.max(probabilities)) if probabilities else 0.0,
        "n_above_tau": int(sum(p >= tau for p in probabilities)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="research/vt_dataset")
    parser.add_argument("--output", default="research/ecgfm_probe")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--tau", type=float, default=0.9)
    parser.add_argument("--pool", choices=["mean", "concat"], default="mean")
    parser.add_argument("--fine-tune-blocks", type=int, default=0,
                        help="number of last transformer blocks to unfreeze")
    args = parser.parse_args()

    cfg = PipelineConfig.from_yaml()
    dataset = Path(args.dataset)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    encoder = ECG_FM_Encoder.from_checkpoint(CKPT, pool=args.pool)
    model = ECG_FM_Probe(encoder)
    if args.fine_tune_blocks > 0:
        for block in encoder.encoder_layers[-args.fine_tune_blocks:]:
            for parameter in block.parameters():
                parameter.requires_grad = True
    X, y, indices, records = load_dataset(dataset, cfg)
    temperature, report = train_probe(model, X, y, indices, cfg, epochs=args.epochs,
                                      fine_tune=args.fine_tune_blocks > 0)
    payload = {"head": model.head.state_dict(), "temperature": temperature,
               "pool": args.pool, "fine_tune_blocks": args.fine_tune_blocks}
    if args.fine_tune_blocks > 0:
        payload["encoder"] = model.encoder.state_dict()
    torch.save(payload, output / "probe.pt")

    held_out = sorted({records[i] for i in indices["test"]})
    manifest = Path(__file__).resolve().parents[2] / "research" / "unified_vt_corpus.jsonl"
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    evaluation = []
    for record_id in held_out:
        header = next(ROOT.glob(f"**/{record_id}.hea"), None)
        if header is None:
            continue
        events, mining = mine_record(model, header.with_suffix(""), cfg, args.tau, temperature)
        truth = [(r["event_start"], r["event_end"]) for r in rows
                 if r["record_id"] == record_id and r["canonical_label"] == "VT"
                 and r["annotation_level"] == "event" and r["event_start"] is not None]
        raw = wfdb.rdheader(str(header.with_suffix("")))
        metrics = event_metrics(events, truth, raw.sig_len / raw.fs / 3600.0, tolerance_s=cfg.window_s)
        evaluation.append({"record_id": record_id, "truth": len(truth), "n_events": len(events),
                           "sensitivity": metrics["event_sensitivity"],
                           "fa_per_hour": metrics["false_alarms_per_hour"], **mining})
    report["held_out"] = evaluation
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                        encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("val_auprc", "val_ece_raw", "val_ece_calibrated",
                                             "precision_at_0.9", "recall_at_0.9",
                                             "max_val_probability")}, indent=2))
    print(json.dumps(evaluation, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
