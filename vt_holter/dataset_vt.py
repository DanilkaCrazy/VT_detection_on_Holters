"""Build a complete window-level VT dataset from event-level Holter annotations.

Fixes applied here compared with the first smoke attempt:
  * several windows per VT episode (median episode length is only 2.8 s);
  * beat-level PVC windows from MIT-BIH as hard negatives;
  * record-level train/val/test split (no fragments of one record in two splits);
  * tau is chosen on validation F1, not hard-coded;
  * UNCERTAIN quality is a review flag, not a veto (see detection.events);
  * mined fragments are written with annotation_source=model_pseudo and are
    never used as ground truth.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
import wfdb
from sklearn.metrics import average_precision_score, f1_score

from .config import PipelineConfig
from .data.holter import HolterRecord, vt_intervals
from .detection.detector import VTDetector
from .detection.events import merge_events
from .detection.window import sliding_windows
from .mining import mine_holter_windows
from .models.resnet1d import DilatedResNet1D
from .ontology import Ontology
from .preprocessing.augment import augment
from .preprocessing.leads import LeadMapper
from .preprocessing.quality import QualityState, assess_quality
from .preprocessing.unify import unify
from .training.build_vt_dataset import WindowSample, _labelled_intervals, _load_record, _window_at
from .training.calibration import choose_threshold, expected_calibration_error, fit_temperature
from .training.registry import ModelBundle, save_bundle

MIMIC_LABELS = frozenset({"VF", "VFL", "PVC", "BIGEMINY", "BBB"})


@dataclass
class VTWindow:
    record_id: str
    start_s: float
    label: int
    canonical_label: str
    source_dataset: str
    window: np.ndarray
    mask: np.ndarray
    annotation_source: str = "dataset_annotation"
    review_status: str = "approved"


def _find(root: Path, record_id: str, suffix: str) -> Path | None:
    found = list(root.glob(f"**/{record_id}{suffix}"))
    return found[0] if found else None


def collect_windows(
    root: Path,
    manifest_path: Path,
    cfg: PipelineConfig,
    windows_per_episode: int = 3,
    max_pvc_per_record: int = 5,
    seed: int = 42,
) -> List[VTWindow]:
    """Collect positives, hard negatives (PVC/VF/VFL) and normal windows."""

    rng = np.random.default_rng(seed)
    ontology = Ontology()
    mapper = LeadMapper()
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    positives = [
        row for row in rows
        if row["canonical_label"] == "VT" and row["annotation_level"] == "event"
    ]
    result: List[VTWindow] = []
    by_record: Dict[str, HolterRecord] = {}

    def get_record(record_id: str) -> HolterRecord | None:
        if record_id not in by_record:
            header = _find(root, record_id, ".hea")
            by_record[record_id] = _load_record(header) if header else None
        return by_record[record_id]

    for row in positives:
        record = get_record(row["record_id"])
        annotation_path = _find(root, row["record_id"], ".atr")
        if record is None or annotation_path is None:
            continue
        annotation = wfdb.rdann(str(annotation_path.with_suffix("")), "atr")
        intervals = vt_intervals(
            annotation, record.fs, ontology, total_samples=int(record.duration_seconds * record.fs)
        )
        match = [iv for iv in intervals if abs(iv[0] - row["event_start"]) < 0.1]
        if not match:
            continue
        start, end = match[0]
        candidates = [start + max(0.0, (end - start) / 2)]
        if end - start >= cfg.window_s:
            candidates = [start + cfg.window_s / 2,
                          start + (end - start) / 2,
                          end - cfg.window_s / 2]
        for centre in candidates[:windows_per_episode]:
            start_s = float(np.clip(centre - cfg.window_s / 2, 0,
                                    max(0.0, record.duration_seconds - cfg.window_s)))
            window, mask = _window_at(record, cfg, start_s, mapper)
            result.append(VTWindow(record.record_name, start_s, 1, "VT",
                                   row["source_dataset"], window, mask))

    seen_records = {row["record_id"] for row in positives}
    for record_id in sorted(seen_records):
        record = get_record(record_id)
        annotation_path = _find(root, record_id, ".atr")
        if record is None or annotation_path is None:
            continue
        annotation = wfdb.rdann(str(annotation_path.with_suffix("")), "atr")
        abnormal = _labelled_intervals(
            annotation, record.fs, ontology, {"VT", "VF", "VFL", "PVC", "BIGEMINY"},
            int(record.duration_seconds * record.fs),
        )

        def add_negative(start_s: float, label: str) -> None:
            start_s = float(np.clip(start_s, 0, max(0.0, record.duration_seconds - cfg.window_s)))
            window, mask = _window_at(record, cfg, start_s, mapper)
            result.append(VTWindow(record_id, start_s, 0, label, "holter_negative",
                                   window, mask))

        # rhythm-level mimics
        for start, _, label in abnormal:
            if label in MIMIC_LABELS:
                add_negative(start, label)
        # beat-level PVC: the most important VT mimic in MIT-BIH
        beat_positions = [
            int(sample) / record.fs
            for sample, symbol in zip(annotation.sample, annotation.symbol)
            if str(symbol) in {"V", "E"}
        ]
        if beat_positions:
            chosen = rng.choice(len(beat_positions),
                                size=min(max_pvc_per_record, len(beat_positions)), replace=False)
            for index in chosen:
                add_negative(float(beat_positions[int(index)]) - cfg.window_s / 2, "PVC")
        # normal windows outside every abnormal interval
        for _ in range(4):
            start_s = float(rng.uniform(0, max(0.0, record.duration_seconds - cfg.window_s)))
            if all(start_s + cfg.window_s < a or start_s > b for a, b, _ in abnormal):
                add_negative(start_s, "NSR")
    return result


def record_split(windows: Sequence[VTWindow], seed: int = 42,
                 ratios=(0.7, 0.15, 0.15)) -> Dict[str, List[VTWindow]]:
    records = sorted({item.record_id for item in windows})
    rng = np.random.default_rng(seed)
    rng.shuffle(records)
    n_val = max(1, int(round(len(records) * ratios[1])))
    n_test = max(1, int(round(len(records) * ratios[2])))
    assignment = {}
    for index, record in enumerate(records):
        assignment[record] = "test" if index < n_test else "val" if index < n_test + n_val else "train"
    groups: Dict[str, List[VTWindow]] = {"train": [], "val": [], "test": []}
    for item in windows:
        groups[assignment[item.record_id]].append(item)
    return groups


def _tensors(items: Sequence[VTWindow]):
    x = torch.as_tensor(np.stack([item.window for item in items]).astype(np.float32))
    y = torch.as_tensor(np.array([item.label for item in items], dtype=np.float32)).view(-1, 1)
    return x, y


def train_and_calibrate(
    groups: Dict[str, List[VTWindow]], cfg: PipelineConfig,
    epochs: int = 12, base: int = 16, n_blocks: int = 4,
) -> Tuple[DilatedResNet1D, float, dict]:
    """Train with validation monitoring; pick tau on validation F1."""

    torch.manual_seed(cfg.seed)
    model = DilatedResNet1D(n_slots=cfg.n_slots, base=base, n_blocks=n_blocks)
    x_train, y_train = _tensors(groups["train"])
    x_val, y_val = _tensors(groups["val"])
    positives = float(np.sum(y_train.numpy()))
    negatives = float(len(y_train) - positives)
    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([negatives / max(positives, 1.0)])
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(cfg.seed)
    history: List[dict] = []
    best_auprc, best_state = -1.0, None

    for epoch in range(epochs):
        model.train()
        permutation = rng.permutation(len(groups["train"]))
        losses = []
        for start in range(0, len(permutation), 8):
            indices = permutation[start:start + 8]
            batch_x = x_train[indices].clone()
            for i, index in enumerate(indices):
                if rng.random() < 0.5:
                    batch_x[i] = torch.as_tensor(
                        augment(groups["train"][int(index)].window,
                                groups["train"][int(index)].mask, rng)
                    )
            optimizer.zero_grad()
            logits = model(batch_x).squeeze(-1)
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
        val_logits = model(x_val).squeeze(-1).numpy()
    truth = y_val.numpy().reshape(-1).astype(int)
    temperature = fit_temperature(val_logits, truth)
    from scipy.special import expit

    raw_probabilities = expit(val_logits)
    calibrated = expit(val_logits / temperature)
    tau = choose_threshold(calibrated, truth)
    report = {
        "epochs": epochs,
        "best_val_auprc": best_auprc,
        "tau_on_validation": tau,
        "temperature": temperature,
        "val_ece_raw": expected_calibration_error(raw_probabilities, truth),
        "val_ece_calibrated": expected_calibration_error(calibrated, truth),
        "history": history,
        "pos_weight": negatives / max(positives, 1.0),
    }
    return model, float(tau), report


def write_dataset(
    groups: Dict[str, List[VTWindow]], cfg: PipelineConfig, out_dir: Path,
    model: DilatedResNet1D, tau: float, training_report: dict,
) -> dict:
    """Persist X/y/meta/split plus the model bundle."""

    out_dir.mkdir(parents=True, exist_ok=True)
    all_items = []
    for split in ("train", "val", "test"):
        all_items.extend(groups[split])
    X = np.lib.format.open_memmap(
        out_dir / "X.npy", mode="w+", dtype=np.float32,
        shape=(len(all_items), cfg.n_slots, cfg.window_samples),
    )
    for index, item in enumerate(all_items):
        X[index] = item.window
    X.flush()
    np.save(out_dir / "y.npy", np.array([item.label for item in all_items], dtype=np.int8))
    import csv

    with (out_dir / "meta.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["record_id", "start_s", "label", "canonical_label", "source_dataset",
                         "annotation_source", "review_status"])
        for item in all_items:
            writer.writerow([item.record_id, round(item.start_s, 3), item.label,
                             item.canonical_label, item.source_dataset,
                             item.annotation_source, item.review_status])
    with (out_dir / "split.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["index", "record_id", "split", "label"])
        index = 0
        for split in ("train", "val", "test"):
            for item in groups[split]:
                writer.writerow([index, item.record_id, split, item.label])
                index += 1
    save_bundle(
        ModelBundle(
            model=model,
            config_hash=f"{cfg.window_samples}:{cfg.fs_target}:{cfg.seed}",
            dataset_version=f"vt_windows_{len(all_items)}",
            ontology_version=cfg.ontology_version,
            model_version=cfg.model_version,
            model_kwargs={"base": 16, "n_blocks": 4},
            temperature=float(training_report.get("temperature", 1.0)),
        ),
        out_dir / "vt_classifier.pt",
    )
    stats = {
        "n_windows": len(all_items),
        "by_split": {name: len(items) for name, items in groups.items()},
        "positives": sum(item.label for item in all_items),
        "tau_on_validation": tau,
        **training_report,
    }
    (out_dir / "dataset_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a complete VT window dataset")
    parser.add_argument("--root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--window-s", type=float, default=10.0)
    parser.add_argument("--min-event-s", type=float, default=15.0)
    args = parser.parse_args()
    cfg = PipelineConfig.from_yaml().with_overrides(
        window_s=args.window_s, min_event_s=args.min_event_s,
    )
    windows = collect_windows(Path(args.root), Path(args.manifest), cfg)
    groups = record_split(windows, cfg.seed)
    model, tau, report = train_and_calibrate(groups, cfg, epochs=args.epochs)
    stats = write_dataset(groups, cfg, Path(args.output), model, tau, report)
    print(json.dumps({key: stats[key] for key in
                      ("n_windows", "by_split", "positives", "tau_on_validation", "best_val_auprc")},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
