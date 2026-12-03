"""Build real result figures from the experiment artefacts (no decorative images)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_curve

ROOT = Path(__file__).resolve().parent
FIG = ROOT.parent / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def save(name: str) -> None:
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=150)
    plt.close()


def dataset_distribution() -> None:
    stats = json.loads((ROOT / "unified_vt_corpus.summary.json").read_text(encoding="utf-8"))
    labels = stats["by_label"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(list(labels.keys()), list(labels.values()), color="#4472C4")
    axes[0].set_yscale("log")
    axes[0].set_title("Unified corpus: labels (log scale)")
    axes[0].tick_params(axis="x", rotation=50)
    sources = stats["VT_by_dataset"]
    axes[1].bar(list(sources.keys()), list(sources.values()), color="#C00000")
    axes[1].set_title("Verified VT annotations by source")
    for axis in axes:
        for container in axis.containers:
            axis.bar_label(container, fmt="%d", fontsize=8)
    save("dataset_distribution.png")


def window_size_comparison() -> None:
    data = json.loads((ROOT / "window_size_comparison" / "summary.json").read_text(encoding="utf-8"))
    windows = [row["window_s"] for row in data]
    auprc = [row["val_auprc"] for row in data]
    sens = [row["event_sensitivity_mean"] for row in data]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(windows, auprc, "o-", color="#4472C4")
    axes[0].set_title("Validation AUPRC vs window size")
    axes[0].set_ylabel("AUPRC")
    axes[1].bar([str(int(w)) + "s" for w in windows], sens, color="#C00000")
    axes[1].set_title("Event sensitivity vs window size")
    axes[1].set_ylabel("sensitivity")
    for axis in axes:
        axis.set_xlabel("window length")
        axis.grid(alpha=0.3)
    save("window_size_comparison.png")


def false_alarms_per_hour() -> None:
    paths = [
        ("ECG-FM 10s (frozen)", ROOT / "ecgfm_probe" / "report.json"),
        ("ECG-FM 10s (partial FT)", ROOT / "ecgfm_probe_ft" / "report.json"),
    ]
    fig, axes = plt.subplots(1, len(paths), figsize=(11, 4), squeeze=False)
    for index, (name, path) in enumerate(paths):
        report = json.loads(path.read_text(encoding="utf-8"))
        rows = report["held_out"]
        axes[0, index].bar([row["record_id"] for row in rows],
                           [row["fa_per_hour"] for row in rows], color="#ED7D31")
        axes[0, index].axhline(1.0, ls="--", color="grey")
        axes[0, index].set_title(f"{name}: FA/hour")
        axes[0, index].set_ylabel("false alarms per hour")
    save("false_alarms_per_hour.png")


def pr_and_calibration() -> None:
    """PR curve and reliability diagram from the trained 10-s CNN + validation split."""

    try:
        import csv

        import torch
        from scipy.special import expit

        from vt_holter.config import PipelineConfig
        from vt_holter.detection.detector import VTDetector
        from vt_holter.training.registry import load_model
    except ImportError:
        return
    cfg = PipelineConfig.from_yaml()
    dataset = ROOT / "vt_dataset"
    if not (dataset / "X.npy").exists():
        return
    X = np.load(dataset / "X.npy", mmap_mode="r")
    y = np.load(dataset / "y.npy")
    with (dataset / "split.csv").open(encoding="utf-8") as handle:
        val_indices = [int(r["index"]) for r in csv.DictReader(handle) if r["split"] == "val"]
    bundle = load_model(dataset / "vt_classifier.pt", cfg)
    detector = VTDetector(bundle.model, cfg, bundle.temperature)
    x = torch.as_tensor(np.asarray(X[val_indices]), dtype=torch.float32)
    probabilities = detector.predict(x, torch.ones(x.shape[0], cfg.n_slots)).numpy()
    truth = y[val_indices].astype(int)
    np.save(ROOT / "vt_dataset" / "val_probabilities.npy", probabilities)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    precision, recall, _ = precision_recall_curve(truth, probabilities)
    axes[0].plot(recall, precision, color="#4472C4")
    axes[0].axhline(truth.mean(), ls="--", color="grey", label="baseline")
    axes[0].set_xlabel("recall")
    axes[0].set_ylabel("precision")
    axes[0].set_title(f"PR curve (AUPRC={average_precision_score(truth, probabilities):.3f})")
    axes[0].legend()

    fpr, tpr, _ = roc_curve(truth, probabilities)
    axes[1].plot(fpr, tpr, color="#4472C4")
    axes[1].plot([0, 1], [0, 1], ls="--", color="grey")
    axes[1].set_xlabel("FPR")
    axes[1].set_ylabel("TPR")
    axes[1].set_title("ROC curve")

    bins = np.linspace(0, 1, 11)
    centres = (bins[:-1] + bins[1:]) / 2
    observed = []
    for lower, upper in zip(bins[:-1], bins[1:]):
        selected = (probabilities >= lower) & (probabilities < upper)
        observed.append(float(truth[selected].mean()) if selected.any() else np.nan)
    axes[2].plot([0, 1], [0, 1], ls="--", color="grey")
    axes[2].plot(centres, observed, "o-", color="#4472C4")
    axes[2].set_xlabel("predicted probability")
    axes[2].set_ylabel("observed frequency")
    axes[2].set_title("Reliability diagram")
    for axis in axes:
        axis.grid(alpha=0.3)
    save("precision_recall_curves.png")


def confusion_matrices() -> None:
    import csv

    from sklearn.metrics import confusion_matrix

    dataset = ROOT / "vt_dataset"
    y = np.load(dataset / "y.npy")
    with (dataset / "split.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    report = json.loads((dataset / "dataset_stats.json").read_text(encoding="utf-8"))
    probabilities_path = ROOT / "vt_dataset" / "val_probabilities.npy"
    if not probabilities_path.exists():
        return
    probabilities = np.load(probabilities_path)
    prediction = (probabilities >= report["tau_on_validation"]).astype(int)
    val_indices = [int(r["index"]) for r in rows if r["split"] == "val"]
    matrix = confusion_matrix(y[val_indices], prediction, labels=[0, 1])
    fig, axis = plt.subplots(figsize=(5, 4))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks([0, 1], ["NonVT", "VT"])
    axis.set_yticks([0, 1], ["NonVT", "VT"])
    axis.set_xlabel("predicted")
    axis.set_ylabel("true")
    axis.set_title(f"Confusion matrix at tau={report['tau_on_validation']:.2f}")
    for i in range(2):
        for j in range(2):
            axis.text(j, i, str(matrix[i, j]), ha="center", va="center",
                      color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    fig.colorbar(image)
    save("confusion_matrices.png")


def event_examples() -> None:
    """Timeline of detected vs reference intervals from the ECG-FM evaluation."""

    raw = (ROOT / "ecgfm_eval_detail.log").read_bytes()
    text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8", errors="replace")
    start = text.find('"tau"')
    start = text.rfind("{", 0, start)
    data = json.loads(text[start:text.rfind("}") + 1])
    fig, axes = plt.subplots(len(data["records"]), 1, figsize=(10, 1.3 * len(data["records"])),
                             sharex=False)
    for axis, row in zip(np.atleast_1d(axes), data["records"]):
        duration = max([end for _, end in row["truth"]] + [end for _, end in row["events"]] + [1])
        axis.set_xlim(0, duration)
        for index, (begin, end) in enumerate(row["truth"]):
            axis.barh(1, end - begin, left=begin, height=0.35, color="#70AD47", label="reference" if index == 0 else None)
        for index, (begin, end) in enumerate(row["events"]):
            axis.barh(0, end - begin, left=begin, height=0.35, color="#C00000", label="detected" if index == 0 else None)
        axis.set_yticks([0, 1], ["detected", "reference"])
        axis.set_title(row["record_id"])
        axis.grid(axis="x", alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right")
    save("event_detection_examples.png")


if __name__ == "__main__":
    dataset_distribution()
    window_size_comparison()
    false_alarms_per_hour()
    pr_and_calibration()
    confusion_matrices()
    event_examples()
    print("figures saved to", FIG)
