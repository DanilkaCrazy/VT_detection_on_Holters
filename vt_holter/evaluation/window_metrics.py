"""Window-level classification metrics with a per-class table."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def window_metrics(y_true, y_pred, y_prob=None) -> dict:
    """Return precision/recall/specificity/F1/AUROC/AUPRC and confusion matrix."""

    truth = np.asarray(y_true).astype(int)
    predicted = np.asarray(y_pred).astype(int)
    cm = confusion_matrix(truth, predicted, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    output = {
        "n": int(len(truth)),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": float(precision_score(truth, predicted, zero_division=0)),
        "recall": float(recall_score(truth, predicted, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(f1_score(truth, predicted, zero_division=0)),
        "accuracy": float(accuracy_score(truth, predicted)),
        "confusion_matrix": cm.tolist(),
    }
    if y_prob is not None:
        probability = np.asarray(y_prob, dtype=float)
        if probability.ndim == 2 and probability.shape[1] > 1:
            probability = probability[:, 1]
        output["auroc"] = float(roc_auc_score(truth, probability)) if len(set(truth)) > 1 else 0.0
        output["auprc"] = float(average_precision_score(truth, probability))
    return output
