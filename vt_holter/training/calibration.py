"""Probability calibration diagnostics and validation-only threshold selection."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.metrics import f1_score


def fit_temperature(logits, labels) -> float:
    """Fit a scalar temperature T minimising validation NLL: sigmoid(logit / T)."""

    values = np.asarray(logits, dtype=float).reshape(-1)
    truth = np.asarray(labels, dtype=int).reshape(-1)

    def nll(temperature: float) -> float:
        probabilities = np.clip(expit(values / temperature), 1e-9, 1 - 1e-9)
        return float(-np.mean(truth * np.log(probabilities)
                              + (1 - truth) * np.log(1 - probabilities)))

    result = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
    return float(result.x)


def expected_calibration_error(probabilities, labels, n_bins: int = 10) -> float:
    """Equal-width-bin ECE; returns 0 for a perfectly calibrated sample."""

    probs = np.asarray(probabilities, dtype=float)
    truth = np.asarray(labels, dtype=int)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    error = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        selected = (probs >= lower) & ((probs < upper) | (upper == 1.0))
        if not np.any(selected):
            continue
        confidence = float(np.mean(probs[selected]))
        accuracy = float(np.mean(truth[selected]))
        error += float(np.sum(selected)) / len(probs) * abs(confidence - accuracy)
    return float(error)


def choose_threshold(probabilities, labels, n_candidates: int = 99) -> float:
    """Pick the F1-optimal threshold on validation data (never on test)."""

    probs = np.asarray(probabilities, dtype=float)
    truth = np.asarray(labels, dtype=int)
    candidates = np.linspace(0.01, 0.99, n_candidates)
    scores = [f1_score(truth, probs >= threshold, zero_division=0) for threshold in candidates]
    return float(candidates[int(np.argmax(scores))])
