"""Interpretable tabular baseline on RR and morphology features."""

from __future__ import annotations

import numpy as np
from xgboost import XGBClassifier


class ClassicalVT:
    """Thin wrapper so the baseline shares the DL model interface."""

    def __init__(self, n_estimators: int = 100, max_depth: int = 3, seed: int = 42, **kwargs) -> None:
        self.model = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=seed,
            eval_metric="logloss",
            **kwargs,
        )

    def fit(self, X, y):
        y = np.asarray(y).astype(int)
        pos = int(np.sum(y == 1))
        neg = int(np.sum(y == 0))
        self.model.set_params(scale_pos_weight=neg / pos if pos else 1.0)
        self.model.fit(np.asarray(X, dtype=float), y)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(np.asarray(X, dtype=float))
