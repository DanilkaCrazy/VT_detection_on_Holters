"""Domain-shift augmentations for Holter recording conditions."""

from __future__ import annotations

import numpy as np


def augment(
    window: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator | None = None,
    warp_prob: float = 0.25,
) -> np.ndarray:
    """Apply mild, physiology-preserving augmentations to a 12-slot window.

    Includes time warping, random lead masking, positive channel scaling and
    Gaussian/EMG noise. Signal inversion is deliberately excluded: it changes
    QRS polarity and would create impossible ECG morphology.
    """

    rng = rng or np.random.default_rng()
    x = np.array(window, dtype=float, copy=True)
    n_samples = x.shape[-1]

    if rng.random() < warp_prob:
        stretched = int(round(n_samples * rng.uniform(0.96, 1.04)))
        warped = np.zeros_like(x)
        for row in range(x.shape[0]):
            warped[row] = np.interp(
                np.linspace(0, n_samples - 1, n_samples),
                np.linspace(0, n_samples - 1, stretched),
                np.resize(x[row], stretched),
            )
        x = warped

    for row in np.flatnonzero(mask):
        if rng.random() < 0.4:
            start = int(rng.integers(0, max(1, n_samples // 2)))
            length = int(rng.integers(n_samples // 5, n_samples // 2))
            x[row, start:start + length] = 0.0
        scale = float(rng.uniform(0.66, 1.5))
        x[row] *= scale
        std = float(np.nanstd(x[row]))
        std = std if std > 1e-9 else 1.0
        x[row] += rng.normal(0.0, 0.01 * std, n_samples)
        if rng.random() < 0.3:
            x[row] += rng.normal(0.0, 0.01 * std, n_samples)
    return x
