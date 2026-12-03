"""Frequency, amplitude and lead unification to a single 12×5000 input."""

from __future__ import annotations

from math import gcd

import numpy as np
from scipy.signal import butter, filtfilt, resample_poly

from ..config import PipelineConfig
from ..data.holter import HolterRecord
from .leads import LeadMapper


def resample_to(signal: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    """Antialiased rational resampling along the last axis."""

    ratio = gcd(int(round(fs_in)), int(round(fs_out)))
    up, down = int(round(fs_out)) // ratio, int(round(fs_in)) // ratio
    if up == 1 and down == 1:
        return np.asarray(signal, dtype=float).copy()
    return resample_poly(np.asarray(signal, dtype=float), up, down, axis=-1)


def bandpass(signal: np.ndarray, fs: float, low: float = 0.5, high: float = 40.0, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth bandpass; safe when the requested band is wide."""

    nyquist = 0.5 * float(fs)
    high = min(float(high), 0.99 * nyquist)
    b, a = butter(order, [low / nyquist, high / nyquist], btype="band")
    return filtfilt(b, a, np.asarray(signal, dtype=float), axis=-1)


def _fit_length(signal: np.ndarray, target: int) -> np.ndarray:
    current = signal.shape[-1]
    if current == target:
        return signal
    if current > target:
        return signal[..., :target]
    pad = np.zeros(signal.shape[:-1] + (target - current), dtype=float)
    return np.concatenate([signal, pad], axis=-1)


def unify(
    record: HolterRecord,
    cfg: PipelineConfig,
    amplitude_mode: str = "grand",
    grand_mean: float = 0.0,
    grand_std: float = 1.0,
    mapper: LeadMapper | None = None,
) -> np.ndarray:
    """Convert a possibly short/low-rate Holter record into a 12-slot window."""

    mapper = mapper or LeadMapper()
    resampled = resample_to(record.signals, record.fs, cfg.fs_target)
    resampled = _fit_length(resampled, cfg.window_samples)
    filtered = bandpass(resampled, cfg.fs_target, cfg.band_low, cfg.band_high)
    placed = mapper.place(filtered, record.lead_names)
    mask = mapper.mask(record.lead_names)
    if amplitude_mode == "zscore":
        for row in np.flatnonzero(mask):
            scale = np.nanstd(placed[row])
            placed[row] = (placed[row] - np.nanmean(placed[row])) / (scale if scale > 1e-9 else 1.0)
    else:
        for row in np.flatnonzero(mask):
            placed[row] = (placed[row] - grand_mean) / (grand_std if grand_std > 1e-9 else 1.0)
    placed[mask == 0] = 0.0
    return placed
