"""Typed configuration for the VT→Holter pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PACKAGE_ROOT / "vt_holter" / "configs" / "vt_holter.yaml"


@dataclass(frozen=True)
class PipelineConfig:
    """All pipeline constants in one immutable object.

    Values mirror the concept document: 10 s windows at 500 Hz, 50 % overlap,
    tau_on = 0.85 and at least three consecutive positive windows.
    """

    data_root: Path = field(default_factory=lambda: Path(os.environ.get("CARDIO_DATA_ROOT", "")))
    fs_target: int = 500
    window_s: float = 10.0
    stride_ratio: float = 0.5
    tau_on: float = 0.85
    tau_off: float = 0.60
    min_consecutive: int = 3
    max_gap_s: float = 3.0
    min_event_s: float = 15.0
    band_low: float = 0.5
    band_high: float = 40.0
    seed: int = 42
    ontology_version: str = "1.2"
    model_version: str = "vt_holter_v1"
    amplitude_mode: str = "grand"
    n_slots: int = 12

    @property
    def window_samples(self) -> int:
        return int(round(self.window_s * self.fs_target))

    @property
    def stride_samples(self) -> int:
        return int(round(self.window_samples * self.stride_ratio))

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "PipelineConfig":
        path = Path(path) if path else DEFAULT_CONFIG
        with open(path, encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        raw = dict(raw)
        if "data_root" in raw:
            raw["data_root"] = Path(raw["data_root"]).expanduser()
        elif os.environ.get("CARDIO_DATA_ROOT"):
            raw["data_root"] = Path(os.environ["CARDIO_DATA_ROOT"])
        else:
            raw["data_root"] = Path()
        known = {key: value for key, value in raw.items() if key in cls.__dataclass_fields__}
        return cls(**known)

    def with_overrides(self, **overrides) -> "PipelineConfig":
        return replace(self, **overrides)
