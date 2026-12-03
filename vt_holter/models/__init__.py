"""Model factory for the VT→Holter benchmark."""

from __future__ import annotations

from ..config import PipelineConfig


def build_model(kind: str, cfg: PipelineConfig, **kwargs):
    """Create a model by name without importing optional backends eagerly."""

    if kind == "xgboost":
        from .classical import ClassicalVT

        return ClassicalVT(**kwargs)
    if kind in {"resnet1d", "dilated_resnet"}:
        from .resnet1d import DilatedResNet1D

        return DilatedResNet1D(n_slots=cfg.n_slots, **kwargs)
    if kind == "cnn_lstm":
        from .cnn_lstm import CNNLSTM1D

        return CNNLSTM1D(n_slots=cfg.n_slots, **kwargs)
    raise KeyError(f"Unknown model kind: {kind}")
