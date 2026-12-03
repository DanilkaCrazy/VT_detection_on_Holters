"""Transfer-learning scenarios A–E plus a scratch control."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..config import PipelineConfig

SCENARIOS = (
    "A_zero_shot", "B_frozen", "C_partial", "D_full", "E_uda", "scratch"
)


def pos_weight_ratio(y) -> float:
    """Negative/positive ratio for BCEWithLogitsLoss(pos_weight=...)."""

    labels = np.asarray(y).astype(int)
    positives = int(np.sum(labels == 1))
    negatives = int(np.sum(labels == 0))
    return float(negatives / positives) if positives else 1.0


def train_one_step(model, x, y, optimizer, cfg: PipelineConfig, labels=None) -> float:
    """One deterministic training step; returns the scalar loss."""

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight_ratio(labels if labels is not None else y)])
    )
    optimizer.zero_grad()
    logits = model(x)
    target = y.float()
    if logits.shape[-1] == 1:
        logits = logits.squeeze(-1)
        if target.ndim > 1 and target.shape[-1] == 1:
            target = target.squeeze(-1)
    loss = criterion(logits.float(), target)
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def adapt(model, scenario: str, cfg: PipelineConfig, n_blocks: int | None = None):
    """Return the model configured for one transfer scenario (no weight updates)."""

    if scenario not in SCENARIOS:
        raise KeyError(f"Unknown scenario {scenario}; expected one of {SCENARIOS}")
    if scenario == "A_zero_shot":
        return model
    if scenario == "B_frozen":
        model.freeze_encoder(True)
    elif scenario == "C_partial":
        total = n_blocks or len(getattr(model, "blocks", []))
        model.freeze_first_n(max(1, total // 2))
    elif scenario in {"D_full", "E_uda"}:
        model.freeze_encoder(False)
    elif scenario == "scratch":
        # A real negative-transfer control must discard pretrained weights.
        for module in model.modules():
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()
        model.freeze_encoder(False)
    return model
