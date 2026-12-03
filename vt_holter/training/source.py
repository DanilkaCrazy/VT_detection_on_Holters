"""Initial VT classifier training on short, labelled clinical ECG windows."""

from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

import torch

from ..config import PipelineConfig
from .transfer import train_one_step


def train_source(
    model,
    batches: Iterable[Tuple[torch.Tensor, torch.Tensor]],
    cfg: PipelineConfig,
    epochs: int = 1,
    learning_rate: float = 1e-4,
) -> List[float]:
    """Train the source model; returns one loss value per completed batch."""

    torch.manual_seed(cfg.seed)
    optimizer = torch.optim.Adam(
        filter(lambda parameter: parameter.requires_grad, model.parameters()), lr=learning_rate
    )
    history: List[float] = []
    for _ in range(epochs):
        for x, y in batches:
            history.append(train_one_step(model, x, y, optimizer, cfg))
    return history
