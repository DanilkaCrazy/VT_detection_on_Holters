"""Model wrapper that converts logits into calibrated-looking probabilities."""

from __future__ import annotations

import torch

from ..config import PipelineConfig


class VTDetector:
    def __init__(self, model, cfg: PipelineConfig, temperature: float = 1.0) -> None:
        self.model = model
        self.cfg = cfg
        self.temperature = float(temperature) if temperature > 0 else 1.0
        self.model.eval()

    @torch.no_grad()
    def predict(self, x, mask=None) -> torch.Tensor:
        import numpy as np

        if not torch.is_tensor(x):
            x = torch.as_tensor(np.asarray(x), dtype=torch.float32)
        if mask is not None and not torch.is_tensor(mask):
            mask = torch.as_tensor(np.asarray(mask), dtype=x.dtype, device=x.device)
        logits = self.model(x, mask)
        if logits.shape[-1] == 1:
            logits = logits.squeeze(-1)
        return torch.sigmoid(logits.float() / self.temperature)
