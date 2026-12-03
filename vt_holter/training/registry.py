"""Versioned model artefacts: weights plus config, data and ontology provenance."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass
class ModelBundle:
    model: torch.nn.Module
    config_hash: str
    dataset_version: str
    ontology_version: str
    model_version: str
    model_kwargs: dict | None = None
    temperature: float = 1.0


def save_bundle(bundle: ModelBundle, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": bundle.model.state_dict(),
            "config_hash": bundle.config_hash,
            "dataset_version": bundle.dataset_version,
            "ontology_version": bundle.ontology_version,
            "model_version": bundle.model_version,
            "model_kwargs": bundle.model_kwargs or {},
            "temperature": bundle.temperature,
        },
        destination,
    )
    return destination


def load_model(path: str | Path, cfg=None):
    """Load a bundle, rebuilding its architecture from saved kwargs."""

    from ..models import build_model

    if cfg is None:
        from ..config import PipelineConfig

        cfg = PipelineConfig()
    payload = torch.load(path, map_location="cpu", weights_only=True)
    kwargs = payload.get("model_kwargs", {}) or {}
    return load_bundle(path, build_model("resnet1d", cfg, **kwargs))


def load_bundle(path: str | Path, model: torch.nn.Module) -> ModelBundle:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["state_dict"])
    return ModelBundle(
        model=model,
        config_hash=payload["config_hash"],
        dataset_version=payload["dataset_version"],
        ontology_version=payload["ontology_version"],
        model_version=payload["model_version"],
        model_kwargs=payload.get("model_kwargs", {}),
        temperature=float(payload.get("temperature", 1.0)),
    )
