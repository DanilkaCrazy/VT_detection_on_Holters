"""Compatibility alias: long-record scanning is orchestrated by ``pipeline.py``."""

from ..pipeline import run_pipeline

__all__ = ["run_pipeline"]
