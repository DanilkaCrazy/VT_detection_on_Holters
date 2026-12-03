"""JSON report writer for window and event metrics."""

from __future__ import annotations

import json
from pathlib import Path


def write_report(metrics: dict, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return destination
