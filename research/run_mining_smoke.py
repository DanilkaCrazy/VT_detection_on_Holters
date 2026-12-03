"""Smoke: mine approved Holter windows with the trained VT classifier."""

from __future__ import annotations

import json
from pathlib import Path

from vt_holter.config import PipelineConfig
from vt_holter.mining import mine_holter_windows

ROOT = Path(
    r"D:\ИТМО\Разработка нейросетевого алгоритма детекции и классификации нарушений ритма сердца"
    r"\ECG_detection\ECG_detection\data\raw\vfdb"
)
MODEL = Path(__file__).resolve().parent / "vt_model" / "vt_classifier.pt"
OUT = Path(__file__).resolve().parent / "mined_vfdb_420"

cfg = PipelineConfig.from_yaml().with_overrides(data_root=ROOT.parent)
for tau in (0.85, 0.40):
    destination = OUT / f"tau_{tau}"
    report = mine_holter_windows(ROOT / "420", MODEL, destination, cfg=cfg, tau=tau)
    report["n_approved_lines"] = len(
        [line for line in (destination / "approved_windows.jsonl").read_text(
            encoding="utf-8").splitlines() if line.strip()]
    )
    print(json.dumps(report, indent=2))
