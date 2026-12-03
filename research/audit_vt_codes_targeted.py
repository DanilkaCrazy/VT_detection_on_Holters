"""Targeted counts of every VT-related code used by the main ECG_detection project."""

from __future__ import annotations

import collections
import re
from pathlib import Path

ROOT = Path(
    r"D:\ИТМО\Разработка нейросетевого алгоритма детекции и классификации нарушений ритма сердца"
    r"\ECG_detection\ECG_detection\data\raw"
)
CODES = (
    "164895002", "164895007", "111288001", "25569003",
    "17338001", "713427006", "164896001",
)
DATASETS = ("chapman", "cpsc2018", "cpsc2018_extra")

dx_pattern = re.compile(r"^#\s*Dx\s*:\s*(.*)$", re.I | re.M)

for dataset in DATASETS:
    counts = collections.Counter()
    examples = {}
    for header in (ROOT / dataset).rglob("*.hea"):
        text = header.read_text(encoding="utf-8", errors="replace")
        match = dx_pattern.search(text)
        if not match:
            continue
        codes = [c.strip() for c in re.split(r"[,\s;]+", match.group(1)) if c.strip()]
        for code in CODES:
            if code in codes:
                counts[code] += 1
                examples.setdefault(code, header.stem)
    print(f"=== {dataset} ===")
    for code in CODES:
        print(f"  {code}: {counts[code]:5d}  e.g. {examples.get(code, '-')}")
