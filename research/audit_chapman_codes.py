"""Enumerate every SNOMED code present in Chapman headers and map via shipped CSV."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

ROOT = Path(
    r"D:\ИТМО\Разработка нейросетевого алгоритма детекции и классификации нарушений ритма сердца"
    r"\ECG_detection\ECG_detection\data\raw\chapman\physionet.org\files\ecg-arrhythmia\1.0.0"
)

names = {}
with (ROOT / "ConditionNames_SNOMED-CT.csv").open(encoding="utf-8", errors="replace") as fh:
    next(fh)
    for line in fh:
        parts = [p.strip() for p in line.strip().split(",")]
        if len(parts) >= 3:
            names[parts[2]] = (parts[0], parts[1])

counts: Counter[str] = Counter()
for header in (ROOT / "WFDBRecords").rglob("*.hea"):
    for line in header.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("#Dx:"):
            counts.update(c.strip() for c in line[4:].split(",") if c.strip())

print(f"unique SNOMED codes in headers: {len(counts)}")
for code, count in counts.most_common():
    acronym, full = names.get(code, ("<NOT IN CSV>", "<unknown>"))
    print(f"{code:>12s} {count:6d}  {acronym:<8s} {full}")
