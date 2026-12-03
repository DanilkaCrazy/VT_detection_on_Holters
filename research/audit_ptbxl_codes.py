"""Check PTB-XL SCP codes for ventricular tachycardia statements."""

from __future__ import annotations

import ast
import collections
from pathlib import Path

import pandas as pd

PATH = Path(
    r"D:\ИТМО\Разработка нейросетевого алгоритма детекции и классификации нарушений ритма сердца"
    r"\ECG_detection\ECG_detection\data\raw\ptbxl\physionet.org\files\ptb-xl\1.0.3"
    r"\ptbxl_database.csv"
)

frame = pd.read_csv(PATH, usecols=["scp_codes", "patient_id"])
counter: collections.Counter[str] = collections.Counter()
for value in frame["scp_codes"].dropna():
    try:
        codes = ast.literal_eval(str(value))
    except (ValueError, SyntaxError):
        continue
    if isinstance(codes, dict):
        counter.update(codes.keys())

print("records:", len(frame), "unique codes:", len(counter))
print("VT-like codes:", [(code, count) for code, count in counter.items()
                         if "VT" in code.upper() or "TACHY" in code.upper()])
