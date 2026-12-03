"""Quick audit of VT-related labels across the heterogeneous ECG corpus.

Read-only analysis script. It does not modify any raw data.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import wfdb

ROOT = Path(
    r"D:\ИТМО\Разработка нейросетевого алгоритма детекции и классификации нарушений ритма сердца"
    r"\ECG_detection_1\ECG_detection\data\raw"
)

# SNOMED-CT code for ventricular tachycardia (Chapman / CPSC headers)
VT_SNOMED = "164895002"
VF_SNOMED = "164896001"

HEADER_DATASETS = ["chapman", "cpsc2018", "cpsc2018_extra"]


def audit_headers(name: str) -> None:
    root = ROOT / name
    files = list(root.rglob("*.hea"))
    counts: Counter[str] = Counter()
    vt_records: list[str] = []
    vf_records: list[str] = []
    for f in files:
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if VT_SNOMED in text:
            counts["VT"] += 1
            vt_records.append(f.stem)
        if VF_SNOMED in text:
            counts["VF"] += 1
            vf_records.append(f.stem)
        if "#Dx:" in text:
            counts["with_dx"] += 1
    print(
        f"{name:18s} headers={len(files):6d} with_Dx={counts['with_dx']:6d} "
        f"VT={counts['VT']:5d} VF={counts['VF']:5d}"
    )
    if vt_records:
        print("   VT examples:", ", ".join(vt_records[:8]))


def audit_wfdb(name: str, pattern: str) -> None:
    root = ROOT / name
    recs = sorted({p.with_suffix("") for p in root.rglob("*.atr")})
    recs = [r for r in recs if pattern in r.name]
    rhythm_counter: Counter[str] = Counter()
    vt_intervals: list[tuple[str, float, float, str]] = []
    total_duration = 0.0
    for rec in recs:
        try:
            ann = wfdb.rdann(str(rec), "atr")
            header = wfdb.rdheader(str(rec))
        except Exception as exc:  # noqa: BLE001 - audit must be robust
            print(f"   skip {rec.name}: {exc}")
            continue
        total_duration += float(header.sig_len) / float(header.fs)
        for note in ann.aux_note or []:
            token = str(note).strip().lstrip("(").strip().upper()
            rhythm_counter[token] += 1
            if token in {"VT", "VFL", "VF", "VFIB"}:
                idx = list(ann.aux_note or []).index(note)
                sample = int(ann.sample[idx])
                vt_intervals.append(
                    (rec.name, sample / float(header.fs), token, str(note))
                )
    print(
        f"{name:18s} records={len(recs):4d} duration_h={total_duration / 3600:7.1f} "
        f"rhythm_notes={dict(rhythm_counter.most_common(12))}"
    )
    vt_like = [x for x in vt_intervals if x[2] == "VT"]
    print(f"   VT annotations: {len(vt_like)}; examples: {vt_like[:5]}")


if __name__ == "__main__":
    print("=== SNOMED header audit ===")
    for ds in HEADER_DATASETS:
        audit_headers(ds)
    print("\n=== WFDB rhythm annotation audit ===")
    audit_wfdb("vfdb", "")
    audit_wfdb("mitbih", "")
    audit_wfdb("incart", "")
    audit_wfdb("svdb", "")
    audit_wfdb("shdb-af", "")
