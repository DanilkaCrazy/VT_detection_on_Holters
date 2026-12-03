"""Canonical label ontology for the VT→Holter contour (version 1.2).

The three supervision levels (record / rhythm interval / event / beat) are kept
strictly separate. VF is never merged into VT.
"""

from __future__ import annotations

from typing import Dict, Tuple

# source token -> (canonical label, annotation level)
# Verified SNOMED CT meanings (see research/vt_label_audit_report.md):
#   164895002 / 25569003 = ventricular tachycardia
#   164896001 = ventricular fibrillation
#   111288001 = ventricular FLUTTER (not VT)
#   17338001  = ventricular premature beat (PVC, not VT)
#   713427006 = complete right bundle branch block (not VT)
SNOMED: Dict[str, Tuple[str, str]] = {
    "164895002": ("VT", "record"),
    "25569003": ("VT", "record"),
    "164896001": ("VF", "record"),
    "111288001": ("VFL", "record"),
    "17338001": ("PVC", "record"),
    "713427006": ("BBB", "record"),
    "426783006": ("NSR", "record"),
    "164889003": ("AF", "record"),
    "164890007": ("AFL", "record"),
    "427393009": ("SA", "record"),
    "426177001": ("SB", "record"),
    "427084000": ("ST", "record"),
    "426761007": ("SVT", "record"),
    "11157007": ("BIGEMINY", "record"),
    "698252002": ("BBB", "record"),
}

WFDB_RHYTHM: Dict[str, Tuple[str, str]] = {
    "VT": ("VT", "event"),
    "VFL": ("VFL", "event"),
    "VF": ("VF", "event"),
    "VFIB": ("VF", "event"),
    "N": ("NSR", "event"),
    "NSR": ("NSR", "event"),
    "AFIB": ("AF", "event"),
    "AF": ("AF", "event"),
    "AFL": ("AFL", "event"),
    "SVTA": ("SVT", "event"),
    "SVT": ("SVT", "event"),
    "SBR": ("SB", "event"),
    "STACH": ("ST", "event"),
    "B": ("BIGEMINY", "event"),
    "BI": ("BIGEMINY", "event"),
    "HGEA": ("PVC", "event"),
    "NOISE": ("ARTIFACT", "event"),
    "PM": ("PACED", "event"),
    "ASYS": ("UNRESOLVED", "event"),
    "NOD": ("UNRESOLVED", "event"),
    "VER": ("UNRESOLVED", "event"),
}

AAMI_BEAT: Dict[str, Tuple[str, str]] = {
    "N": ("NSR", "beat"), "L": ("NSR", "beat"), "R": ("NSR", "beat"),
    "e": ("NSR", "beat"), "j": ("NSR", "beat"),
    "A": ("SVT", "beat"), "a": ("SVT", "beat"), "J": ("SVT", "beat"), "S": ("SVT", "beat"),
    "V": ("PVC", "beat"), "E": ("PVC", "beat"),
    "F": ("VF", "beat"),
    "/": ("UNRESOLVED", "beat"), "f": ("UNRESOLVED", "beat"), "Q": ("UNRESOLVED", "beat"),
    "?": ("UNRESOLVED", "beat"),
}

SCP_RHYTHM: Dict[str, Tuple[str, str]] = {
    "SR": ("NSR", "record"), "AFIB": ("AF", "record"), "AFLT": ("AFL", "record"),
    "SARRH": ("SA", "record"), "SBRAD": ("SB", "record"), "STACH": ("ST", "record"),
    "SVTAC": ("SVT", "record"), "PSVT": ("SVT", "record"),
    "VT": ("VT", "record"), "VENTACH": ("VT", "record"),
    "BIGU": ("BIGEMINY", "record"), "TRIGU": ("BIGEMINY", "record"),
    "PACE": ("PACED", "record"),
}

CANONICAL_LABELS = frozenset({
    "NSR", "NONVT", "PVC", "VFL", "VF", "nsVT", "VT", "SVT", "SVT_ABERRANT",
    "AF", "AFL", "SA", "SB", "ST", "BIGEMINY", "PACED", "BBB", "ARTIFACT",
    "UNRESOLVED", "OTHER",
})

FORBIDDEN_VT = frozenset({
    "VF", "VFL", "PVC", "BIGEMINY", "ARTIFACT", "PACED", "BBB", "UNRESOLVED",
})


class Ontology:
    """Stateless mapper from source-specific tokens to canonical labels."""

    def __init__(self, version: str = "1.2") -> None:
        self.version = version
        self._tables = {
            "snomed": SNOMED,
            "wfdb": WFDB_RHYTHM,
            "aami": AAMI_BEAT,
            "scp": SCP_RHYTHM,
        }

    @staticmethod
    def _normalise(token: str) -> str:
        return str(token).strip().lstrip("(").strip().rstrip("\x00").strip().upper()

    def _lookup(self, raw: str, source: str) -> Tuple[str, str]:
        table = self._tables.get(source.lower(), {})
        return table.get(self._normalise(raw), ("OTHER", "unknown"))

    def canonical(self, raw: str, source: str = "") -> str:
        return self._lookup(raw, source)[0]

    def annotation_level(self, raw: str, source: str = "") -> str:
        return self._lookup(raw, source)[1]

    @staticmethod
    def is_vt(label: str) -> bool:
        return str(label).upper() == "VT"

    @staticmethod
    def is_forbidden_vt(label: str) -> bool:
        return str(label).upper() in FORBIDDEN_VT
