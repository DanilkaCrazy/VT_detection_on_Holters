"""Map heterogeneous lead configurations onto a fixed 12-slot tensor."""

from __future__ import annotations

from typing import List, Sequence

import numpy as np

STANDARD_LEADS: Sequence[str] = (
    "I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"
)


class LeadMapper:
    """Deterministic, auditable lead-to-slot mapping.

    Standard names occupy their canonical slot. Unknown Holter channel names
    are never assumed to be a standard lead: they are placed into the first
    free slots and the resulting mask still records which slots are real.
    """

    def __init__(self, names: Sequence[str] = STANDARD_LEADS) -> None:
        self.names = tuple(names)

    def map(self, lead_names: Sequence[str]) -> List[int]:
        used: set[int] = set()
        indices: List[int] = []
        for name in lead_names:
            key = str(name).strip().upper()
            if key in self.names:
                index = self.names.index(key)
            else:
                index = 0
                while index in used or self.names[index] in {str(n).strip().upper() for n in lead_names}:
                    index += 1
                if index >= len(self.names):
                    raise ValueError("More input channels than 12 slots")
            used.add(index)
            indices.append(index)
        return indices

    def mask(self, lead_names: Sequence[str]) -> np.ndarray:
        mask = np.zeros(len(self.names), dtype=np.float32)
        for index in self.map(lead_names):
            mask[index] = 1.0
        return mask

    def place(self, signals: np.ndarray, lead_names: Sequence[str]) -> np.ndarray:
        signals = np.asarray(signals, dtype=float)
        if signals.shape[0] != len(lead_names):
            raise ValueError("signals must have one row per lead name")
        out = np.zeros((len(self.names), signals.shape[1]), dtype=float)
        for index, row in zip(self.map(lead_names), signals):
            out[index] = row
        return out
