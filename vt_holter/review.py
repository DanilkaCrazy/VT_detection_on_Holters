"""Expert review journal: confirmed decisions are never mixed with pseudo-labels."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class ReviewJournal:
    decisions: List[Dict] = field(default_factory=list)
    pseudo_events: List[Dict] = field(default_factory=list)

    def record(self, event_id: str, decision: str, reviewer: str, note: str = "") -> None:
        self.decisions.append(
            {"event_id": event_id, "decision": decision, "reviewer": reviewer, "note": note}
        )

    def accept_pseudo(self, event_id: str, probability: float) -> None:
        self.pseudo_events.append(
            {"event_id": event_id, "probability": probability, "annotation_source": "model_pseudo"}
        )

    def export(self) -> dict:
        return {"decisions": self.decisions, "pseudo_events": self.pseudo_events}
