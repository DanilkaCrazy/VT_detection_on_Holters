"""Duration and record statistics for event-level VT episodes."""

from __future__ import annotations

import collections
import json
import statistics
from pathlib import Path

PATH = Path(__file__).resolve().parent / "unified_vt_corpus.jsonl"
rows = [json.loads(line) for line in PATH.read_text(encoding="utf-8").splitlines()]
events = [r for r in rows if r["canonical_label"] == "VT" and r["annotation_level"] == "event"]
durations = [r["event_end"] - r["event_start"] for r in events]

print("episodes:", len(events), "records:", len({r["record_id"] for r in events}))
print("by dataset:", dict(collections.Counter(r["source_dataset"] for r in events)))
print("duration min/median/mean/max:", round(min(durations), 2), round(statistics.median(durations), 2),
      round(statistics.mean(durations), 2), round(max(durations), 2))
for threshold in (3, 5, 10, 15, 20, 30):
    print(f"  >= {threshold:2d} s: {sum(d >= threshold for d in durations):3d}")
print("shortest 10:", [round(d, 2) for d in sorted(durations)[:10]])
