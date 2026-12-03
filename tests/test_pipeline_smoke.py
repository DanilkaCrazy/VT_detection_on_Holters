import json
from pathlib import Path

import numpy as np
import wfdb

from vt_holter.config import PipelineConfig
from vt_holter.pipeline import run_pipeline
from vt_holter.review import ReviewJournal


def _write_record(tmp_path: Path):
    fs = 250
    t = np.arange(fs * 60) / fs
    signal = np.sin(2 * np.pi * 2 * t)
    wfdb.wrsamp(
        "smoke", fs, units=["mV"], sig_name=["II"], p_signal=signal[:, None],
        fmt=["16"], adc_gain=[200], baseline=[0], write_dir=str(tmp_path),
    )
    return tmp_path / "smoke"


def test_pipeline_smoke(tmp_path):
    path = _write_record(tmp_path)
    output = tmp_path / "out"
    cfg = PipelineConfig(seed=7)
    report = run_pipeline(
        path, output, cfg=cfg, detector=lambda window: 0.9, truth_intervals=[(5.0, 25.0)]
    )
    saved = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert "events" in saved and "metrics" in saved
    assert len(saved["events"]) >= 1
    # The stub fires in every window, so its overlong event cannot match the
    # ground truth; this asserts the metric is computed, not that it is good.
    assert saved["metrics"]["event_sensitivity"] == 0.0
    assert saved["model_version"] == cfg.model_version


def test_pipeline_refuses_missing_detector(tmp_path):
    import pytest

    path = _write_record(tmp_path)
    with pytest.raises(ValueError, match="weights"):
        run_pipeline(path, tmp_path / "out2")


def test_review_journal_keeps_pseudo_separate():
    journal = ReviewJournal()
    journal.record("VT_000001", "confirmed", reviewer="cardiologist", note="true VT")
    journal.accept_pseudo("VT_000002", probability=0.88)
    assert journal.decisions[0]["decision"] == "confirmed"
    assert journal.pseudo_events[0]["event_id"] == "VT_000002"
    assert all(item["annotation_source"] == "model_pseudo" for item in journal.pseudo_events)
