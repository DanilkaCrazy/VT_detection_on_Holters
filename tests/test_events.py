import numpy as np

from vt_holter.config import PipelineConfig
from vt_holter.detection.events import VTEvent, merge_events
from vt_holter.detection.window import Window, sliding_windows
from vt_holter.preprocessing.quality import QualityState


def _windows(n):
    return [Window(index=i, start=5.0 * i, end=5.0 * i + 10.0) for i in range(n)]


def test_window_count_and_overlap():
    windows = sliding_windows(60 * 500, PipelineConfig())
    assert len(windows) == 11
    assert windows[0].start == 0.0 and windows[0].end == 10.0
    assert windows[1].start == 5.0 and windows[-1].end == 60.0


def test_three_consecutive_rule():
    probs = np.array([0.9, 0.9, 0.1, 0.2, 0.1, 0.1])
    events = merge_events(probs, _windows(6), PipelineConfig())
    assert events == []


def test_tau_off_cannot_start_an_event():
    probs = np.array([0.9, 0.7, 0.7, 0.1, 0.1, 0.1])
    events = merge_events(probs, _windows(6), PipelineConfig())
    assert events == []


def test_short_episode_survives_three_window_rule():
    probs = np.array([0.9, 0.92, 0.95, 0.1, 0.1])
    events = merge_events(probs, _windows(5), PipelineConfig())
    assert len(events) == 1
    assert events[0].start_time == 0.0
    assert events[0].end_time == 20.0


def test_hysteresis_off_threshold():
    probs = np.array([0.9, 0.9, 0.9, 0.7, 0.9, 0.9, 0.9])
    events = merge_events(probs, _windows(7), PipelineConfig())
    assert len(events) == 1
    assert events[0].end_time == 40.0


def test_merge_across_small_gap():
    probs = np.array([0.9, 0.9, 0.9, 0.2, 0.9, 0.9, 0.9])
    cfg = PipelineConfig().with_overrides(max_gap_s=5.0)
    events = merge_events(probs, _windows(7), cfg, gap_merge=True)
    assert len(events) == 1


def test_uncertain_window_is_flagged_but_kept():
    probs = np.array([0.9, 0.9, 0.9, 0.1])
    states = [QualityState.USABLE, QualityState.UNCERTAIN, QualityState.USABLE, QualityState.USABLE]
    events = merge_events(probs, _windows(4), PipelineConfig(), quality_states=states)
    assert len(events) == 1
    assert events[0].quality_status == "reviewed"
    assert events[0].onset_uncertain is True


def test_unusable_window_vetoes_event():
    probs = np.array([0.9, 0.9, 0.9, 0.1])
    states = [QualityState.USABLE, QualityState.UNUSABLE, QualityState.USABLE, QualityState.USABLE]
    events = merge_events(probs, _windows(4), PipelineConfig(), quality_states=states)
    assert events == []


def test_event_fields_complete():
    probs = np.array([0.9, 0.9, 0.9, 0.1])
    events = merge_events(probs, _windows(4), PipelineConfig(), record_id="HOLTER_001")
    names = {field for field in VTEvent.__dataclass_fields__}
    assert names >= {
        "event_id", "record_id", "start_time", "end_time", "duration_seconds",
        "max_probability", "mean_probability", "quality_status", "model_version", "review_status",
    }
    assert events[0].record_id == "HOLTER_001"
    assert events[0].review_status == "pending"
