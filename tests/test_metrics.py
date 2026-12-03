import numpy as np

from vt_holter.detection.events import VTEvent
from vt_holter.evaluation.event_metrics import event_metrics
from vt_holter.evaluation.window_metrics import window_metrics


def _event(start, end, status="pending", probability=0.9):
    return VTEvent(
        event_id=f"VT_{int(start):06d}", record_id="HOLTER_001", start_time=start, end_time=end,
        duration_seconds=end - start, max_probability=probability,
        mean_probability=probability, quality_status="good",
        model_version="vt_holter_v1", review_status=status,
    )


def test_window_metrics_auprc():
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_pred = np.array([0, 0, 1, 0, 0, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.4, 0.3, 0.9])
    metrics = window_metrics(y_true, y_pred, y_prob)
    assert 0 < metrics["auprc"] <= 1
    assert metrics["recall"] == 2 / 3
    assert len(metrics["confusion_matrix"]) == 2


def test_event_match_with_tolerance():
    predicted = [_event(100.0, 116.0)]
    truth = [(101.0, 116.5)]
    metrics = event_metrics(predicted, truth, hours=2.0, tolerance_s=2.0)
    assert metrics["event_sensitivity"] == 1.0
    assert metrics["event_precision"] == 1.0
    assert abs(metrics["onset_error"] - 1.0) < 1e-9


def test_tolerance_filtered_before_overlap_selection():
    predicted = [_event(10, 26)]
    truth = [(10, 30), (10.5, 26.5)]
    metrics = event_metrics(predicted, truth, hours=1.0, tolerance_s=2.0)
    assert metrics["tp_events"] == 1
    assert metrics["event_sensitivity"] == 0.5


def test_false_alarms_per_hour_exact():
    predicted = [_event(10, 26), _event(100, 116), _event(200, 216)]
    truth = [(10, 26)]
    metrics = event_metrics(predicted, truth, hours=4.0)
    assert metrics["false_alarms_per_hour"] == 0.5
    assert metrics["event_precision"] == 1 / 3


def test_pseudo_labels_excluded_from_test():
    predicted = [_event(10, 26, status="pseudo_accepted"), _event(30, 46)]
    truth = [(30, 46)]
    metrics = event_metrics(predicted, truth, hours=1.0)
    assert metrics["event_sensitivity"] == 1.0
    assert metrics["false_alarms_per_hour"] == 0.0


def test_no_events_gives_zero_sensitivity_not_nan():
    metrics = event_metrics([], [(10, 26)], hours=1.0)
    assert metrics["event_sensitivity"] == 0.0
    assert metrics["event_f1"] == 0.0
    assert not any(isinstance(v, float) and np.isnan(v) for v in metrics.values())
