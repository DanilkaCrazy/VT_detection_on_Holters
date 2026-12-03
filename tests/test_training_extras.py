import numpy as np
import torch

from vt_holter.config import PipelineConfig
from vt_holter.models.resnet1d import DilatedResNet1D
from vt_holter.training.calibration import (
    choose_threshold, expected_calibration_error, fit_temperature,
)
from vt_holter.training.source import train_source


def test_train_source_returns_finite_losses():
    model = DilatedResNet1D(base=16, n_blocks=2)
    batches = [
        (torch.randn(2, 12, 5000), torch.tensor([[1.0], [0.0]]))
        for _ in range(2)
    ]
    history = train_source(model, batches, PipelineConfig(), epochs=1)
    assert len(history) == 2
    assert all(np.isfinite(value) for value in history)


def test_expected_calibration_error_perfect():
    probs = np.array([0.0, 0.0, 1.0, 1.0])
    labels = np.array([0, 0, 1, 1])
    assert expected_calibration_error(probs, labels) < 1e-9


def test_fit_temperature_is_positive():
    logits = np.array([-2.0, -1.0, 1.0, 2.0])
    labels = np.array([0, 0, 1, 1])
    assert 0.1 < fit_temperature(logits, labels) < 10.0


def test_choose_threshold_on_separable_probs():
    probs = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1])
    threshold = choose_threshold(probs, labels)
    assert 0.2 <= threshold < 0.8
