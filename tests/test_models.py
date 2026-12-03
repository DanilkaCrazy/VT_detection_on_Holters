import numpy as np
import torch

from vt_holter.config import PipelineConfig
from vt_holter.models import build_model
from vt_holter.models.resnet1d import DilatedResNet1D
from vt_holter.training.transfer import adapt, pos_weight_ratio, train_one_step


def test_xgboost_probability_shape():
    model = build_model("xgboost", PipelineConfig())
    X = np.random.default_rng(0).normal(size=(40, 6))
    y = np.array([0, 1] * 20)
    model.fit(X, y)
    assert model.predict_proba(X).shape == (40, 2)


def test_resnet_output_shape():
    model = build_model("resnet1d", PipelineConfig(), base=16, n_blocks=4)
    x = torch.randn(4, 12, 5000)
    mask = torch.ones(4, 12)
    assert model(x, mask).shape == (4, 1)


def test_frozen_encoder_weights_unchanged_after_step():
    model = DilatedResNet1D(base=16, n_blocks=4)
    model.freeze_encoder(True)
    before = model.stem[0].weight.detach().clone()
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-2)
    x, y = torch.randn(2, 12, 5000), torch.tensor([[1.0], [0.0]])
    loss = train_one_step(model, x, y, optimizer, PipelineConfig())
    assert np.isfinite(loss)
    assert torch.equal(model.stem[0].weight.detach(), before)


def test_partial_freezes_early_blocks_only():
    model = DilatedResNet1D(base=16, n_blocks=4)
    model.freeze_first_n(2)
    assert not model.blocks[0].conv1.weight.requires_grad
    assert not model.blocks[1].conv1.weight.requires_grad
    assert model.blocks[2].conv1.weight.requires_grad
    assert model.head.weight.requires_grad


def test_pos_weight_ratio():
    ratio = pos_weight_ratio(np.array([0, 0, 0, 1]))
    assert abs(ratio - 3.0) < 1e-9


def test_scratch_reinitializes_weights():
    model = DilatedResNet1D(base=16, n_blocks=4)
    before = model.head.weight.detach().clone()
    adapt(model, "scratch", PipelineConfig())
    assert not torch.equal(model.head.weight.detach(), before)


def test_zero_shot_does_not_change_weights():
    model = DilatedResNet1D(base=16, n_blocks=4)
    before = model.head.weight.detach().clone()
    adapted = adapt(model, "A_zero_shot", PipelineConfig())
    assert torch.equal(adapted.head.weight.detach(), before)
