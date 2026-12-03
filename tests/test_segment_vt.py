import numpy as np
import torch

from vt_holter.config import PipelineConfig
from vt_holter.segment_vt import SegmentCNN, segment_config, to_segments


def test_segment_config():
    cfg = segment_config()
    assert cfg.fs_target == 200
    assert cfg.window_samples == 1792


def test_to_segments_shape():
    cfg = segment_config(PipelineConfig())
    window = np.zeros((12, cfg.window_samples))
    segments = to_segments(window, cfg)
    assert segments.shape == (7, 12, 256)


def test_segment_cnn_output():
    model = SegmentCNN(n_leads=12)
    x = torch.randn(4, 7, 12, 256)
    mask = torch.ones(4, 12)
    assert model(x, mask).shape == (4, 1)
