import torch

from vt_holter.pretrained.ecg_fm import ECG_FM_Encoder
from vt_holter.pretrained.probe import ECG_FM_Probe


def test_encoder_output_shape():
    encoder = ECG_FM_Encoder()
    encoder.eval()
    with torch.no_grad():
        output = encoder(torch.randn(2, 12, 2500))
    assert output.shape == (2, 768)


def test_probe_output_shape():
    probe = ECG_FM_Probe(ECG_FM_Encoder())
    probe.eval()
    with torch.no_grad():
        output = probe(torch.randn(2, 12, 5000))
    assert output.shape == (2, 1)
