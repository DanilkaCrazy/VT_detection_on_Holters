import numpy as np

from vt_holter.config import PipelineConfig
from vt_holter.data.holter import HolterRecord
from vt_holter.preprocessing.augment import augment
from vt_holter.preprocessing.leads import LeadMapper
from vt_holter.preprocessing.unify import bandpass, resample_to, unify


def test_resample_250_to_500_length():
    signal = np.sin(np.arange(250) / 250 * 2 * np.pi)
    assert resample_to(signal, fs_in=250, fs_out=500).shape == (500,)


def test_channel_mask_shape_and_zero_fill():
    mapper = LeadMapper()
    mask = mapper.mask(["II", "V5"])
    assert mask.shape == (12,)
    assert mask.sum() == 2
    assert mask[1] == 1 and mask[10] == 1
    signals = np.ones((2, 100))
    placed = mapper.place(signals, ["II", "V5"])
    assert placed.shape == (12, 100)
    assert np.all(placed[mask == 0] == 0)
    assert np.all(placed[1] == 1) and np.all(placed[10] == 1)


def test_bandpass_reduces_high_freq_noise():
    fs = 500
    t = np.arange(fs * 2) / fs
    clean = np.sin(2 * np.pi * 5 * t)
    noisy = clean + 0.5 * np.sin(2 * np.pi * 60 * t)
    filtered = bandpass(noisy, fs, low=0.5, high=40.0)
    assert np.std(filtered - clean) < np.std(noisy - clean)


def test_augment_never_inverts_sign():
    rng = np.random.default_rng(7)
    window = np.tile(np.sin(np.arange(5000) / 50 * 2 * np.pi), (12, 1))
    mask = np.ones(12)
    result = augment(window, mask, rng)
    corr = np.corrcoef(window[0], result[0])[0, 1]
    assert corr > 0.5


def test_grand_mode_keeps_missing_channels_zero():
    cfg = PipelineConfig(window_s=1, fs_target=500)
    signal = np.ones((1, 250))
    record = HolterRecord(
        record_name="synthetic", patient_id="p", signals=signal, fs=250,
        lead_names=["II"], duration_seconds=1.0,
    )
    window = unify(record, cfg, amplitude_mode="grand", grand_mean=0.5, grand_std=1.0)
    assert np.all(window[[i for i in range(12) if i != 1]] == 0.0)


def test_grand_mean_scale_preserves_amplitude():
    cfg = PipelineConfig(window_s=10, fs_target=500)
    signal = 2.0 * np.sin(np.arange(2500) / 250 * 2 * np.pi)
    record = HolterRecord(
        record_name="synthetic", patient_id="p", signals=signal[None, :], fs=250,
        lead_names=["II"], duration_seconds=10.0,
    )
    window = unify(record, cfg, amplitude_mode="grand", grand_mean=0.0, grand_std=1.0)
    assert window.shape == (12, 5000)
    assert 1.5 < np.nanmax(np.abs(window)) < 2.5
