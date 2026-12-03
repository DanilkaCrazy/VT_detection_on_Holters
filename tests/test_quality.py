import numpy as np

from vt_holter.preprocessing.quality import QualityState, assess_quality


def _window(signal_fn, length=5000):
    t = np.arange(length) / 500
    base = np.zeros((12, length))
    base[1] = signal_fn(t)
    base[10] = signal_fn(t) * 0.8
    mask = np.zeros(12)
    mask[1] = mask[10] = 1.0
    return base, mask


def test_flatline_is_unusable():
    window, mask = _window(lambda t: np.zeros_like(t))
    result = assess_quality(window, mask)
    assert result.state is QualityState.UNUSABLE


def test_nan_heavy_is_unusable():
    window, mask = _window(lambda t: np.sin(2 * np.pi * 2 * t))
    window[1, :2000] = np.nan
    result = assess_quality(window, mask)
    assert result.state is QualityState.UNUSABLE


def test_good_signal_is_usable():
    window, mask = _window(lambda t: np.sin(2 * np.pi * 2 * t))
    result = assess_quality(window, mask)
    assert result.state is QualityState.USABLE


def test_high_hr_vt_not_rejected_by_sqi():
    def wide_complexes(t):
        x = np.sin(2 * np.pi * 4 * t)
        for start in np.arange(0, 10, 0.4):
            x += 0.6 * np.exp(-((t - start) / 0.08) ** 2)
        return x

    window, mask = _window(wide_complexes)
    result = assess_quality(window, mask)
    assert result.state is not QualityState.UNUSABLE
    assert result.iscore > 0


def test_iscore_cluster_preserves_wide_qrs():
    def quasi_periodic(t):
        return np.sin(2 * np.pi * 2.5 * t) + 0.3 * np.sin(2 * np.pi * 0.3 * t)

    window, mask = _window(quasi_periodic)
    result = assess_quality(window, mask)
    assert 0 <= result.iscore <= 1
    assert result.ascore >= result.iscore - 1e-9
    assert result.state is not QualityState.UNUSABLE
