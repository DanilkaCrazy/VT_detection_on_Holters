from pathlib import Path

import numpy as np
import wfdb

from vt_holter.data.holter import HolterRecord, read_holter, vt_intervals
from vt_holter.ontology import Ontology


def _make_record(tmp_path: Path, notes=("(N", "(VT", "(N")):
    fs = 250
    signal = np.zeros((fs * 60, 2), dtype=np.float64)
    signal[:, 0] = np.sin(np.arange(fs * 60) / fs * 2 * np.pi)
    path = tmp_path / "synthetic"
    wfdb.wrsamp(
        "synthetic", fs, units=["mV", "mV"], sig_name=["II", "V5"], p_signal=signal,
        fmt=["16", "16"], adc_gain=[200, 200], baseline=[0, 0], write_dir=str(tmp_path),
    )
    sample = np.array([fs * 10 * i for i in range(len(notes))], dtype=int)
    symbol = ["+"] * len(sample)
    wfdb.wrann("synthetic", "atr", sample, symbol, aux_note=list(notes), write_dir=str(tmp_path))
    return path


def test_read_holter_metadata(tmp_path):
    path = _make_record(tmp_path)
    record = read_holter(path)
    assert isinstance(record, HolterRecord)
    assert record.fs == 250
    assert tuple(record.lead_names) == ("II", "V5")
    assert record.signals.shape == (2, 250 * 60)
    assert record.duration_seconds == 60.0


def test_vt_interval_bounds(tmp_path):
    path = _make_record(tmp_path)
    annotation = wfdb.rdann(str(path), "atr")
    intervals = vt_intervals(annotation, 250, total_samples=250 * 60)
    assert intervals == [(10.0, 20.0)]


def test_beat_annotation_does_not_truncate_vt_interval(tmp_path):
    fs = 250
    signal = np.zeros((fs * 60, 2))
    path = tmp_path / "synthetic"
    wfdb.wrsamp(
        "synthetic", fs, units=["mV", "mV"], sig_name=["II", "V5"], p_signal=signal,
        fmt=["16", "16"], adc_gain=[200, 200], baseline=[0, 0], write_dir=str(tmp_path),
    )
    sample = np.array([0, fs * 10, fs * 15, fs * 20], dtype=int)
    wfdb.wrann(
        "synthetic", "atr", sample, ["+"] * 4,
        aux_note=["(N", "(VT", "", "(N"], write_dir=str(tmp_path),
    )
    annotation = wfdb.rdann(str(path), "atr")
    intervals = vt_intervals(annotation, fs, total_samples=fs * 60)
    assert intervals == [(10.0, 20.0)]


def test_vf_not_merged_into_vt(tmp_path):
    path = _make_record(tmp_path, notes=("(N", "(VT", "(VF", "(N"))
    annotation = wfdb.rdann(str(path), "atr")
    intervals = vt_intervals(annotation, 250, ontology=Ontology(), total_samples=250 * 60)
    assert intervals == [(10.0, 20.0)]
