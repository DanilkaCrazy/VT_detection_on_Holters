import numpy as np

from vt_holter.config import PipelineConfig
from vt_holter.ontology import Ontology
from vt_holter.training.build_vt_dataset import WindowSample, _labelled_intervals, split_by_record


class _Ann:
    def __init__(self, sample, notes):
        self.sample = np.asarray(sample, dtype=int)
        self.aux_note = notes


def test_labelled_intervals_ignores_beat_annotations():
    annotation = _Ann([0, 1000, 1500, 2000], ["(N", "(VT", "", "(N"])
    intervals = _labelled_intervals(annotation, 250, Ontology(), {"VT"}, 250 * 60)
    assert intervals == [(4.0, 8.0, "VT")]


def test_split_by_record_keeps_record_whole():
    samples = [
        WindowSample(f"r{i % 3}", 0.0, 1, "VT", "vfdb", np.zeros((12, 5000)))
        for i in range(9)
    ]
    train, val, test = split_by_record(samples, seed=42)
    ids = [{s.record_id for s in split} for split in (train, val, test)]
    assert not (ids[0] & ids[1])
    assert not (ids[0] & ids[2])
    assert not (ids[1] & ids[2])


def test_config_tau_defaults():
    cfg = PipelineConfig()
    assert cfg.tau_on == 0.85
    assert cfg.min_consecutive == 3
