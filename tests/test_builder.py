from pathlib import Path

import numpy as np
import wfdb

from vt_holter.data.builder import build_corpus, scan_rhythm_annotations, scan_snomed_headers
from vt_holter.ontology import Ontology


def _write_wfdb(tmp_path: Path, name: str, notes, fs=250):
    signal = np.zeros((fs * 30, 2), dtype=float)
    wfdb.wrsamp(
        name, fs, units=["mV", "mV"], sig_name=["II", "V5"], p_signal=signal,
        fmt=["16", "16"], adc_gain=[200, 200], baseline=[0, 0], write_dir=str(tmp_path),
    )
    if notes:
        sample = np.array([fs * 10 * i for i in range(len(notes))], dtype=int)
        wfdb.wrann(name, "atr", sample, ["+"] * len(sample), aux_note=list(notes),
                   write_dir=str(tmp_path))


def test_scan_rhythm_annotations(tmp_path):
    _write_wfdb(tmp_path, "v01", ["(N", "(VT", "(N"])
    rows = scan_rhythm_annotations(tmp_path, dataset="vfdb", ontology=Ontology())
    assert len(rows) == 1
    assert rows[0]["canonical_label"] == "VT"
    assert rows[0]["annotation_level"] == "event"
    assert rows[0]["event_start"] == 10.0 and rows[0]["event_end"] == 20.0


def test_scan_snomed_headers(tmp_path):
    header = tmp_path / "JS00001.hea"
    header.write_text(
        "JS00001 12 500 5000\n"
        "JS00001.mat 16+24 1000/mV 16 0 0 0 0 I\n"
        "#Dx: 164896001\n",
        encoding="utf-8",
    )
    rows = scan_snomed_headers(tmp_path, dataset="chapman", ontology=Ontology())
    assert len(rows) == 1
    assert rows[0]["canonical_label"] == "VF"
    assert rows[0]["annotation_level"] == "record"
    assert rows[0]["event_start"] is None


def test_two_vt_episodes_in_one_record_are_kept(tmp_path):
    _write_wfdb(tmp_path, "v02", ["(N", "(VT", "(N", "(VT", "(N"])
    rows = scan_rhythm_annotations(tmp_path, dataset="vfdb", ontology=Ontology())
    assert len(rows) == 2
    assert {(row["event_start"], row["event_end"]) for row in rows} == {(10.0, 20.0), (30.0, 40.0)}


def test_build_corpus_deduplicates(tmp_path):
    _write_wfdb(tmp_path, "v01", ["(N", "(VT", "(N"])
    rows = build_corpus(tmp_path, datasets={"vfdb": "rhythm"})
    assert len(rows) == len({(r["source_dataset"], r["record_id"]) for r in rows})
