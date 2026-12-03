from dataclasses import fields

from vt_holter.data.manifest import (
    CorpusRecord,
    build_manifest,
    event_intervals,
    patient_split,
)


def _row(**overrides):
    row = {
        "source_dataset": "vfdb",
        "record_id": "418",
        "patient_id": "p01",
        "sampling_rate": 250.0,
        "lead_names": ("ECG", "ECG"),
        "raw_label": "(VT",
        "label_source": "wfdb",
        "annotation_source": "expert",
        "inclusion_status": "included",
    }
    row.update(overrides)
    return row


def test_manifest_fields_complete():
    manifest = build_manifest([_row()])
    names = {field.name for field in fields(CorpusRecord)}
    assert names >= {
        "source_dataset", "record_id", "patient_id", "sampling_rate", "lead_names",
        "units", "gain", "raw_label", "canonical_label", "annotation_level",
        "event_start", "event_end", "annotation_source", "label_confidence",
        "inclusion_status", "cohort_split",
    }
    assert manifest[0].canonical_label == "VT"


def test_patient_split_no_patient_in_two_splits():
    rows = [_row(record_id=str(i), patient_id=f"p{i % 4}") for i in range(12)]
    manifest = build_manifest(rows)
    train, val, test = patient_split(manifest)
    sets = [{r.patient_id for r in split} for split in (train, val, test)]
    assert not (sets[0] & sets[1])
    assert not (sets[0] & sets[2])
    assert not (sets[1] & sets[2])
    assert {r.cohort_split for r in train} == {"train"}
    assert {r.cohort_split for r in test} == {"test"}


def test_record_label_is_not_event_ground_truth():
    record = CorpusRecord(
        source_dataset="chapman", record_id="JS00001", patient_id="p9",
        sampling_rate=500.0, lead_names=("I", "II"),
        raw_label="164895002", canonical_label="VT", annotation_level="record",
    )
    assert event_intervals(record) == []


def test_pseudo_label_status_preserved():
    manifest = build_manifest([_row(annotation_source="model_pseudo", label_confidence=0.62)])
    assert manifest[0].annotation_source == "model_pseudo"
    assert manifest[0].label_confidence == 0.62


def test_pseudo_labels_never_enter_any_split():
    rows = [
        _row(record_id="1", patient_id="pseudo_patient", annotation_source="model_pseudo"),
        _row(record_id="2", patient_id="real_patient"),
    ]
    splits = patient_split(build_manifest(rows), seed=7)
    assigned = {record.patient_id for split in splits for record in split}
    assert "pseudo_patient" not in assigned
