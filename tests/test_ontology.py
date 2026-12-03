from vt_holter.config import PipelineConfig
from vt_holter.ontology import Ontology


def test_snomed_vt_maps_to_vt():
    ontology = Ontology()
    assert ontology.canonical("164895002", source="snomed") == "VT"


def test_snomed_vt_alternative_code():
    assert Ontology().canonical("25569003", source="snomed") == "VT"


def test_snomed_vt_mimics_are_not_vt():
    ontology = Ontology()
    for code, expected in (("111288001", "VFL"), ("17338001", "PVC"), ("713427006", "BBB")):
        label = ontology.canonical(code, source="snomed")
        assert label == expected
        assert not ontology.is_vt(label)
        assert ontology.is_forbidden_vt(label)


def test_snomed_vf_is_forbidden():
    ontology = Ontology()
    label = ontology.canonical("164896001", source="snomed")
    assert label == "VF"
    assert ontology.is_forbidden_vt(label)


def test_wfdb_vt_is_event_level():
    ontology = Ontology()
    assert ontology.canonical("(VT", source="wfdb") == "VT"
    assert ontology.annotation_level("(VT", source="wfdb") == "event"


def test_pvc_never_vt():
    ontology = Ontology()
    label = ontology.canonical("V", source="aami")
    assert label == "PVC"
    assert not ontology.is_vt(label)


def test_config_defaults():
    config = PipelineConfig()
    assert config.fs_target == 500
    assert config.window_s == 10
    assert config.stride_ratio == 0.5
    assert config.tau_on == 0.85
    assert config.min_consecutive == 3
