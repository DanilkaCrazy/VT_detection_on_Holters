import torch

from vt_holter.config import PipelineConfig
from vt_holter.detection.detector import VTDetector
from vt_holter.models.resnet1d import DilatedResNet1D
from vt_holter.training.registry import ModelBundle, load_bundle, save_bundle


def test_detector_probability_range():
    detector = VTDetector(DilatedResNet1D(base=16, n_blocks=2), PipelineConfig())
    x = torch.randn(2, 12, 5000)
    mask = torch.ones(2, 12)
    probabilities = detector.predict(x, mask)
    assert probabilities.shape == (2,)
    assert torch.all((probabilities >= 0) & (probabilities <= 1))


def test_model_bundle_roundtrip(tmp_path):
    bundle = ModelBundle(
        model=DilatedResNet1D(base=16, n_blocks=2),
        config_hash="abc123",
        dataset_version="vt_corpus_v1",
        ontology_version="1.2",
        model_version="vt_holter_v1",
    )
    path = save_bundle(bundle, tmp_path / "bundle.pt")
    restored = load_bundle(path, DilatedResNet1D(base=16, n_blocks=2))
    assert restored.config_hash == "abc123"
    assert restored.dataset_version == "vt_corpus_v1"
    assert torch.equal(restored.model.head.weight, bundle.model.head.weight)
