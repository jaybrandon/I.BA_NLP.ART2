import pytest
import torch

from art.models import load_model

MODEL_NAME = "FacebookAI/roberta-base"


@pytest.fixture(scope="module")
def models():
    return load_model(MODEL_NAME, pretrained=True), load_model(
        MODEL_NAME, pretrained=False
    )


def test_same_config(models):
    # dtype is load-time metadata (float32 vs. unset), not a model hyperparameter
    pretrained, scratch = (m.config.to_dict() for m in models)
    pretrained.pop("dtype")
    scratch.pop("dtype")
    assert pretrained == scratch


def test_same_parameter_shapes(models):
    pretrained, scratch = (
        {name: p.shape for name, p in m.named_parameters()} for m in models
    )
    assert pretrained == scratch


def test_scratch_is_not_pretrained(models):
    pretrained, scratch = (dict(m.named_parameters()) for m in models)
    name = "roberta.encoder.layer.0.attention.self.query.weight"
    assert not torch.equal(pretrained[name], scratch[name])
