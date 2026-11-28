import pytest

from src.steel_to_leaf.model import create_resnet18
from src.steel_to_leaf.train_freezing import configure_trainable_layers


def test_linear_probe_only_trains_classifier():
    model = create_resnet18(38)
    assert configure_trainable_layers(model, "linear_probe") == ["fc"]
    assert all(parameter.requires_grad for parameter in model.fc.parameters())
    assert all(
        not parameter.requires_grad
        for name, parameter in model.named_parameters()
        if not name.startswith("fc.")
    )


def test_layer4_variant_trains_last_stage_and_classifier():
    model = create_resnet18(38)
    assert configure_trainable_layers(model, "layer4") == ["layer4", "fc"]
    for name, parameter in model.named_parameters():
        expected = name.startswith("layer4.") or name.startswith("fc.")
        assert parameter.requires_grad is expected


def test_unknown_freezing_variant_is_rejected():
    with pytest.raises(ValueError, match="Unknown freezing variant"):
        configure_trainable_layers(create_resnet18(38), "layer3")
