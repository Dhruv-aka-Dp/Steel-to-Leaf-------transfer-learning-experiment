import torch

from src.steel_to_leaf.model import create_resnet18


def test_resnet18_random_head_shape():
    model = create_resnet18(num_classes=6, pretrained=False)
    output = model(torch.randn(2, 3, 224, 224))
    assert output.shape == (2, 6)


def test_resnet18_feature_freezing():
    model = create_resnet18(num_classes=38, pretrained=False, freeze_features=True)
    assert model.fc.weight.requires_grad
    assert not model.conv1.weight.requires_grad
