"""Tests for the CML model zoo."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pytest

try:
    import cml  # noqa: F401
except ImportError as e:
    pytest.skip(f"cml CFFI module not built ({e}); run `python3 cml/build_cffi.py` "
                "in python/ first", allow_module_level=True)


def test_mlp_mnist_creation():
    """Test MLP-MNIST model creation without CML library."""
    from cml import zoo
    assert hasattr(zoo, 'mlp_mnist')
    assert hasattr(zoo, 'mlp_cifar10')
    assert hasattr(zoo, 'resnet18')
    assert hasattr(zoo, 'resnet34')
    assert hasattr(zoo, 'resnet50')
    assert hasattr(zoo, 'vgg11')
    assert hasattr(zoo, 'vgg16')
    assert hasattr(zoo, 'gpt2_small')
    assert hasattr(zoo, 'bert_tiny')
    assert hasattr(zoo, 'download_weights')
    print("PASS: Zoo API structure verified")


def test_distributed_api():
    """Test distributed API structure."""
    from cml import distributed
    assert hasattr(distributed, 'is_available')
    assert hasattr(distributed, 'init_process_group')
    assert hasattr(distributed, 'get_rank')
    assert hasattr(distributed, 'get_world_size')
    assert hasattr(distributed, 'is_initialized')
    assert hasattr(distributed, 'destroy_process_group')
    assert hasattr(distributed, 'barrier')
    assert hasattr(distributed, 'DistributedDataParallel')
    assert hasattr(distributed, 'PipelineParallel')
    print("PASS: Distributed API structure verified")


def test_resnet18_forward():
    """The pooled features are flattened before the classifier."""
    from cml import zoo
    model = zoo.resnet18(num_classes=10)
    model.eval()
    assert model(cml.randn([2, 3, 224, 224])).numpy().shape == (2, 10)


def test_vgg_flattens_before_classifier(monkeypatch):
    """The first linear layer of a VGG follows a Flatten."""
    from cml import zoo
    monkeypatch.setattr(zoo, "Linear", lambda *a, **k: cml.nn.Linear(1, 1))
    model = zoo.vgg11()
    kinds = [type(layer).__name__ for layer in model.layers]
    assert kinds[kinds.index("Linear") - 1] == "Flatten"


if __name__ == "__main__":
    test_mlp_mnist_creation()
    test_distributed_api()
    print("All Python tests passed!")
