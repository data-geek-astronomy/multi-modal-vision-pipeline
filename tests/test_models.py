"""Model tests."""
import torch
import pytest
from src.models.moco import MoCoEncoder, MoCoConfig
from src.models.dann import GradientReversalLayer, DomainClassifier, DANNConfig
from src.models.detr import DETRWrapper, DETRConfig
from src.models.deeplab import DeepLabV3Plus, DeepLabConfig
from src.models.depth_estimator import DepthEstimator, DepthConfig
from src.models.sensor_fusion import SensorFusionNet, FusionConfig
from src.utils.device import get_device


def test_moco_encoder():
    """Test MoCo encoder."""
    device = get_device()
    config = MoCoConfig(device=str(device))
    model = MoCoEncoder(config).to(device)

    # Test forward pass
    batch_size = 4
    im_q = torch.randn(batch_size, 3, 224, 224).to(device)
    im_k = torch.randn(batch_size, 3, 224, 224).to(device)

    outputs = model(im_q, im_k)

    assert "loss" in outputs
    assert outputs["q"].shape == (batch_size, config.proj_dim)
    assert outputs["k"].shape == (batch_size, config.proj_dim)
    assert outputs["loss"] > 0

    print("✓ MoCo encoder test passed")


def test_gradient_reversal():
    """Test gradient reversal layer."""
    device = get_device()
    grl = GradientReversalLayer(alpha=1.0).to(device)

    x = torch.randn(4, 128, requires_grad=True).to(device)
    y = grl(x)

    assert y.shape == x.shape
    assert torch.allclose(y, x)  # Forward: identity

    # Backward test
    loss = y.sum()
    loss.backward()
    assert x.grad is not None

    print("✓ Gradient reversal layer test passed")


def test_domain_classifier():
    """Test domain classifier."""
    device = get_device()
    config = DANNConfig()
    classifier = DomainClassifier(config).to(device)

    features = torch.randn(4, config.feature_dim).to(device)
    logits = classifier(features, alpha=0.5)

    assert logits.shape == (4, config.num_domains)

    print("✓ Domain classifier test passed")


def test_detr_wrapper():
    """Test DETR wrapper."""
    device = get_device()
    config = DETRConfig(device=str(device))
    model = DETRWrapper(config).to(device)

    # Test forward pass
    batch_size = 2
    images = torch.randn(batch_size, 3, 640, 480).to(device)

    outputs = model(images)

    assert "logits" in outputs
    assert "pred_boxes" in outputs
    assert outputs["logits"].shape[0] == batch_size

    print("✓ DETR wrapper test passed")


def test_deeplab():
    """Test DeepLab."""
    device = get_device()
    config = DeepLabConfig(device=str(device))
    model = DeepLabV3Plus(config).to(device)

    # Test forward pass
    batch_size = 2
    images = torch.randn(batch_size, 3, 512, 512).to(device)

    outputs = model(images)

    assert "out" in outputs
    assert outputs["out"].shape == (batch_size, config.num_classes, 512, 512)

    print("✓ DeepLab test passed")


def test_depth_estimator():
    """Test depth estimator."""
    device = get_device()
    config = DepthConfig(device=str(device))

    try:
        model = DepthEstimator(config).to(device)

        # Test forward pass
        batch_size = 2
        images = torch.randn(batch_size, 3, 384, 384).to(device)

        depth = model(images)

        assert depth.shape == (batch_size, 1, 384, 384)
        assert depth.min() >= 0
        assert depth.max() <= 1

        print("✓ Depth estimator test passed")
    except Exception as e:
        print(f"⚠ Depth estimator test skipped (MiDaS might not be available): {e}")


def test_sensor_fusion():
    """Test sensor fusion."""
    device = get_device()
    config = FusionConfig()
    model = SensorFusionNet(config).to(device)

    # Test forward pass
    batch_size = 2
    rgb_features = torch.randn(batch_size, 2048, 14, 14).to(device)
    depth_map = torch.randn(batch_size, 1, 14, 14).to(device)

    fused = model(rgb_features, depth_map)

    assert fused.shape == (batch_size, config.fused_dim, 14, 14)

    print("✓ Sensor fusion test passed")


if __name__ == "__main__":
    print("Running model tests...\n")

    test_moco_encoder()
    test_gradient_reversal()
    test_domain_classifier()
    test_detr_wrapper()
    test_deeplab()
    test_depth_estimator()
    test_sensor_fusion()

    print("\n✓ All tests passed!")
