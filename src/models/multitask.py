"""Multi-task model combining detection, segmentation, and depth estimation."""
from dataclasses import dataclass
from typing import Dict, Optional
import torch
import torch.nn as nn
import torchvision.models as models
from .detr import DETRWrapper, DETRConfig
from .deeplab import DeepLabV3Plus, DeepLabConfig
from .depth_estimator import DepthEstimator, DepthConfig
from .sensor_fusion import SensorFusionNet, FusionConfig


@dataclass
class MultiTaskConfig:
    """Multi-task model configuration."""

    backbone: str = "resnet50"
    pretrained_backbone_path: Optional[str] = None
    detection_num_classes: int = 91
    segmentation_num_classes: int = 19
    enable_depth: bool = True
    enable_fusion: bool = True


class MultiTaskModel(nn.Module):
    """Multi-task model with shared backbone."""

    def __init__(self, config: MultiTaskConfig):
        """
        Args:
            config: MultiTaskConfig instance.
        """
        super().__init__()
        self.config = config

        # Build backbone
        if config.backbone == "resnet50":
            backbone = models.resnet50(pretrained=True)
            self.shared_backbone = nn.Sequential(
                *list(backbone.children())[:-1]
            )  # Remove classification head
        else:
            raise ValueError(f"Unknown backbone: {config.backbone}")

        # Load pretrained MoCo weights if provided
        if config.pretrained_backbone_path:
            from ..utils.checkpoint import transfer_backbone_weights
            transfer_backbone_weights(config.pretrained_backbone_path, self)

        # Task-specific heads
        detr_config = DETRConfig(num_labels=config.detection_num_classes)
        self.detr_head = DETRWrapper(detr_config)

        deeplab_config = DeepLabConfig(num_classes=config.segmentation_num_classes)
        self.deeplab_head = DeepLabV3Plus(deeplab_config)

        # Depth estimation
        if config.enable_depth:
            depth_config = DepthConfig()
            self.depth_head = DepthEstimator(depth_config)

        # Sensor fusion
        if config.enable_fusion:
            fusion_config = FusionConfig()
            self.fusion_module = SensorFusionNet(fusion_config)

    def forward(
        self,
        images: torch.Tensor,
        depth_map: Optional[torch.Tensor] = None,
        return_all: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through all heads.

        Args:
            images: Input images [B, 3, H, W].
            depth_map: Optional pre-computed depth map [B, 1, H, W].
            return_all: If True, return all outputs; otherwise minimal set.

        Returns:
            Dict with 'detections', 'segmentation', 'depth', 'fused_features'.
        """
        # Shared backbone
        backbone_features = self.shared_backbone(images)
        backbone_features_flat = backbone_features.view(backbone_features.size(0), -1)

        outputs = {}

        # Detection head
        detection_out = self.detr_head(images)
        if return_all:
            outputs["detections"] = detection_out

        # Segmentation head
        seg_out = self.deeplab_head(images)
        if return_all:
            outputs["segmentation"] = seg_out["out"]

        # Depth estimation
        if self.config.enable_depth:
            if depth_map is None:
                depth_map = self.depth_head(images)
            outputs["depth"] = depth_map

        # Sensor fusion
        if self.config.enable_fusion and "depth" in outputs:
            fused_features = self.fusion_module(
                backbone_features, outputs["depth"]
            )
            outputs["fused_features"] = fused_features

        return outputs

    def freeze_backbone(self) -> None:
        """Freeze shared backbone."""
        for param in self.shared_backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        """Unfreeze shared backbone."""
        for param in self.shared_backbone.parameters():
            param.requires_grad = True

    def load_backbone_weights(self, state_dict: dict) -> None:
        """
        Load MoCo backbone weights into shared backbone.

        Args:
            state_dict: State dict with backbone weights.
        """
        filtered_state = {}
        for k, v in state_dict.items():
            # Remove any prefix and load into shared_backbone
            new_key = k
            if "query_encoder.backbone." in k:
                new_key = k.replace("query_encoder.backbone.", "")
            filtered_state[new_key] = v

        self.shared_backbone.load_state_dict(filtered_state, strict=False)
