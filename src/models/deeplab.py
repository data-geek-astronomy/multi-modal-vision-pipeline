"""DeepLabV3+ wrapper for semantic segmentation."""
from dataclasses import dataclass
from typing import Dict, Optional
import torch
import torch.nn as nn
import torchvision.models as models


@dataclass
class DeepLabConfig:
    """DeepLabV3+ configuration."""

    pretrained: bool = True
    num_classes: int = 19
    output_stride: int = 16
    device: str = "cpu"


class DeepLabV3Plus(nn.Module):
    """Wrapper for torchvision DeepLabV3+ model."""

    def __init__(self, config: DeepLabConfig):
        """
        Args:
            config: DeepLabConfig instance.
        """
        super().__init__()
        self.config = config

        # Load pretrained DeepLabV3+ with ResNet-101 backbone
        # Note: pretrained weights are for 21 classes (COCO+VOC), so we load
        # without pretrained weights if num_classes != 21
        self.model = models.segmentation.deeplabv3_resnet101(
            pretrained=(config.pretrained and config.num_classes == 21),
            num_classes=config.num_classes,
        )

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: Input images [B, 3, H, W].
            return_aux: If True, return auxiliary decoder output.

        Returns:
            Dict with 'out' (main output) and optional 'aux' (auxiliary output).
        """
        outputs = self.model(x)

        result = {"out": outputs["out"]}

        if return_aux and "aux" in outputs:
            result["aux"] = outputs["aux"]

        return result

    def get_backbone_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get intermediate features from backbone.

        Args:
            x: Input images [B, 3, H, W].

        Returns:
            Backbone features.
        """
        # Extract features before the ASPP module
        features = self.model.backbone(x)
        return features

    def freeze_backbone(self) -> None:
        """Freeze backbone parameters."""
        for param in self.model.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        """Unfreeze backbone parameters."""
        for param in self.model.backbone.parameters():
            param.requires_grad = True
