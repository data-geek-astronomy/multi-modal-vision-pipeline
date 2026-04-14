"""DETR (Detection Transformer) wrapper for object detection."""
from dataclasses import dataclass
from typing import Dict, List, Optional
import torch
import torch.nn as nn
from transformers import DetrForObjectDetection, DetrImageProcessor


@dataclass
class DETRConfig:
    """DETR configuration."""

    model_name: str = "facebook/detr-resnet-50"
    num_labels: int = 91
    confidence_threshold: float = 0.7
    device: str = "cpu"


class DETRWrapper(nn.Module):
    """Wrapper for HuggingFace DETR model."""

    def __init__(self, config: DETRConfig):
        """
        Args:
            config: DETRConfig instance.
        """
        super().__init__()
        self.config = config

        # Load pretrained DETR
        self.model = DetrForObjectDetection.from_pretrained(
            config.model_name,
            num_labels=config.num_labels,
            ignore_mismatched_sizes=True,
        )
        self.image_processor = DetrImageProcessor.from_pretrained(config.model_name)

    def forward(
        self,
        pixel_values: torch.Tensor,
        pixel_mask: Optional[torch.Tensor] = None,
        labels: Optional[Dict] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            pixel_values: Input images [B, 3, H, W].
            pixel_mask: Optional attention mask.
            labels: Optional target annotations for training.

        Returns:
            Dict with 'logits', 'pred_boxes', and optional 'loss'.
        """
        outputs = self.model(
            pixel_values=pixel_values,
            pixel_mask=pixel_mask,
            labels=labels,
        )

        return {
            "logits": outputs.logits,
            "pred_boxes": outputs.pred_boxes,
            "loss": outputs.loss if hasattr(outputs, "loss") else None,
        }

    def postprocess(
        self,
        outputs: Dict[str, torch.Tensor],
        target_sizes: List[tuple],
    ) -> List[Dict]:
        """
        Post-process model outputs to get final detections.

        Args:
            outputs: Model outputs with 'logits' and 'pred_boxes'.
            target_sizes: List of (height, width) for each image.

        Returns:
            List of detection dicts with 'boxes', 'labels', 'scores'.
        """
        logits = outputs["logits"]
        boxes = outputs["pred_boxes"]

        results = []
        for logits_i, boxes_i, (height, width) in zip(logits, boxes, target_sizes):
            # Get class probabilities
            probs = torch.nn.functional.softmax(logits_i, dim=-1)

            # Filter by confidence threshold (exclude background class 0)
            scores, labels = probs.max(dim=-1)
            keep = (scores > self.config.confidence_threshold) & (labels > 0)

            scores = scores[keep]
            labels = labels[keep]
            boxes_i = boxes_i[keep]

            # Convert boxes from [0, 1] to pixel coordinates
            boxes_i = boxes_i * torch.tensor(
                [width, height, width, height],
                device=boxes_i.device,
                dtype=boxes_i.dtype,
            )

            # Convert from cx, cy, w, h to x1, y1, x2, y2
            boxes_i[:, 0] = boxes_i[:, 0] - boxes_i[:, 2] / 2
            boxes_i[:, 1] = boxes_i[:, 1] - boxes_i[:, 3] / 2
            boxes_i[:, 2] = boxes_i[:, 0] + boxes_i[:, 2]
            boxes_i[:, 3] = boxes_i[:, 1] + boxes_i[:, 3]

            results.append(
                {
                    "boxes": boxes_i.cpu().numpy(),
                    "labels": labels.cpu().numpy(),
                    "scores": scores.cpu().numpy(),
                }
            )

        return results

    def load_backbone_weights(self, state_dict: dict) -> None:
        """
        Load MoCo backbone weights into DETR backbone.

        Args:
            state_dict: State dict with backbone weights.
        """
        # DETR's backbone: model.backbone
        filtered_state = {}
        for k, v in state_dict.items():
            if k.startswith("backbone."):
                filtered_state[k] = v

        self.model.backbone.load_state_dict(filtered_state, strict=False)
