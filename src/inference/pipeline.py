"""Multi-modal inference pipeline."""
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..models.detr import DETRWrapper, DETRConfig
from ..models.deeplab import DeepLabV3Plus, DeepLabConfig
from ..models.depth_estimator import DepthEstimator, DepthConfig
from ..models.sensor_fusion import SensorFusionNet, FusionConfig
from ..models.dann import DANNModel, DANNConfig
from ..data.augmentations import get_inference_transform


@dataclass
class PipelineConfig:
    """Inference pipeline configuration."""

    detr_checkpoint: Optional[str] = None
    deeplab_checkpoint: Optional[str] = None
    depth_checkpoint: Optional[str] = None
    fusion_checkpoint: Optional[str] = None
    dann_checkpoint: Optional[str] = None
    detection_threshold: float = 0.7
    device: str = "cpu"
    batch_size: int = 4


class MultiModalPipeline:
    """Multi-modal inference pipeline."""

    def __init__(self, config: PipelineConfig):
        """
        Args:
            config: PipelineConfig instance.
        """
        self.config = config
        self.device = torch.device(config.device)

        # Load models
        self.detr = DETRWrapper(DETRConfig(device=str(self.device))).to(self.device)
        self.deeplab = DeepLabV3Plus(DeepLabConfig(device=str(self.device))).to(
            self.device
        )
        self.depth_estimator = DepthEstimator(DepthConfig(device=str(self.device))).to(
            self.device
        )
        self.fusion = SensorFusionNet(FusionConfig()).to(self.device)

        # Load checkpoints if provided
        if config.detr_checkpoint:
            ckpt = torch.load(config.detr_checkpoint, map_location=self.device)
            self.detr.load_state_dict(ckpt.get("model_state_dict", ckpt))
        if config.deeplab_checkpoint:
            ckpt = torch.load(config.deeplab_checkpoint, map_location=self.device)
            self.deeplab.load_state_dict(ckpt.get("model_state_dict", ckpt))
        if config.fusion_checkpoint:
            ckpt = torch.load(config.fusion_checkpoint, map_location=self.device)
            self.fusion.load_state_dict(ckpt.get("model_state_dict", ckpt))

        # Set all models to eval mode
        self.detr.eval()
        self.deeplab.eval()
        self.depth_estimator.eval()
        self.fusion.eval()

        # Preprocessing transform
        self.transform = get_inference_transform()

    @torch.inference_mode()
    def run(
        self,
        images: List[np.ndarray],
        depth_maps: Optional[List[np.ndarray]] = None,
    ) -> List[Dict]:
        """
        Main inference entry point.

        Args:
            images: List of RGB numpy arrays [H, W, 3] in [0, 255].
            depth_maps: Optional list of pre-computed depth maps [H, W].

        Returns:
            List of result dicts with detection, segmentation, depth, fusion.
        """
        results = []

        # Process in batches
        for batch_start in range(0, len(images), self.config.batch_size):
            batch_end = min(batch_start + self.config.batch_size, len(images))
            batch_indices = list(range(batch_start, batch_end))

            batch_imgs = []
            batch_original_sizes = []

            for idx in batch_indices:
                img = images[idx]
                if img.dtype != np.float32:
                    img = img.astype(np.float32)
                if img.max() > 1.0:
                    img = img / 255.0

                batch_original_sizes.append((img.shape[0], img.shape[1]))

                # Apply preprocessing
                transformed = self.transform(image=img)
                batch_imgs.append(transformed["image"])

            # Stack batch
            pixel_values = torch.stack(batch_imgs).to(self.device)

            # Run detection
            with torch.inference_mode():
                det_outputs = self.detr(pixel_values)
                det_results = self.detr.postprocess(det_outputs, batch_original_sizes)

            # Run segmentation
            with torch.inference_mode():
                seg_outputs = self.deeplab(pixel_values)
                seg_masks = seg_outputs["out"].argmax(dim=1).cpu().numpy()

            # Run depth estimation or use provided
            if depth_maps is not None:
                batch_depth_maps = []
                for idx in batch_indices:
                    depth = depth_maps[idx]
                    if depth.max() > 1.0:
                        depth = depth / depth.max()
                    # Resize to match image size
                    h, w = batch_original_sizes[idx - batch_start]
                    depth_resized = F.interpolate(
                        torch.from_numpy(depth).unsqueeze(0).unsqueeze(0).float(),
                        size=(h, w),
                        mode="bilinear",
                        align_corners=False,
                    )
                    batch_depth_maps.append(depth_resized.squeeze())
                depth_maps_batch = torch.stack(batch_depth_maps).to(self.device)
            else:
                with torch.inference_mode():
                    depth_maps_batch = self.depth_estimator(pixel_values)

            # Run sensor fusion
            with torch.inference_mode():
                # Get backbone features for fusion
                # For simplicity, use a minimal feature extraction
                fused_features = self.fusion(pixel_values[:, :3], depth_maps_batch)

            # Collect results
            for i, (det_result, seg_mask, depth_map) in enumerate(
                zip(det_results, seg_masks, depth_maps_batch)
            ):
                result = {
                    "boxes": det_result["boxes"],
                    "labels": det_result["labels"],
                    "scores": det_result["scores"],
                    "segmentation": seg_mask,
                    "depth": depth_map.cpu().numpy(),
                    "fused_features": fused_features[i].cpu().numpy(),
                }

                results.append(result)

        return results

    def run_single(
        self,
        image: np.ndarray,
        depth_map: Optional[np.ndarray] = None,
    ) -> Dict:
        """
        Run inference on a single image.

        Args:
            image: RGB numpy array [H, W, 3].
            depth_map: Optional depth map [H, W].

        Returns:
            Result dict.
        """
        results = self.run([image], [depth_map] if depth_map is not None else None)
        return results[0]
