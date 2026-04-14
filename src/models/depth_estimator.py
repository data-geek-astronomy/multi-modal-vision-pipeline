"""Depth estimation models using MiDaS or DPT."""
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DepthConfig:
    """Depth estimator configuration."""

    model_type: str = "DPT_Large"
    input_size: int = 384
    device: str = "cpu"


class DepthEstimator(nn.Module):
    """Depth estimator using MiDaS or DPT models."""

    def __init__(self, config: DepthConfig):
        """
        Args:
            config: DepthConfig instance.
        """
        super().__init__()
        self.config = config

        # Load model from Intel's MiDaS repo
        self.model = torch.hub.load(
            "intel-isl/MiDaS",
            config.model_type,
            pretrained=True,
        )
        self.model.eval()

        # Load transform for preprocessing
        midas_transforms = torch.hub.load(
            "intel-isl/MiDaS", "transforms"
        )

        if config.model_type == "DPT_Large":
            self.transform = midas_transforms.dpt_transform
        elif config.model_type == "DPT_Hybrid":
            self.transform = midas_transforms.dpt_transform
        else:
            self.transform = midas_transforms.small_transform

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Estimate depth maps.

        Args:
            images: Input images [B, 3, H, W] in range [0, 1] or [0, 255].

        Returns:
            Depth maps [B, 1, H, W] normalized to [0, 1].
        """
        with torch.no_grad():
            # Ensure images are in [0, 1]
            if images.max() > 1.0:
                images = images / 255.0

            # Run depth estimation
            depth_maps = self.model(images)

            # Normalize depth to [0, 1]
            batch_size = depth_maps.shape[0]
            depth_normalized = []

            for i in range(batch_size):
                depth = depth_maps[i]
                depth_min = depth.min()
                depth_max = depth.max()
                depth_norm = (depth - depth_min) / (depth_max - depth_min + 1e-8)
                depth_normalized.append(depth_norm)

            depth_normalized = torch.stack(depth_normalized, dim=0)
            depth_normalized = depth_normalized.unsqueeze(1)  # [B, 1, H, W]

        return depth_normalized

    def to_pseudo_lidar(
        self,
        depth_map: torch.Tensor,
        intrinsics: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Convert depth map to pseudo-LiDAR point cloud or voxel grid.

        Args:
            depth_map: Depth map [B, 1, H, W].
            intrinsics: Camera intrinsics [B, 3, 3] (if None, use default).

        Returns:
            Pseudo-LiDAR representation [B, C, H, W].
        """
        batch_size, _, height, width = depth_map.shape

        # Default intrinsics (can be overridden)
        if intrinsics is None:
            fx = fy = width / 2
            cx = width / 2
            cy = height / 2
        else:
            fx = intrinsics[:, 0, 0]
            fy = intrinsics[:, 1, 1]
            cx = intrinsics[:, 0, 2]
            cy = intrinsics[:, 1, 2]

        # Create coordinate grids
        yy, xx = torch.meshgrid(
            torch.arange(height, device=depth_map.device, dtype=depth_map.dtype),
            torch.arange(width, device=depth_map.device, dtype=depth_map.dtype),
            indexing="ij",
        )

        # Unproject to 3D
        X = (xx - cx) * depth_map.squeeze(1) / fx
        Y = (yy - cy) * depth_map.squeeze(1) / fy
        Z = depth_map.squeeze(1)

        # Stack as [B, 3, H, W]
        pseudo_lidar = torch.stack([X, Y, Z], dim=1)

        return pseudo_lidar
