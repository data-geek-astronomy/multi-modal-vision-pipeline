"""Sensor fusion module for combining RGB and depth features."""
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class FusionConfig:
    """Sensor fusion configuration."""

    rgb_feature_dim: int = 2048
    depth_feature_dim: int = 256
    fused_dim: int = 512
    use_attention: bool = True


class DepthProjection(nn.Module):
    """Projects single-channel depth to match RGB feature space."""

    def __init__(self, out_channels: int):
        """
        Args:
            out_channels: Output channel dimension.
        """
        super().__init__()
        # Expand 1 channel depth to out_channels
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project depth features."""
        return self.conv(x)


class CrossModalAttention(nn.Module):
    """Cross-modal attention between RGB and depth."""

    def __init__(self, dim: int, num_heads: int = 8):
        """
        Args:
            dim: Feature dimension.
            num_heads: Number of attention heads.
        """
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        self.head_dim = dim // num_heads

        self.query_proj = nn.Linear(dim, dim)
        self.key_proj = nn.Linear(dim, dim)
        self.value_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(
        self,
        rgb_feat: torch.Tensor,
        depth_feat: torch.Tensor,
    ) -> torch.Tensor:
        """
        Cross-modal attention: RGB as query, depth as key/value.

        Args:
            rgb_feat: RGB features [B, C, H, W].
            depth_feat: Depth features [B, C, H, W].

        Returns:
            Attended features [B, C, H, W].
        """
        batch_size, channels, height, width = rgb_feat.shape

        # Flatten spatial dimensions
        rgb_flat = rgb_feat.flatten(2).transpose(1, 2)  # [B, H*W, C]
        depth_flat = depth_feat.flatten(2).transpose(1, 2)  # [B, H*W, C]

        # Compute Q, K, V
        Q = self.query_proj(rgb_flat)  # [B, H*W, C]
        K = self.key_proj(depth_flat)  # [B, H*W, C]
        V = self.value_proj(depth_flat)  # [B, H*W, C]

        # Multi-head attention
        Q = Q.view(batch_size, height * width, self.num_heads, self.head_dim).transpose(
            1, 2
        )  # [B, num_heads, H*W, head_dim]
        K = K.view(batch_size, height * width, self.num_heads, self.head_dim).transpose(
            1, 2
        )  # [B, num_heads, H*W, head_dim]
        V = V.view(batch_size, height * width, self.num_heads, self.head_dim).transpose(
            1, 2
        )  # [B, num_heads, H*W, head_dim]

        # Attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_weights = F.softmax(scores, dim=-1)

        # Attended values
        attn_out = torch.matmul(attn_weights, V)  # [B, num_heads, H*W, head_dim]
        attn_out = attn_out.transpose(1, 2).contiguous()
        attn_out = attn_out.view(batch_size, height * width, channels)

        # Output projection
        out = self.out_proj(attn_out)  # [B, H*W, C]
        out = out.transpose(1, 2).view(batch_size, channels, height, width)

        return out


class SensorFusionNet(nn.Module):
    """Sensor fusion network combining RGB and depth."""

    def __init__(self, config: FusionConfig):
        """
        Args:
            config: FusionConfig instance.
        """
        super().__init__()
        self.config = config

        # Depth feature projection (depth is 1-channel, project to depth_feature_dim)
        self.depth_proj = DepthProjection(config.depth_feature_dim)

        # Project RGB features down to match depth features for attention
        self.rgb_proj = nn.Conv2d(config.rgb_feature_dim, config.depth_feature_dim, kernel_size=1)

        # Cross-modal attention
        if config.use_attention:
            self.attention = CrossModalAttention(config.depth_feature_dim)
            fusion_in_dim = config.depth_feature_dim + config.depth_feature_dim
        else:
            self.attention = None
            fusion_in_dim = config.depth_feature_dim + config.depth_feature_dim

        # Fusion layers
        self.fusion = nn.Sequential(
            nn.Conv2d(fusion_in_dim, config.fused_dim, kernel_size=1),
            nn.BatchNorm2d(config.fused_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(config.fused_dim, config.fused_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(config.fused_dim),
            nn.ReLU(inplace=True),
        )

    def forward(
        self,
        rgb_features: torch.Tensor,
        depth_map: torch.Tensor,
    ) -> torch.Tensor:
        """
        Fuse RGB and depth features.

        Args:
            rgb_features: RGB features [B, C_rgb, H, W].
            depth_map: Depth map [B, 1, H, W].

        Returns:
            Fused features [B, fused_dim, H, W].
        """
        # Project RGB features down to match depth dimension
        rgb_feat = self.rgb_proj(rgb_features)

        # Project depth features
        depth_feat = self.depth_proj(depth_map)

        # Resize depth features to match RGB if needed
        if depth_feat.shape[-2:] != rgb_feat.shape[-2:]:
            depth_feat = F.interpolate(
                depth_feat,
                size=rgb_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        # Cross-modal attention
        if self.attention is not None:
            depth_feat = self.attention(rgb_feat, depth_feat)

        # Concatenate and fuse
        fused = torch.cat([rgb_feat, depth_feat], dim=1)
        fused = self.fusion(fused)

        return fused
