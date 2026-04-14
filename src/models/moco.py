"""MoCo (Momentum Contrast) encoder for self-supervised pre-training."""
from dataclasses import dataclass
from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


@dataclass
class MoCoConfig:
    """MoCo configuration."""

    backbone: str = "resnet50"
    feature_dim: int = 2048
    proj_dim: int = 128
    queue_size: int = 65536
    momentum: float = 0.999
    temperature: float = 0.07
    device: str = "cpu"


class ProjectionHead(nn.Module):
    """2-layer MLP projection head."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        """
        Args:
            in_dim: Input dimension.
            hidden_dim: Hidden dimension.
            out_dim: Output dimension.
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MoCoEncoder(nn.Module):
    """Momentum Contrast encoder."""

    def __init__(self, config: MoCoConfig):
        """
        Args:
            config: MoCoConfig instance.
        """
        super().__init__()
        self.config = config

        # Build backbones
        if config.backbone == "resnet50":
            backbone = models.resnet50(pretrained=True)
            # Remove classification head
            self.backbone = nn.Sequential(*list(backbone.children())[:-1])
        else:
            raise ValueError(f"Unknown backbone: {config.backbone}")

        # Query encoder: backbone + projection head
        self.query_encoder = nn.Sequential(
            self.backbone,
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            ProjectionHead(config.feature_dim, config.feature_dim, config.proj_dim),
        )

        # Key encoder: copy architecture of query encoder, updated via momentum
        backbone_key = models.resnet50(pretrained=True)
        backbone_key = nn.Sequential(*list(backbone_key.children())[:-1])

        self.key_encoder = nn.Sequential(
            backbone_key,
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            ProjectionHead(config.feature_dim, config.feature_dim, config.proj_dim),
        )

        # Initialize key encoder with same weights as query
        for p_q, p_k in zip(
            self.query_encoder.parameters(), self.key_encoder.parameters()
        ):
            p_k.data.copy_(p_q.data)
            p_k.requires_grad = False

        # Queue: register as buffer (moved with .to(device), in state_dict)
        self.register_buffer(
            "queue",
            F.normalize(torch.randn(config.proj_dim, config.queue_size), dim=0),
        )
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    def forward(
        self, im_q: torch.Tensor, im_k: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for MoCo.

        Args:
            im_q: Query images [B, 3, H, W].
            im_k: Key images [B, 3, H, W].

        Returns:
            Dict with 'loss', 'q', 'k', 'queue'.
        """
        # Get query features
        q = F.normalize(self.query_encoder(im_q), dim=1)

        # Get key features (no grad)
        with torch.no_grad():
            self._momentum_update_key_encoder()
            k = F.normalize(self.key_encoder(im_k), dim=1)

        # Compute InfoNCE loss
        l_pos = torch.einsum("nc,nc->n", q, k).unsqueeze(-1)  # [N, 1]
        l_neg = torch.einsum("nc,ck->nk", q, self.queue.clone().detach())  # [N, K]

        logits = torch.cat([l_pos, l_neg], dim=1) / self.config.temperature
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=q.device)

        loss = F.cross_entropy(logits, labels)

        # Update queue
        self._dequeue_and_enqueue(k)

        return {
            "loss": loss,
            "q": q,
            "k": k,
            "queue": self.queue.clone().detach(),
        }

    @torch.no_grad()
    def _momentum_update_key_encoder(self) -> None:
        """Update key encoder via EMA momentum."""
        for p_q, p_k in zip(
            self.query_encoder.parameters(), self.key_encoder.parameters()
        ):
            p_k.data = (
                self.config.momentum * p_k.data
                + (1 - self.config.momentum) * p_q.data
            )

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys: torch.Tensor) -> None:
        """
        Update the feature queue.

        Args:
            keys: Key features [B, D].
        """
        batch_size = keys.shape[0]

        ptr = int(self.queue_ptr)
        if ptr + batch_size <= self.config.queue_size:
            # Simple case: no wrap around
            self.queue[:, ptr : ptr + batch_size] = keys.T
        else:
            # Wrap around case
            remaining = self.config.queue_size - ptr
            self.queue[:, ptr:] = keys[:remaining].T
            self.queue[:, : batch_size - remaining] = keys[remaining:].T

        # Update pointer
        ptr = (ptr + batch_size) % self.config.queue_size
        self.queue_ptr[0] = ptr

    def get_backbone(self) -> nn.Module:
        """
        Get the backbone for downstream transfer.

        Returns:
            The query encoder backbone (without projection head).
        """
        return self.query_encoder[0]  # Return just the ResNet backbone
