"""Checkpoint utilities for saving/loading models and transferring weights."""
from pathlib import Path
from typing import Dict, Optional
import torch
import torch.nn as nn


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict,
    path: str,
) -> None:
    """
    Save checkpoint to disk.

    Args:
        model: Model to save.
        optimizer: Optimizer state.
        epoch: Current epoch.
        metrics: Dict of metrics to save.
        path: Output checkpoint path.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
        },
        path,
    )


def load_checkpoint(
    path: str,
    model: Optional[nn.Module] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    map_location: str = "cpu",
) -> Dict:
    """
    Load checkpoint from disk.

    IMPORTANT: Always loads to CPU first (map_location="cpu"), then .to(device)
    for MPS compatibility.

    Args:
        path: Checkpoint path.
        model: Model to load state into (optional).
        optimizer: Optimizer to load state into (optional).
        map_location: Device to load tensors to initially.

    Returns:
        Dict containing checkpoint data.
    """
    ckpt = torch.load(path, map_location=map_location)

    if model is not None:
        model.load_state_dict(ckpt["model_state_dict"])

    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    return ckpt


def transfer_backbone_weights(
    moco_checkpoint: str,
    target_model: nn.Module,
    strict: bool = False,
) -> None:
    """
    Transfer MoCo backbone weights to a downstream model.

    Strips the projection head and loads only the ResNet backbone weights
    from the MoCo query encoder into the target model's backbone.

    Args:
        moco_checkpoint: Path to MoCo checkpoint.
        target_model: Target model to inject weights into.
        strict: If True, require exact key match.
    """
    ckpt = torch.load(moco_checkpoint, map_location="cpu")

    # Extract query_encoder.backbone.* and strip the prefix
    state = {
        k.replace("query_encoder.backbone.", ""): v
        for k, v in ckpt["model_state_dict"].items()
        if "query_encoder.backbone" in k
    }

    target_model.load_state_dict(state, strict=strict)
