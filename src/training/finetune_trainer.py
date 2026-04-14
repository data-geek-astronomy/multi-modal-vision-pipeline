"""Multi-task fine-tuning trainer."""
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from .losses import MultiTaskLoss


@dataclass
class FinetuneConfig:
    """Fine-tuning configuration."""

    epochs: int = 30
    batch_size: int = 16
    lr_backbone: float = 1e-5
    lr_heads: float = 1e-4
    freeze_backbone_epochs: int = 5
    gradient_clip_norm: float = 0.1
    checkpoint_dir: str = "checkpoints/finetune"


class FinetuneTrainer:
    """Trainer for multi-task fine-tuning."""

    def __init__(
        self,
        model: nn.Module,
        detection_loader: DataLoader,
        segmentation_loader: DataLoader,
        depth_loader: DataLoader,
        config: FinetuneConfig,
        device: torch.device,
    ):
        """
        Args:
            model: MultiTaskModel instance.
            detection_loader: Detection dataset loader.
            segmentation_loader: Segmentation dataset loader.
            depth_loader: Depth estimation dataset loader.
            config: FinetuneConfig instance.
            device: Device to train on.
        """
        self.model = model.to(device)
        self.detection_loader = detection_loader
        self.segmentation_loader = segmentation_loader
        self.depth_loader = depth_loader
        self.config = config
        self.device = device

        # Multi-task loss with learnable weights
        self.loss_fn = MultiTaskLoss(num_tasks=3)

        # Optimizer
        self.optimizer = optim.Adam(self.model.parameters(), lr=config.lr_heads)

        # Checkpoint directory
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """
        Train for one epoch.

        Args:
            epoch: Current epoch number.

        Returns:
            Dict with epoch metrics.
        """
        self.model.train()

        # Phase 1: freeze backbone for first few epochs
        if epoch < self.config.freeze_backbone_epochs:
            self.model.freeze_backbone()
        else:
            self.model.unfreeze_backbone()
            # Reduce learning rate for backbone
            for param_group in self.optimizer.param_groups:
                if "backbone" in str(param_group["params"]):
                    param_group["lr"] = self.config.lr_backbone

        total_loss = 0.0
        pbar = tqdm(
            zip(self.detection_loader, self.segmentation_loader, self.depth_loader),
            total=min(
                len(self.detection_loader),
                len(self.segmentation_loader),
                len(self.depth_loader),
            ),
            desc=f"Epoch {epoch}",
        )

        for det_batch, seg_batch, depth_batch in pbar:
            # Unpack batches
            det_images = det_batch["images"].to(self.device)
            det_boxes = det_batch["boxes"].to(self.device)
            det_labels = det_batch["labels"].to(self.device)

            seg_images = seg_batch["images"].to(self.device)
            seg_masks = seg_batch["masks"].to(self.device)

            depth_images = depth_batch["images"].to(self.device)
            depth_maps = depth_batch["depths"].to(self.device)

            # Forward pass for each task
            det_out = self.model(det_images)
            seg_out = self.model(seg_images)
            depth_out = self.model(depth_images)

            # Task losses
            # Detection loss (DETR's built-in loss)
            det_loss = det_out["detections"].get("loss", torch.tensor(0.0, device=self.device))

            # Segmentation loss
            seg_logits = seg_out["segmentation"]
            seg_loss = torch.nn.functional.cross_entropy(seg_logits, seg_masks)

            # Depth loss
            depth_pred = depth_out["depth"]
            depth_loss = torch.nn.functional.mse_loss(depth_pred, depth_maps)

            # Multi-task loss with uncertainty weighting
            total_loss_val = self.loss_fn(det_loss, seg_loss, depth_loss)

            # Backward pass
            self.optimizer.zero_grad()
            total_loss_val.backward()

            # Gradient clipping
            if self.config.gradient_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.gradient_clip_norm,
                )

            self.optimizer.step()

            total_loss += total_loss_val.item()
            pbar.set_postfix({"loss": total_loss_val.item()})

        avg_loss = total_loss / min(
            len(self.detection_loader),
            len(self.segmentation_loader),
            len(self.depth_loader),
        )

        return {"loss": avg_loss}

    def train(self) -> None:
        """Run full training loop."""
        print(f"Starting fine-tuning for {self.config.epochs} epochs...")

        best_loss = float("inf")

        for epoch in range(self.config.epochs):
            metrics = self.train_epoch(epoch)

            # Save best checkpoint
            if metrics["loss"] < best_loss:
                best_loss = metrics["loss"]
                checkpoint_path = self.checkpoint_dir / "best.pt"
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": self.model.state_dict(),
                        "metrics": metrics,
                    },
                    checkpoint_path,
                )
                print(f"Saved best checkpoint: {checkpoint_path}")

            # Periodic checkpoint
            if (epoch + 1) % 5 == 0:
                checkpoint_path = self.checkpoint_dir / f"epoch_{epoch + 1:03d}.pt"
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": self.model.state_dict(),
                        "metrics": metrics,
                    },
                    checkpoint_path,
                )

        print("Training complete!")
