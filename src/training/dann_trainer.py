"""DANN domain-adversarial training."""
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional
import math
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from itertools import cycle
from tqdm import tqdm
from .losses import DANNLoss
from ..models.dann import compute_alpha


@dataclass
class DANNTrainerConfig:
    """DANN trainer configuration."""

    epochs: int = 50
    batch_size: int = 32
    lr_feature: float = 1e-4
    lr_classifier: float = 1e-3
    lr_domain: float = 1e-3
    alpha_max: float = 1.0
    source_dataset: str = "coco"
    target_dataset: str = "cityscapes"
    checkpoint_dir: str = "checkpoints/dann"


class DANNTrainer:
    """Trainer for DANN domain-adversarial training."""

    def __init__(
        self,
        model: nn.Module,
        source_loader: DataLoader,
        target_loader: DataLoader,
        config: DANNTrainerConfig,
        device: torch.device,
    ):
        """
        Args:
            model: DANNModel instance.
            source_loader: Source domain data loader.
            target_loader: Target domain data loader.
            config: DANNTrainerConfig instance.
            device: Device to train on.
        """
        self.model = model.to(device)
        self.source_loader = source_loader
        self.target_loader = target_loader
        self.config = config
        self.device = device

        # Separate optimizers for different learning rates
        self.optimizer_feature = optim.Adam(
            self.model.feature_extractor.parameters(),
            lr=config.lr_feature,
        )
        self.optimizer_task = optim.Adam(
            self.model.task_head.parameters(),
            lr=config.lr_classifier,
        )
        self.optimizer_domain = optim.Adam(
            self.model.domain_classifier.parameters(),
            lr=config.lr_domain,
        )

        # Loss function
        self.loss_fn = DANNLoss()

        # Checkpoint directory
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def train_epoch(
        self,
        epoch: int,
    ) -> Dict[str, float]:
        """
        Train for one epoch.

        Args:
            epoch: Current epoch number.

        Returns:
            Dict with epoch metrics.
        """
        self.model.train()

        total_steps = len(self.source_loader)
        total_loss = 0.0
        total_task_loss = 0.0
        total_domain_loss = 0.0

        pbar = tqdm(self.source_loader, desc=f"Epoch {epoch}")

        # Cycle target loader if it's shorter
        target_iter = cycle(self.target_loader)

        for step, (src_batch) in enumerate(pbar):
            tgt_batch = next(target_iter)

            # Unpack batches
            src_images = src_batch[0].to(self.device)
            src_labels = src_batch[1].to(self.device) if len(src_batch) > 1 else None

            tgt_images = tgt_batch[0].to(self.device)

            # Compute alpha for gradient reversal
            current_step = epoch * total_steps + step
            total_training_steps = self.config.epochs * total_steps
            alpha = compute_alpha(current_step, total_training_steps)

            # Forward pass
            src_out = self.model(src_images, alpha=alpha, return_domain=True)
            tgt_out = self.model(tgt_images, alpha=alpha, return_domain=True)

            # Compute losses
            if src_labels is None:
                # Assume labels are in second position
                src_labels = src_batch[1].to(self.device)

            losses = self.loss_fn(
                task_logits=src_out["task_logits"],
                task_labels=src_labels,
                src_domain_logits=src_out["domain_logits"],
                tgt_domain_logits=tgt_out["domain_logits"],
            )

            total_loss_val = losses["total"]

            # Backward pass
            self.optimizer_feature.zero_grad()
            self.optimizer_task.zero_grad()
            self.optimizer_domain.zero_grad()

            total_loss_val.backward()

            self.optimizer_feature.step()
            self.optimizer_task.step()
            self.optimizer_domain.step()

            total_loss += total_loss_val.item()
            total_task_loss += losses["task"].item()
            total_domain_loss += (
                losses["src_domain"].item() + losses["tgt_domain"].item()
            )

            pbar.set_postfix({
                "loss": total_loss_val.item(),
                "task": losses["task"].item(),
                "domain": (losses["src_domain"].item() + losses["tgt_domain"].item()),
                "alpha": alpha,
            })

        avg_loss = total_loss / len(self.source_loader)
        avg_task_loss = total_task_loss / len(self.source_loader)
        avg_domain_loss = total_domain_loss / len(self.source_loader)

        return {
            "loss": avg_loss,
            "task_loss": avg_task_loss,
            "domain_loss": avg_domain_loss,
        }

    def train(self) -> None:
        """Run full training loop."""
        print(f"Starting DANN training for {self.config.epochs} epochs...")

        best_loss = float("inf")

        for epoch in range(self.config.epochs):
            metrics = self.train_epoch(epoch)

            # Save best checkpoint
            if metrics["loss"] < best_loss:
                best_loss = metrics["loss"]
                checkpoint_path = self.checkpoint_dir / "dann_best.pt"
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
            if (epoch + 1) % 10 == 0:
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
