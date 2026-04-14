"""MoCo pre-training trainer."""
from dataclasses import dataclass
from pathlib import Path
from typing import Dict
import math
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm


@dataclass
class MoCoTrainerConfig:
    """MoCo trainer configuration."""

    epochs: int = 200
    batch_size: int = 256
    lr: float = 0.03
    momentum_sgd: float = 0.9
    weight_decay: float = 1e-4
    warmup_epochs: int = 10
    save_every: int = 20
    checkpoint_dir: str = "checkpoints/moco"


class MoCoTrainer:
    """Trainer for MoCo pre-training."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        config: MoCoTrainerConfig,
        device: torch.device,
    ):
        """
        Args:
            model: MoCoEncoder model.
            train_loader: Training data loader.
            config: MoCoTrainerConfig instance.
            device: Device to train on.
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.config = config
        self.device = device

        # Optimizer: only for query encoder
        self.optimizer = optim.SGD(
            self.model.query_encoder.parameters(),
            lr=config.lr,
            momentum=config.momentum_sgd,
            weight_decay=config.weight_decay,
        )

        # Checkpoint directory
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def _get_cosine_lr(self, epoch: int) -> float:
        """
        Get learning rate with cosine annealing and warmup.

        Args:
            epoch: Current epoch.

        Returns:
            Learning rate for this epoch.
        """
        if epoch < self.config.warmup_epochs:
            # Linear warmup
            lr = self.config.lr * epoch / self.config.warmup_epochs
        else:
            # Cosine annealing
            progress = (epoch - self.config.warmup_epochs) / (
                self.config.epochs - self.config.warmup_epochs
            )
            lr = 0.5 * self.config.lr * (1 + math.cos(math.pi * progress))

        return lr

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """
        Train for one epoch.

        Args:
            epoch: Current epoch number.

        Returns:
            Dict with epoch metrics.
        """
        self.model.train()

        # Update learning rate
        current_lr = self._get_cosine_lr(epoch)
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = current_lr

        total_loss = 0.0
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")

        for batch_idx, (im_q, im_k) in enumerate(pbar):
            im_q = im_q.to(self.device)
            im_k = im_k.to(self.device)

            # Forward pass
            outputs = self.model(im_q, im_k)
            loss = outputs["loss"]

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # Update momentum encoder and queue (after optimizer step)
            with torch.no_grad():
                self.model._momentum_update_key_encoder()
                self.model._dequeue_and_enqueue(outputs["k"])

            total_loss += loss.item()
            pbar.set_postfix({"loss": loss.item(), "lr": current_lr})

        avg_loss = total_loss / len(self.train_loader)
        return {"loss": avg_loss, "lr": current_lr}

    def train(self) -> None:
        """Run full training loop."""
        print(f"Starting MoCo pre-training for {self.config.epochs} epochs...")

        for epoch in range(self.config.epochs):
            metrics = self.train_epoch(epoch)

            # Save checkpoint
            if (epoch + 1) % self.config.save_every == 0 or (epoch + 1) == self.config.epochs:
                checkpoint_path = (
                    self.checkpoint_dir / f"epoch_{epoch + 1:03d}.pt"
                )
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                        "metrics": metrics,
                    },
                    checkpoint_path,
                )
                print(f"Saved checkpoint: {checkpoint_path}")

        print("Training complete!")
