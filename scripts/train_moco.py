#!/usr/bin/env python3
"""MoCo self-supervised pre-training script."""
import argparse
import os
from pathlib import Path
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
from omegaconf import OmegaConf

from src.models.moco import MoCoEncoder, MoCoConfig
from src.data.augmentations import get_moco_augmentation
from src.training.moco_trainer import MoCoTrainer, MoCoTrainerConfig
from src.utils.device import get_device

MOCO_MODEL_KEYS = {
    "backbone",
    "feature_dim",
    "proj_dim",
    "queue_size",
    "momentum",
    "temperature",
    "device",
}

MOCO_TRAINER_KEYS = {
    "epochs",
    "batch_size",
    "lr",
    "momentum_sgd",
    "weight_decay",
    "warmup_epochs",
    "save_every",
    "checkpoint_dir",
}


def create_dummy_dataset(size: int = 1000, batch_size: int = 32):
    """Create a dummy dataset for testing."""
    images = torch.randn(size, 3, 224, 224)
    dataset = TensorDataset(images, images)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    return loader


def main(args):
    """Main training entry point."""
    # Load config
    if args.config:
        cfg = OmegaConf.load(args.config)
    else:
        cfg = OmegaConf.create({
            "moco": {
                "backbone": "resnet50",
                "feature_dim": 2048,
                "proj_dim": 128,
                "queue_size": 65536,
                "momentum": 0.999,
                "temperature": 0.07,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": 0.03,
                "warmup_epochs": 10,
                "save_every": 20,
                "checkpoint_dir": args.output,
            }
        })

    # Device
    device = get_device()
    print(f"Using device: {device}")

    # Create model config from relevant keys only.
    moco_cfg_dict = OmegaConf.to_container(cfg.moco, resolve=True)
    model_cfg = {k: v for k, v in moco_cfg_dict.items() if k in MOCO_MODEL_KEYS}
    trainer_cfg = {k: v for k, v in moco_cfg_dict.items() if k in MOCO_TRAINER_KEYS}

    # Create model
    moco_config = MoCoConfig(**model_cfg)
    model = MoCoEncoder(moco_config)
    print(f"Created MoCoEncoder with backbone: {moco_config.backbone}")

    # Create dataset
    if args.data_root and os.path.exists(args.data_root):
        # Load real images (e.g., ImageNet)
        transform = get_moco_augmentation(224)
        dataset = datasets.ImageFolder(args.data_root, transform=transform)
        train_loader = DataLoader(
            dataset,
            batch_size=cfg.moco.batch_size,
            shuffle=True,
            num_workers=4,
        )
        print(f"Loaded dataset from {args.data_root}: {len(dataset)} images")
    else:
        # Use dummy data for testing
        train_loader = create_dummy_dataset(
            size=100,
            batch_size=cfg.moco.batch_size,
        )
        print("Using dummy dataset (100 random images)")

    # Create trainer
    trainer_config = MoCoTrainerConfig(**trainer_cfg)
    trainer = MoCoTrainer(model, train_loader, trainer_config, device)
    print(f"Starting training for {trainer_config.epochs} epochs...")

    # Train
    trainer.train()

    print("Training complete!")
    print(f"Checkpoints saved to: {trainer_config.checkpoint_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MoCo pre-training")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/moco.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default=None,
        help="Path to ImageNet/image directory",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="checkpoints/moco",
        help="Output checkpoint directory",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=200,
        help="Number of epochs",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=256,
        help="Batch size",
    )

    args = parser.parse_args()
    main(args)
