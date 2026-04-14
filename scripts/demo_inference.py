#!/usr/bin/env python3
"""Demo inference script."""
import argparse
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import torch

from src.inference.pipeline import MultiModalPipeline, PipelineConfig
from src.utils.device import get_device


def load_image(image_path: str) -> np.ndarray:
    """Load image from disk."""
    img = Image.open(image_path).convert("RGB")
    return np.array(img)


def visualize_results(image: np.ndarray, results: dict):
    """Visualize inference results."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Original image
    axes[0, 0].imshow(image)
    axes[0, 0].set_title("Input Image")
    axes[0, 0].axis("off")

    # Detection boxes
    ax = axes[0, 1]
    ax.imshow(image)
    boxes = results["boxes"]
    for box in boxes:
        x1, y1, x2, y2 = box
        rect = plt.Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            fill=False,
            edgecolor="green",
            linewidth=2,
        )
        ax.add_patch(rect)
    ax.set_title(f"Detections ({len(boxes)} objects)")
    ax.axis("off")

    # Segmentation
    seg = results["segmentation"]
    axes[1, 0].imshow(seg, cmap="jet")
    axes[1, 0].set_title("Segmentation Mask")
    axes[1, 0].axis("off")

    # Depth map
    depth = results["depth"]
    axes[1, 1].imshow(depth, cmap="turbo")
    axes[1, 1].set_title("Depth Map")
    axes[1, 1].axis("off")

    plt.tight_layout()
    return fig


def main(args):
    """Main demo entry point."""
    # Initialize device
    device = get_device()
    print(f"Using device: {device}")

    # Create pipeline
    config = PipelineConfig(
        detection_threshold=args.threshold,
        device=str(device),
    )
    pipeline = MultiModalPipeline(config)
    print("Loaded inference pipeline")

    # Load image
    if not args.image:
        print("No image provided. Creating a dummy image for demo...")
        image = (np.random.rand(480, 640, 3) * 255).astype(np.uint8)
    else:
        image = load_image(args.image)
        print(f"Loaded image: {args.image} ({image.shape})")

    # Run inference
    print("Running inference...")
    result = pipeline.run_single(image)

    # Print results
    print(f"\n=== Inference Results ===")
    print(f"Number of detections: {len(result['boxes'])}")
    if len(result["boxes"]) > 0:
        print(f"Bounding boxes shape: {result['boxes'].shape}")
        print(f"Class labels: {result['labels']}")
        print(f"Confidence scores: {result['scores']}")

    print(f"Segmentation shape: {result['segmentation'].shape}")
    print(f"Depth map shape: {result['depth'].shape}")
    print(f"Fused features shape: {result['fused_features'].shape}")

    # Visualize (if requested)
    if args.visualize:
        print("\nGenerating visualization...")
        fig = visualize_results(image, result)
        if args.output:
            fig.savefig(args.output, dpi=100, bbox_inches="tight")
            print(f"Saved visualization to: {args.output}")
        else:
            plt.show()

    print("\nDemo complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-modal inference demo")
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to input image",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.7,
        help="Detection confidence threshold",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Visualize results",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path for visualization",
    )

    args = parser.parse_args()
    main(args)
