"""Metric computation utilities."""
from typing import List, Dict, Optional
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, accuracy_score
from scipy.optimize import linear_sum_assignment


def compute_iou(pred_boxes: np.ndarray, target_boxes: np.ndarray) -> np.ndarray:
    """
    Compute Intersection-over-Union between predicted and target boxes.

    Args:
        pred_boxes: [N, 4] array of (x1, y1, x2, y2) format.
        target_boxes: [M, 4] array of (x1, y1, x2, y2) format.

    Returns:
        [N, M] array of IoU values.
    """
    # Compute areas
    pred_area = (pred_boxes[:, 2] - pred_boxes[:, 0]) * (
        pred_boxes[:, 3] - pred_boxes[:, 1]
    )
    target_area = (target_boxes[:, 2] - target_boxes[:, 0]) * (
        target_boxes[:, 3] - target_boxes[:, 1]
    )

    # Compute intersections
    x1 = np.maximum(pred_boxes[:, np.newaxis, 0], target_boxes[np.newaxis, :, 0])
    y1 = np.maximum(pred_boxes[:, np.newaxis, 1], target_boxes[np.newaxis, :, 1])
    x2 = np.minimum(pred_boxes[:, np.newaxis, 2], target_boxes[np.newaxis, :, 2])
    y2 = np.minimum(pred_boxes[:, np.newaxis, 3], target_boxes[np.newaxis, :, 3])

    inter_area = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    union_area = pred_area[:, np.newaxis] + target_area[np.newaxis, :] - inter_area

    return inter_area / np.maximum(union_area, 1e-8)


def compute_f1(
    predictions: List[Dict],
    targets: List[Dict],
    iou_threshold: float = 0.5,
) -> float:
    """
    Compute F1 score for object detection using IoU-based matching.

    Args:
        predictions: List of dicts with 'boxes' [N, 4] and 'labels' [N].
        targets: List of dicts with 'boxes' [M, 4] and 'labels' [M].
        iou_threshold: IoU threshold for positive match.

    Returns:
        F1 score (0-1).
    """
    tp, fp, fn = 0, 0, 0

    for pred, target in zip(predictions, targets):
        pred_boxes = pred["boxes"]
        pred_labels = pred["labels"]
        target_boxes = target["boxes"]
        target_labels = target["labels"]

        if len(target_boxes) == 0:
            fp += len(pred_boxes)
            continue

        if len(pred_boxes) == 0:
            fn += len(target_boxes)
            continue

        # Compute IoU matrix
        iou_matrix = compute_iou(pred_boxes, target_boxes)

        # Hungarian matching
        row_ind, col_ind = linear_sum_assignment(-iou_matrix)

        matched = set()
        for r, c in zip(row_ind, col_ind):
            if iou_matrix[r, c] >= iou_threshold:
                if pred_labels[r] == target_labels[c]:
                    tp += 1
                else:
                    fp += 1
                matched.add(c)
            else:
                fp += 1

        fn += len(target_boxes) - len(matched)

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    return float(f1)


def compute_miou(
    pred_masks: torch.Tensor,
    target_masks: torch.Tensor,
    num_classes: int,
) -> float:
    """
    Compute mean Intersection-over-Union for semantic segmentation.

    Args:
        pred_masks: [B, H, W] predicted class indices.
        target_masks: [B, H, W] target class indices.
        num_classes: Number of classes.

    Returns:
        mIoU (0-1).
    """
    pred_masks = pred_masks.flatten()
    target_masks = target_masks.flatten()

    iou_per_class = []
    for class_id in range(num_classes):
        pred_mask = (pred_masks == class_id).float()
        target_mask = (target_masks == class_id).float()

        intersection = (pred_mask * target_mask).sum()
        union = (pred_mask + target_mask - pred_mask * target_mask).sum()

        if union > 0:
            iou_per_class.append((intersection / union).item())

    return float(np.mean(iou_per_class)) if iou_per_class else 0.0


def compute_rmse_depth(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
) -> float:
    """
    Compute RMSE for depth estimation.

    Args:
        pred: Predicted depth [B, 1, H, W].
        target: Target depth [B, 1, H, W].
        valid_mask: Optional validity mask [B, 1, H, W].

    Returns:
        RMSE value.
    """
    if valid_mask is not None:
        error = (pred - target).abs() * valid_mask
        count = valid_mask.sum()
    else:
        error = (pred - target).abs()
        count = pred.numel()

    mse = (error ** 2).sum() / (count + 1e-8)
    rmse = (mse ** 0.5).item()

    return float(rmse)


def compute_domain_accuracy(
    domain_logits: torch.Tensor,
    domain_labels: torch.Tensor,
) -> float:
    """
    Compute domain classification accuracy.

    Args:
        domain_logits: [B, num_domains] logits.
        domain_labels: [B] integer labels.

    Returns:
        Accuracy (0-1).
    """
    pred_labels = domain_logits.argmax(dim=1)
    accuracy = (pred_labels == domain_labels).float().mean()
    return float(accuracy)
