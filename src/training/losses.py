"""Loss functions for training."""
from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F


class InfoNCELoss(nn.Module):
    """MoCo contrastive loss (NT-Xent / InfoNCE)."""

    def __init__(self, temperature: float = 0.07):
        """
        Args:
            temperature: Temperature for contrastive loss.
        """
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        queue: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute InfoNCE loss.

        Args:
            query: Query features [B, D].
            key: Key features [B, D].
            queue: Feature queue [D, K].

        Returns:
            Loss scalar.
        """
        # Positive similarity
        l_pos = torch.einsum("nc,nc->n", query, key).unsqueeze(-1)  # [B, 1]

        # Negative similarities with queue
        l_neg = torch.einsum("nc,ck->nk", query, queue)  # [B, K]

        # Combine positive and negatives
        logits = torch.cat([l_pos, l_neg], dim=1) / self.temperature  # [B, K+1]

        # Labels: positive is always at index 0
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=query.device)

        loss = F.cross_entropy(logits, labels)
        return loss


class DANNLoss(nn.Module):
    """Combined task + domain adversarial loss for DANN."""

    def __init__(
        self,
        task_weight: float = 1.0,
        domain_weight: float = 1.0,
    ):
        """
        Args:
            task_weight: Weight for task loss.
            domain_weight: Weight for domain loss.
        """
        super().__init__()
        self.task_weight = task_weight
        self.domain_weight = domain_weight

    def forward(
        self,
        task_logits: torch.Tensor,
        task_labels: torch.Tensor,
        src_domain_logits: torch.Tensor,
        tgt_domain_logits: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute DANN loss.

        Args:
            task_logits: Task classifier logits [B, num_classes].
            task_labels: Task labels [B].
            src_domain_logits: Source domain logits [B, num_domains].
            tgt_domain_logits: Target domain logits [B, num_domains].

        Returns:
            Dict with 'total', 'task', 'src_domain', 'tgt_domain' losses.
        """
        # Task loss
        task_loss = F.cross_entropy(task_logits, task_labels)

        # Domain loss: source should be classified as 0, target as 1
        src_domain_labels = torch.zeros(
            src_domain_logits.shape[0],
            dtype=torch.long,
            device=src_domain_logits.device,
        )
        tgt_domain_labels = torch.ones(
            tgt_domain_logits.shape[0],
            dtype=torch.long,
            device=tgt_domain_logits.device,
        )

        src_domain_loss = F.cross_entropy(src_domain_logits, src_domain_labels)
        tgt_domain_loss = F.cross_entropy(tgt_domain_logits, tgt_domain_labels)

        domain_loss = src_domain_loss + tgt_domain_loss

        total_loss = (
            self.task_weight * task_loss
            + self.domain_weight * domain_loss
        )

        return {
            "total": total_loss,
            "task": task_loss,
            "src_domain": src_domain_loss,
            "tgt_domain": tgt_domain_loss,
        }


class MultiTaskLoss(nn.Module):
    """Uncertainty-weighted multi-task loss (Kendall et al.)."""

    def __init__(self, num_tasks: int = 3):
        """
        Args:
            num_tasks: Number of tasks.
        """
        super().__init__()
        self.num_tasks = num_tasks
        # Learnable log standard deviations for each task
        self.log_vars = nn.Parameter(torch.zeros(num_tasks))

    def forward(
        self,
        *losses: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute uncertainty-weighted loss.

        Args:
            *losses: Variable number of task losses.

        Returns:
            Weighted total loss.
        """
        if len(losses) != self.num_tasks:
            raise ValueError(
                f"Expected {self.num_tasks} losses, got {len(losses)}"
            )

        total_loss = 0
        for i, loss in enumerate(losses):
            # Weight = exp(-log_var[i])
            # Total = sum(exp(-log_var[i]) * loss[i] + log_var[i])
            weight = torch.exp(-self.log_vars[i])
            total_loss += weight * loss + self.log_vars[i]

        return total_loss
