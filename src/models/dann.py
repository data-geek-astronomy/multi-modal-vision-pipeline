"""Domain-Adversarial Neural Network (DANN) for domain adaptation."""
from dataclasses import dataclass
from typing import Dict
import math
import torch
import torch.nn as nn
from torch.autograd import Function


class GradientReversalFunction(Function):
    """Custom autograd Function for gradient reversal layer."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        """
        Forward pass: return input unchanged.

        Args:
            ctx: Context for backward.
            x: Input tensor.
            alpha: Gradient reversal scaling factor.

        Returns:
            Same as input.
        """
        ctx.save_for_backward(torch.tensor(alpha))
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        """
        Backward pass: reverse gradient by -alpha.

        Args:
            ctx: Context from forward.
            grad_output: Upstream gradient.

        Returns:
            Reversed gradient and None for alpha.
        """
        (alpha,) = ctx.saved_tensors
        return -alpha * grad_output, None


class GradientReversalLayer(nn.Module):
    """Gradient reversal layer for domain adaptation."""

    def __init__(self, alpha: float = 1.0):
        """
        Args:
            alpha: Gradient reversal scaling factor.
        """
        super().__init__()
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor.

        Returns:
            Gradient-reversed tensor.
        """
        return GradientReversalFunction.apply(x, self.alpha)

    def set_alpha(self, alpha: float) -> None:
        """Set gradient reversal factor (called during training)."""
        self.alpha = alpha


@dataclass
class DANNConfig:
    """DANN configuration."""

    feature_dim: int = 2048
    domain_hidden_dim: int = 1024
    num_domains: int = 2
    alpha_schedule: str = "dann"


class DomainClassifier(nn.Module):
    """Domain classifier with gradient reversal."""

    def __init__(self, config: DANNConfig):
        """
        Args:
            config: DANNConfig instance.
        """
        super().__init__()
        self.grl = GradientReversalLayer()
        self.fc1 = nn.Linear(config.feature_dim, config.domain_hidden_dim)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(config.domain_hidden_dim, config.num_domains)
        self.log_softmax = nn.LogSoftmax(dim=1)

    def forward(self, features: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        """
        Forward pass.

        Args:
            features: Input features [B, feature_dim].
            alpha: Gradient reversal scaling.

        Returns:
            Domain log probabilities [B, num_domains].
        """
        self.grl.set_alpha(alpha)
        x = self.grl(features)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return self.log_softmax(x)


class DANNModel(nn.Module):
    """Complete DANN model with feature extractor, task head, and domain classifier."""

    def __init__(
        self,
        feature_extractor: nn.Module,
        task_head: nn.Module,
        config: DANNConfig,
    ):
        """
        Args:
            feature_extractor: Shared backbone (e.g., ResNet).
            task_head: Task-specific classifier head.
            config: DANNConfig instance.
        """
        super().__init__()
        self.feature_extractor = feature_extractor
        self.task_head = task_head
        self.domain_classifier = DomainClassifier(config)
        self.config = config

    def forward(
        self,
        x: torch.Tensor,
        alpha: float = 1.0,
        return_domain: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: Input images [B, 3, H, W].
            alpha: Gradient reversal scaling.
            return_domain: If True, compute domain logits.

        Returns:
            Dict with 'task_logits', 'domain_logits', 'features'.
        """
        # Extract features
        features = self.feature_extractor(x)
        if features.dim() > 2:
            features = features.view(features.size(0), -1)

        # Task head
        task_logits = self.task_head(features)

        out = {
            "task_logits": task_logits,
            "features": features,
        }

        # Domain classifier
        if return_domain:
            domain_logits = self.domain_classifier(features, alpha=alpha)
            out["domain_logits"] = domain_logits

        return out


def compute_alpha(current_step: int, total_steps: int) -> float:
    """
    Compute alpha for gradient reversal layer during training.

    Uses DANN paper schedule: alpha = 2 / (1 + exp(-10*p)) - 1
    where p is the progress in [0, 1].

    Args:
        current_step: Current training step.
        total_steps: Total training steps.

    Returns:
        Alpha value in [0, 1].
    """
    progress = current_step / (total_steps + 1e-8)
    alpha = 2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0
    return alpha
