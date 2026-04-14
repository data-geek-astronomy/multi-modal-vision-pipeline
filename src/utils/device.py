"""Device selection utilities for PyTorch."""
import torch


def get_device(prefer_mps: bool = True) -> torch.device:
    """
    Returns the best available device: CUDA > MPS > CPU.

    Args:
        prefer_mps: If True, prefer MPS over CPU on Apple Silicon.

    Returns:
        torch.device: The selected device.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_mps and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
