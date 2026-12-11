"""Utility functions: reproducibility, device management, checkpointing, and logging."""

import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


def set_seed(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def get_device() -> "torch.device":
    """Select CUDA GPU automatically when available, otherwise fall back to CPU."""
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def count_parameters(model: "torch.nn.Module") -> int:
    """Return total number of trainable parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(
    path: Path,
    model: "torch.nn.Module",
    optimizer: "torch.optim.Optimizer",
    epoch: int,
    best_val_acc: float,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Save training checkpoint for best-model tracking and resumption."""
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_acc": best_val_acc,
    }
    if extra is not None:
        payload["extra"] = extra
    torch.save(payload, str(path))


def load_checkpoint(
    path: Path,
    model: "torch.nn.Module",
    optimizer: Optional["torch.optim.Optimizer"] = None,
    map_location: str = "cpu",
) -> Dict[str, Any]:
    """Load checkpoint into model (and optionally optimizer)."""
    import torch

    ckpt = torch.load(str(path), map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt


def save_json(data: Dict[str, Any], path: Path) -> None:
    """Write dictionary to formatted JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
