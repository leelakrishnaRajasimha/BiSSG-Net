"""Research-quality visualizations for training curves, confusion matrices, and maps."""

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np


def plot_training_curves(history: Dict[str, List[float]], save_path: Path, title: str) -> None:
    """Plot training loss and validation accuracy curves."""
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=220, constrained_layout=True)

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", color="#1e3a5f", lw=2)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", color="#d97706", lw=2, ls="--")
    axes[0].set_title(f"{title} — Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, history["train_acc"], label="Train Acc", color="#1e3a5f", lw=2)
    axes[1].plot(epochs, history["val_acc"], label="Val Acc", color="#059669", lw=2, ls="--")
    axes[1].set_title(f"{title} — Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray, class_names: List[str], save_path: Path, title: str
) -> None:
    """Plot normalized confusion matrix heatmap."""
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float64), row_sums, out=np.zeros_like(cm, dtype=np.float64), where=row_sums > 0)

    fig, ax = plt.subplots(figsize=(8.0, 6.8), dpi=220, constrained_layout=True)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Ground Truth Class")
    ax.set_title(title)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_classification_map(
    gt_map: np.ndarray,
    pred_map: np.ndarray,
    class_names: List[str],
    save_path: Path,
    title: str,
) -> None:
    """Plot side-by-side ground-truth vs predicted land-cover classification map."""
    cmap = plt.get_cmap("tab20", len(class_names) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.0), dpi=220, constrained_layout=True)

    axes[0].imshow(gt_map, cmap=cmap, interpolation="nearest", vmin=0, vmax=len(class_names))
    axes[0].set_title(f"{title} — Ground Truth")
    axes[0].axis("off")

    axes[1].imshow(pred_map, cmap=cmap, interpolation="nearest", vmin=0, vmax=len(class_names))
    axes[1].set_title(f"{title} — Predicted")
    axes[1].axis("off")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
