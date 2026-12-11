"""Evaluation metrics (OA, AA, Kappa, per-class, F1, confusion matrix) and inference."""

import time
from typing import Any, Dict, List, Optional

import numpy as np


def compute_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: Optional[int] = None
) -> np.ndarray:
    """Compute C x C confusion matrix using pure NumPy."""
    if num_classes is None:
        num_classes = int(max(np.max(y_true), np.max(y_pred))) + 1
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true.astype(np.int64), y_pred.astype(np.int64)), 1)
    return cm


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute OA, AA, Cohen's Kappa, per-class accuracy, precision, recall, and F1."""
    num_classes = (
        len(class_names)
        if class_names is not None
        else int(max(np.max(y_true), np.max(y_pred))) + 1
    )
    cm = compute_confusion_matrix(y_true, y_pred, num_classes=num_classes)
    total = float(np.sum(cm))
    diag = np.diag(cm).astype(np.float64)
    row_sum = np.sum(cm, axis=1).astype(np.float64)  # ground truth per class
    col_sum = np.sum(cm, axis=0).astype(np.float64)  # predicted per class

    oa = float(np.sum(diag) / total) if total > 0 else 0.0
    per_class_acc = np.divide(diag, row_sum, out=np.zeros_like(diag), where=row_sum > 0)
    aa = float(np.mean(per_class_acc))

    pe = float(np.sum(row_sum * col_sum) / (total * total)) if total > 0 else 0.0
    kappa = float((oa - pe) / (1.0 - pe)) if (1.0 - pe) > 1e-12 else 0.0

    precision = np.divide(diag, col_sum, out=np.zeros_like(diag), where=col_sum > 0)
    recall = per_class_acc
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros_like(diag),
        where=(precision + recall) > 0,
    )

    return {
        "oa": oa,
        "aa": aa,
        "kappa": kappa,
        "per_class_accuracy": per_class_acc.tolist(),
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
        "macro_f1": float(np.mean(f1)),
        "confusion_matrix": cm.tolist(),
        "class_names": class_names or [f"Class {i + 1}" for i in range(num_classes)],
    }


def evaluate_model(
    model: "torch.nn.Module",
    loader: "torch.utils.data.DataLoader",
    device: "torch.device",
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Run inference on a DataLoader and return metrics + inference timing."""
    import torch

    model.eval()
    all_preds: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    start_t = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            hsi = batch["hsi"].to(device, non_blocking=True)
            lidar = batch["lidar"].to(device, non_blocking=True)
            targets = batch["label"].numpy()
            logits = model(hsi, lidar)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(targets)
    elapsed = time.perf_counter() - start_t

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    metrics = compute_classification_metrics(y_true, y_pred, class_names=class_names)
    metrics["inference_time_sec"] = elapsed
    metrics["num_test_samples"] = int(len(y_true))
    return metrics
