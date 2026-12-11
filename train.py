"""Training loop with checkpointing, LR scheduling, early stopping, and resume support."""

import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import TrainConfig
from utils import count_parameters, load_checkpoint, save_checkpoint, save_json


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: TrainConfig,
    device: torch.device,
    run_dir: Path,
) -> Dict[str, Any]:
    """Train a PyTorch model and save best checkpoint + training logs."""
    run_dir.mkdir(parents=True, exist_ok=True)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    if cfg.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, cfg.epochs), eta_min=1e-5
        )
    elif cfg.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=8
        )
    else:
        scheduler = None

    use_amp = bool(cfg.use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 0
    best_val_acc = -1.0
    epochs_no_improve = 0
    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
    }

    best_ckpt_path = run_dir / "best_model.pt"
    last_ckpt_path = run_dir / "last_model.pt"

    if cfg.resume_checkpoint is not None and Path(cfg.resume_checkpoint).exists():
        ckpt = load_checkpoint(
            Path(cfg.resume_checkpoint), model, optimizer, map_location=str(device)
        )
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_acc = float(ckpt.get("best_val_acc", -1.0))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        tr_loss_sum = 0.0
        tr_correct = 0
        tr_total = 0

        for batch in train_loader:
            hsi = batch["hsi"].to(device, non_blocking=True)
            lidar = batch["lidar"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(hsi, lidar)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = labels.size(0)
            tr_loss_sum += float(loss.item()) * bs
            tr_correct += int((logits.argmax(dim=1) == labels).sum().item())
            tr_total += bs

        train_loss = tr_loss_sum / max(1, tr_total)
        train_acc = tr_correct / max(1, tr_total)

        # Validation
        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for batch in val_loader:
                hsi = batch["hsi"].to(device, non_blocking=True)
                lidar = batch["lidar"].to(device, non_blocking=True)
                labels = batch["label"].to(device, non_blocking=True)
                logits = model(hsi, lidar)
                loss = criterion(logits, labels)
                bs = labels.size(0)
                val_loss_sum += float(loss.item()) * bs
                val_correct += int((logits.argmax(dim=1) == labels).sum().item())
                val_total += bs

        val_loss = val_loss_sum / max(1, val_total)
        val_acc = val_correct / max(1, val_total)

        if scheduler is not None:
            if cfg.scheduler == "plateau":
                scheduler.step(val_acc)
            else:
                scheduler.step()

        cur_lr = float(optimizer.param_groups[0]["lr"])
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(cur_lr)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_no_improve = 0
            save_checkpoint(best_ckpt_path, model, optimizer, epoch, best_val_acc)
        else:
            epochs_no_improve += 1

        save_checkpoint(last_ckpt_path, model, optimizer, epoch, best_val_acc)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"Epoch {epoch+1:03d}/{cfg.epochs} | "
                f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}"
            )

        if epochs_no_improve >= cfg.early_stopping_patience:
            print(f"Early stopping triggered at epoch {epoch+1}")
            break

    train_time = time.perf_counter() - t0
    peak_mem_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
        if device.type == "cuda"
        else None
    )

    summary = {
        "num_params": count_parameters(model),
        "best_val_acc": best_val_acc,
        "train_time_sec": train_time,
        "peak_gpu_memory_mb": peak_mem_mb,
        "epochs_completed": len(history["train_loss"]),
        "history": history,
    }
    save_json(summary, run_dir / "train_history.json")
    return summary
