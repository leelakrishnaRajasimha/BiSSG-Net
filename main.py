"""Main CLI entry point for training, evaluating, and ablating BiSSG-Net."""

import argparse
from pathlib import Path

from torch.utils.data import DataLoader

from ablation import ABLATION_VARIANTS, build_ablation_model
from baselines import CompactFusAtNet, HSIOnlyCNN, LiDAROnlyCNN, SimpleConcatCNN, run_svm_baseline
from config import TrainConfig
from data_loader import load_dataset
from evaluate import evaluate_model
from model import BiSSGNet
from patch_extraction import HSILiDARPatchDataset, split_labeled_pixels
from preprocessing import preprocess_modalities
from train import train_model
from utils import get_device, load_checkpoint, save_json, set_seed
from visualization import plot_confusion_matrix, plot_training_curves


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BiSSG-Net HSI+LiDAR Fusion Experiments")
    parser.add_argument("--dataset", type=str, default="trento", choices=["houston2013", "muufl", "trento"])
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs"))
    parser.add_argument("--mode", type=str, default="train", choices=["train", "ablation", "baselines", "all"])
    parser.add_argument("--split-mode", type=str, default="stratified_random", choices=["stratified_random", "spatial_block", "official"])
    parser.add_argument("--train-ratio", type=float, default=0.10)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--patch-size", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    print(f"Running on device: {device}")

    hsi, lidar, gt, tr_mask, ts_mask, ds_cfg = load_dataset(args.dataset, args.data_dir)
    tr_coords, tr_labels, val_coords, val_labels, ts_coords, ts_labels = split_labeled_pixels(
        gt,
        split_mode=args.split_mode,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
        official_tr=tr_mask,
        official_ts=ts_mask,
    )
    print(
        f"[{ds_cfg.name}] Split ({args.split_mode}) -> "
        f"Train: {len(tr_labels)}, Val: {len(val_labels)}, Test: {len(ts_labels)}"
    )

    hsi_norm, lidar_norm, _ = preprocess_modalities(
        hsi, lidar, ds_cfg.noisy_band_indices, tr_coords
    )

    train_ds = HSILiDARPatchDataset(hsi_norm, lidar_norm, tr_coords, tr_labels, args.patch_size)
    val_ds = HSILiDARPatchDataset(hsi_norm, lidar_norm, val_coords, val_labels, args.patch_size)
    test_ds = HSILiDARPatchDataset(hsi_norm, lidar_norm, ts_coords, ts_labels, args.patch_size)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    cfg = TrainConfig(
        dataset_name=args.dataset,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        patch_size=args.patch_size,
        split_mode=args.split_mode,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
        resume_checkpoint=args.resume,
    )

    def _run_experiment(exp_name: str, model: object) -> dict:
        run_dir = args.output_dir / ds_cfg.name / exp_name
        summary = train_model(model, train_loader, val_loader, cfg, device, run_dir)  # type: ignore
        load_checkpoint(run_dir / "best_model.pt", model, map_location=str(device))  # type: ignore
        metrics = evaluate_model(model, test_loader, device, class_names=ds_cfg.class_names)  # type: ignore
        metrics["num_params"] = summary["num_params"]
        metrics["train_time_sec"] = summary["train_time_sec"]
        save_json(metrics, run_dir / "test_metrics.json")
        plot_training_curves(summary["history"], run_dir / "curves.png", f"{ds_cfg.name} {exp_name}")
        import numpy as np
        plot_confusion_matrix(
            np.array(metrics["confusion_matrix"]),
            ds_cfg.class_names,
            run_dir / "confusion_matrix.png",
            f"{ds_cfg.name} {exp_name}",
        )
        print(f"  [{exp_name}] OA={metrics['oa']:.4f} AA={metrics['aa']:.4f} Kappa={metrics['kappa']:.4f}")
        return metrics

    if args.mode in ("train", "all"):
        model = BiSSGNet(hsi_norm.shape[-1], lidar_norm.shape[-1], ds_cfg.num_classes)
        _run_experiment("bissg_net_full", model)

    if args.mode in ("baselines", "all"):
        _run_experiment("baseline_hsi_only", HSIOnlyCNN(hsi_norm.shape[-1], ds_cfg.num_classes))
        _run_experiment("baseline_lidar_only", LiDAROnlyCNN(lidar_norm.shape[-1], ds_cfg.num_classes))
        _run_experiment("baseline_simple_concat", SimpleConcatCNN(hsi_norm.shape[-1], lidar_norm.shape[-1], ds_cfg.num_classes))
        _run_experiment("baseline_fusatnet", CompactFusAtNet(hsi_norm.shape[-1], lidar_norm.shape[-1], ds_cfg.num_classes))
        try:
            svm_res = run_svm_baseline(hsi_norm, lidar_norm, tr_coords, tr_labels, ts_coords, ts_labels)
            save_json(svm_res, args.output_dir / ds_cfg.name / "baseline_svm" / "test_metrics.json")
        except ImportError:
            print("scikit-learn not installed; skipping SVM baseline.")

    if args.mode in ("ablation", "all"):
        for var_name in ABLATION_VARIANTS:
            m = build_ablation_model(var_name, hsi_norm.shape[-1], lidar_norm.shape[-1], ds_cfg.num_classes)
            _run_experiment(f"ablation_{var_name}", m)


if __name__ == "__main__":
    main()
