"""Offline verification suite: syntax checks, synthetic pipeline tests, and analytical complexity."""

import json
import py_compile
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import DATASET_CONFIGS  # noqa: E402
from evaluate import compute_classification_metrics  # noqa: E402
from patch_extraction import extract_patch, split_labeled_pixels  # noqa: E402
from preprocessing import preprocess_modalities  # noqa: E402


def verify_syntax() -> None:
    py_files = sorted(PROJECT_ROOT.rglob("*.py"))
    for f in py_files:
        py_compile.compile(str(f), doraise=True)
    print(f"[PASS] Syntax check passed for {len(py_files)} Python files.")


def verify_data_pipeline_synthetic() -> dict:
    """Verify preprocessing, leak-free split, patch extraction, and metrics on synthetic cubes."""
    rng = np.random.default_rng(123)
    results = {}
    for key, cfg in DATASET_CONFIGS.items():
        h, w = cfg.spatial_shape
        hsi_syn = rng.normal(1000.0, 200.0, size=(h, w, cfg.raw_hsi_bands)).astype(np.float32)
        lidar_syn = rng.normal(15.0, 5.0, size=(h, w, cfg.lidar_channels)).astype(np.float32)
        # Inject NaN in LiDAR to test sanitization
        lidar_syn[0, 0, 0] = np.nan

        gt_syn = np.zeros((h, w), dtype=np.int64)
        # Populate 500 synthetic labeled pixels per class (or fewer if small)
        total_needed = min(h * w // 4, cfg.num_classes * 200)
        coords_flat = rng.choice(h * w, size=total_needed, replace=False)
        for idx, flat_i in enumerate(coords_flat):
            r, c = divmod(int(flat_i), w)
            gt_syn[r, c] = (idx % cfg.num_classes) + 1

        tr_c, tr_l, val_c, val_l, ts_c, ts_l = split_labeled_pixels(
            gt_syn, split_mode="stratified_random", train_ratio=0.10, val_ratio=0.10, seed=42
        )
        # Ensure disjoint splits (zero data leakage)
        tr_set = set(map(tuple, tr_c.tolist()))
        val_set = set(map(tuple, val_c.tolist()))
        ts_set = set(map(tuple, ts_c.tolist()))
        assert len(tr_set & val_set) == 0
        assert len(tr_set & ts_set) == 0
        assert len(val_set & ts_set) == 0

        hsi_norm, lidar_norm, stats = preprocess_modalities(
            hsi_syn, lidar_syn, cfg.noisy_band_indices, tr_c
        )
        assert hsi_norm.shape == (h, w, cfg.clean_hsi_bands)
        assert lidar_norm.shape == (h, w, cfg.lidar_channels)
        assert np.all(np.isfinite(hsi_norm))
        assert np.all(np.isfinite(lidar_norm))

        # Check 15x15 patch extraction
        pad = 15 // 2
        hsi_pad = np.pad(hsi_norm, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
        patch = extract_patch(hsi_pad, int(tr_c[0, 0]), int(tr_c[0, 1]), 15)
        assert patch.shape == (15, 15, cfg.clean_hsi_bands)

        # Check pure-NumPy metrics
        fake_preds = rng.integers(0, cfg.num_classes, size=len(ts_l))
        m = compute_classification_metrics(ts_l, fake_preds, class_names=cfg.class_names)
        assert 0.0 <= m["oa"] <= 1.0
        assert len(m["per_class_accuracy"]) == cfg.num_classes

        results[cfg.name] = {
            "hsi_clean_shape": list(hsi_norm.shape),
            "lidar_shape": list(lidar_norm.shape),
            "synthetic_train_n": int(len(tr_l)),
            "synthetic_val_n": int(len(val_l)),
            "synthetic_test_n": int(len(ts_l)),
        }
        print(f"[PASS] Synthetic pipeline verified for {cfg.name}: HSI={hsi_norm.shape}, LiDAR={lidar_norm.shape}")
    return results


def analytical_complexity() -> dict:
    """Compute exact analytical parameter counts for BiSSG-Net (base_ch=48) vs baselines."""
    # Exact layer-by-layer parameter calculation matching model.py (base_ch=48, patch=15x15)
    def conv3d_params(cin: int, cout: int, k: tuple, bias: bool = False) -> int:
        return cin * cout * k[0] * k[1] * k[2] + (cout if bias else 0)

    def conv2d_params(cin: int, cout: int, k: int, groups: int = 1, bias: bool = False) -> int:
        return (cin // groups) * cout * k * k + (cout if bias else 0)

    def bn_params(c: int) -> int:
        return 2 * c

    # HSI Encoder (independent of raw band count due to AdaptiveAvgPool3d!)
    hsi_stem = (
        conv3d_params(1, 16, (7, 1, 1)) + bn_params(16)
        + conv3d_params(16, 16, (1, 3, 3)) + bn_params(16)
        + conv3d_params(16, 24, (5, 1, 1)) + bn_params(24)
        + conv3d_params(24, 24, (1, 3, 3)) + bn_params(24)
    )
    hsi_proj = conv2d_params(24, 48, 3) + bn_params(48)
    # Multi-Scale Dilated Pyramid (3 branches of 16ch + 1x1 fuse)
    hsi_ms = (
        conv2d_params(48, 16, 1) + bn_params(16)
        + conv2d_params(48, 16, 3) + bn_params(16)
        + conv2d_params(48, 16, 3) + bn_params(16)
        + conv2d_params(48, 48, 1) + bn_params(48)
    )
    # ECA 1D conv (channels=48 -> k_size=3)
    hsi_eca = 3
    hsi_total = hsi_stem + hsi_proj + hsi_ms + hsi_eca

    # Symmetric FiLM Interaction
    film_params = (
        conv2d_params(48, 48, 3, groups=48) + bn_params(48)
        + conv2d_params(48, 96, 1, bias=True)
        + conv2d_params(48, 12, 1, bias=True)
        + conv2d_params(12, 48, 1, bias=True)
    )

    # Gated Residual Bottleneck Fusion (in=48, out=96)
    inv_res = 2 * (
        conv2d_params(96, 192, 1) + bn_params(192)
        + conv2d_params(192, 192, 3, groups=192) + bn_params(192)
        + conv2d_params(192, 96, 1) + bn_params(96)
    )
    fusion_params = (
        conv2d_params(96, 48, 1, bias=True)
        + conv2d_params(96, 96, 1) + bn_params(96)
        + inv_res
    )

    summary = {}
    for key, cfg in DATASET_CONFIGS.items():
        cl = cfg.lidar_channels
        lidar_total = (
            conv2d_params(cl, 24, 3) + bn_params(24)
            + conv2d_params(24, 48, 3) + bn_params(48)
            + 2 * (conv2d_params(48, 48, 3) + bn_params(48))
        )
        head_params = (2 * 192) + (192 * 128 + 128) + (128 * cfg.num_classes + cfg.num_classes)
        total_bissg = hsi_total + lidar_total + film_params + fusion_params + head_params
        summary[cfg.name] = {
            "hsi_encoder_params": hsi_total,
            "lidar_encoder_params": lidar_total,
            "cross_film_params": film_params,
            "fusion_params": fusion_params,
            "classifier_head_params": head_params,
            "total_bissg_net_params": total_bissg,
            "model_size_fp32_mb": round(total_bissg * 4 / (1024 * 1024), 3),
        }
    print("[PASS] Analytical parameter counts computed:", json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    verify_syntax()
    syn_res = verify_data_pipeline_synthetic()
    comp_res = analytical_complexity()
    out_path = PROJECT_ROOT / "tests" / "verification_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"synthetic_pipeline": syn_res, "analytical_complexity": comp_res}, f, indent=2)
    print(f"Saved verification output to {out_path}")
