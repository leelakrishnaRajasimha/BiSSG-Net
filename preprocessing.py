"""Preprocessing: noisy band removal, missing value handling, and leak-free normalization."""

from typing import Dict, List, Tuple

import numpy as np


def remove_noisy_bands(
    hsi: np.ndarray, noisy_band_indices: List[int]
) -> np.ndarray:
    """Drop known noisy spectral bands (e.g., first 4 and last 4 bands of MUUFL)."""
    if not noisy_band_indices:
        return hsi
    keep_mask = np.ones(hsi.shape[-1], dtype=bool)
    for idx in noisy_band_indices:
        if 0 <= idx < hsi.shape[-1]:
            keep_mask[idx] = False
    return hsi[:, :, keep_mask]


def sanitize_missing_values(arr: np.ndarray) -> np.ndarray:
    """Replace NaN or Inf values (e.g., LiDAR voids) with finite channel medians."""
    out = arr.copy()
    for c in range(out.shape[-1]):
        ch = out[:, :, c]
        invalid = ~np.isfinite(ch)
        if np.any(invalid):
            valid_vals = ch[~invalid]
            fill_val = float(np.median(valid_vals)) if valid_vals.size > 0 else 0.0
            ch[invalid] = fill_val
            out[:, :, c] = ch
    return out


def compute_train_statistics(
    cube: np.ndarray, train_coords: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-channel mean and std strictly from training pixel coordinates.

    Args:
        cube: (H, W, C) array
        train_coords: (N_train, 2) array of (row, col) indices
    """
    rows, cols = train_coords[:, 0], train_coords[:, 1]
    train_pixels = cube[rows, cols, :]  # (N_train, C)
    mean = np.mean(train_pixels, axis=0, dtype=np.float64).astype(np.float32)
    std = np.std(train_pixels, axis=0, dtype=np.float64).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std)
    return mean, std


def apply_standardization(
    cube: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    """Standardize (H, W, C) cube using precomputed training statistics."""
    return ((cube - mean[None, None, :]) / std[None, None, :]).astype(np.float32)


def preprocess_modalities(
    hsi: np.ndarray,
    lidar: np.ndarray,
    noisy_band_indices: List[int],
    train_coords: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Full leak-free preprocessing pipeline.

    1. Remove noisy HSI bands if specified.
    2. Sanitize NaN/Inf values in HSI and LiDAR.
    3. Compute per-channel mean/std using ONLY training coordinates.
    4. Standardize full HSI and LiDAR cubes.
    """
    hsi_clean = remove_noisy_bands(hsi, noisy_band_indices)
    hsi_clean = sanitize_missing_values(hsi_clean)
    lidar_clean = sanitize_missing_values(lidar)

    hsi_mean, hsi_std = compute_train_statistics(hsi_clean, train_coords)
    lidar_mean, lidar_std = compute_train_statistics(lidar_clean, train_coords)

    hsi_norm = apply_standardization(hsi_clean, hsi_mean, hsi_std)
    lidar_norm = apply_standardization(lidar_clean, lidar_mean, lidar_std)

    stats = {
        "hsi_mean": hsi_mean,
        "hsi_std": hsi_std,
        "lidar_mean": lidar_mean,
        "lidar_std": lidar_std,
    }
    return hsi_norm, lidar_norm, stats
