"""Leak-free dataset splitting and 15x15 spatial-spectral patch extraction."""

from typing import Dict, Optional, Tuple

import numpy as np

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # Allow NumPy-only verification when torch is absent
    torch = None  # type: ignore
    Dataset = object  # type: ignore


def split_labeled_pixels(
    gt: np.ndarray,
    split_mode: str = "stratified_random",
    train_ratio: float = 0.10,
    val_ratio: float = 0.10,
    seed: int = 42,
    official_tr: Optional[np.ndarray] = None,
    official_ts: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split labeled pixels BEFORE patch extraction to prevent data leakage.

    Returns:
        train_coords, train_labels, val_coords, val_labels, test_coords, test_labels
        Labels are 0-indexed (0 .. num_classes - 1).
    """
    rng = np.random.default_rng(seed)

    if split_mode == "official" and official_tr is not None and official_ts is not None:
        tr_r, tr_c = np.where(official_tr > 0)
        ts_r, ts_c = np.where(official_ts > 0)
        tr_coords_all = np.stack([tr_r, tr_c], axis=1)
        tr_labels_all = official_tr[tr_r, tr_c] - 1
        ts_coords = np.stack([ts_r, ts_c], axis=1)
        ts_labels = official_ts[ts_r, ts_c] - 1

        # Stratified validation split from official training set
        tr_idx, val_idx = _stratified_split_indices(tr_labels_all, 1.0 - val_ratio, rng)
        return (
            tr_coords_all[tr_idx],
            tr_labels_all[tr_idx],
            tr_coords_all[val_idx],
            tr_labels_all[val_idx],
            ts_coords,
            ts_labels,
        )

    rows, cols = np.where(gt > 0)
    coords = np.stack([rows, cols], axis=1)
    labels = gt[rows, cols] - 1

    if split_mode == "spatial_block":
        # Spatially separated split: divide image into vertical strips (blocks)
        # to minimize spatial overlap between train/val and test patches.
        w = gt.shape[1]
        block_w = max(16, w // 10)
        block_ids = cols // block_w
        unique_blocks = np.unique(block_ids)
        rng.shuffle(unique_blocks)
        n_train_blocks = max(1, int(round(len(unique_blocks) * train_ratio)))
        n_val_blocks = max(1, int(round(len(unique_blocks) * val_ratio)))
        train_blocks = set(unique_blocks[:n_train_blocks].tolist())
        val_blocks = set(unique_blocks[n_train_blocks : n_train_blocks + n_val_blocks].tolist())

        tr_mask = np.array([b in train_blocks for b in block_ids])
        val_mask = np.array([b in val_blocks for b in block_ids])
        ts_mask = ~(tr_mask | val_mask)
        return (
            coords[tr_mask],
            labels[tr_mask],
            coords[val_mask],
            labels[val_mask],
            coords[ts_mask],
            labels[ts_mask],
        )

    # Default: stratified_random (matches reference 10% train, with val carved cleanly)
    tr_list, val_list, ts_list = [], [], []
    for cls_id in np.unique(labels):
        cls_idx = np.where(labels == cls_id)[0]
        rng.shuffle(cls_idx)
        n_total = len(cls_idx)
        n_train = max(1, int(round(n_total * train_ratio)))
        n_val = max(1, int(round(n_total * val_ratio)))
        if n_train + n_val >= n_total:
            n_train = max(1, n_total // 3)
            n_val = max(1, n_total // 3)
        tr_list.append(cls_idx[:n_train])
        val_list.append(cls_idx[n_train : n_train + n_val])
        ts_list.append(cls_idx[n_train + n_val :])

    tr_idx = np.concatenate(tr_list)
    val_idx = np.concatenate(val_list)
    ts_idx = np.concatenate(ts_list)
    return (
        coords[tr_idx],
        labels[tr_idx],
        coords[val_idx],
        labels[val_idx],
        coords[ts_idx],
        labels[ts_idx],
    )


def _stratified_split_indices(
    labels: np.ndarray, first_frac: float, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray]:
    first, second = [], []
    for cls_id in np.unique(labels):
        idx = np.where(labels == cls_id)[0]
        rng.shuffle(idx)
        cut = max(1, int(round(len(idx) * first_frac)))
        if cut >= len(idx):
            cut = max(1, len(idx) - 1)
        first.append(idx[:cut])
        second.append(idx[cut:])
    return np.concatenate(first), np.concatenate(second)


def extract_patch(
    padded_cube: np.ndarray, row: int, col: int, patch_size: int
) -> np.ndarray:
    """Extract a (patch_size, patch_size, C) patch centered at (row, col)."""
    # Because padded_cube has pad = patch_size // 2 on each side,
    # original (row, col) maps to top-left (row, col) in padded_cube.
    return padded_cube[row : row + patch_size, col : col + patch_size, :]


class HSILiDARPatchDataset(Dataset):
    """On-the-fly PyTorch Dataset for HSI + LiDAR 15x15 patches."""

    def __init__(
        self,
        hsi_norm: np.ndarray,
        lidar_norm: np.ndarray,
        coords: np.ndarray,
        labels: np.ndarray,
        patch_size: int = 15,
    ) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required to instantiate HSILiDARPatchDataset.")
        self.patch_size = patch_size
        pad = patch_size // 2
        self.hsi_padded = np.pad(
            hsi_norm, ((pad, pad), (pad, pad), (0, 0)), mode="reflect"
        )
        self.lidar_padded = np.pad(
            lidar_norm, ((pad, pad), (pad, pad), (0, 0)), mode="reflect"
        )
        self.coords = coords
        self.labels = labels.astype(np.int64)

    def __len__(self) -> int:
        return len(self.coords)

    def __getitem__(self, idx: int) -> Dict[str, "torch.Tensor"]:
        r, c = int(self.coords[idx, 0]), int(self.coords[idx, 1])
        hsi_patch = extract_patch(self.hsi_padded, r, c, self.patch_size)
        lidar_patch = extract_patch(self.lidar_padded, r, c, self.patch_size)

        # Convert to channel-first: HSI -> (1, B, P, P) for 3D/(2+1)D convs, LiDAR -> (C_L, P, P)
        hsi_tensor = torch.from_numpy(
            np.transpose(hsi_patch, (2, 0, 1)).copy()
        ).unsqueeze(0).float()
        lidar_tensor = torch.from_numpy(
            np.transpose(lidar_patch, (2, 0, 1)).copy()
        ).float()
        label_tensor = torch.tensor(self.labels[idx], dtype=torch.long)

        return {"hsi": hsi_tensor, "lidar": lidar_tensor, "label": label_tensor}
