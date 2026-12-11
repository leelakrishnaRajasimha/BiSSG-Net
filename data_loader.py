"""Dataset loaders for Houston2013, MUUFL Gulfport, and Trento (.mat / .tif)."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.io import loadmat

from config import DATASET_CONFIGS, DatasetConfig


def _load_mat_safe(path: Path) -> Dict[str, Any]:
    """Load MATLAB .mat file, falling back to h5py for v7.3 MAT files if available."""
    try:
        return loadmat(str(path))
    except NotImplementedError as exc:
        try:
            import h5py  # type: ignore

            data: Dict[str, Any] = {}
            with h5py.File(str(path), "r") as f:
                for k in f.keys():
                    arr = np.array(f[k])
                    data[k] = arr.T
            return data
        except ImportError as h5_exc:
            raise RuntimeError(
                f"File {path} is MATLAB v7.3 (HDF5). Install h5py to load it."
            ) from h5_exc
        except Exception as inner_exc:
            raise RuntimeError(f"Failed to load {path}: {inner_exc}") from exc


def _load_tif_safe(path: Path) -> np.ndarray:
    """Load a single- or multi-band GeoTIFF/TIFF file."""
    try:
        import tifffile  # type: ignore

        return np.asarray(tifffile.imread(str(path)))
    except ImportError as exc:
        raise RuntimeError(
            f"tifffile is required to read {path.name}. Install it with: pip install tifffile"
        ) from exc


def _unwrap_mat_obj(obj: Any) -> Any:
    """Unwrap 1-element MATLAB object/struct wrappers recursively."""
    while isinstance(obj, np.ndarray) and obj.dtype == object and obj.size == 1:
        obj = obj.flat[0]
    while isinstance(obj, np.ndarray) and obj.dtype.names is not None and obj.size == 1:
        obj = obj.flat[0]
    return obj


def _get_mat_field(struct_obj: Any, field_name: str) -> Any:
    """Safely extract a field from a MATLAB struct (np.void or structured ndarray)."""
    obj = _unwrap_mat_obj(struct_obj)
    if isinstance(obj, np.void) or (isinstance(obj, np.ndarray) and obj.dtype.names is not None):
        if obj.dtype.names and field_name in obj.dtype.names:
            return _unwrap_mat_obj(obj[field_name])
    raise KeyError(f"Field '{field_name}' not found in MATLAB struct (type={type(obj)})")


def _collect_spatial_arrays(obj: Any, expected_hw: Tuple[int, int], out: List[np.ndarray]) -> None:
    """Recursively collect numeric arrays matching expected_hw from MATLAB structs/cells."""
    h, w = expected_hw
    if isinstance(obj, np.void):
        names = obj.dtype.names or ()
        # Prioritize 'z' and 'intensity' if present
        ordered = [n for n in ("z", "intensity") if n in names] + [
            n for n in names if n not in ("z", "intensity", "info")
        ]
        for name in ordered:
            _collect_spatial_arrays(obj[name], expected_hw, out)
        return

    if isinstance(obj, np.ndarray):
        if obj.dtype.names is not None:
            for item in obj.flat:
                _collect_spatial_arrays(item, expected_hw, out)
            return
        if obj.dtype == object:
            for item in obj.flat:
                _collect_spatial_arrays(item, expected_hw, out)
            return
        if np.issubdtype(obj.dtype, np.number) and obj.ndim in (2, 3):
            if obj.shape[:2] == (h, w) or obj.shape[:2] == (w, h) or obj.shape[1:] == (h, w):
                out.append(_normalize_spatial_cube(obj.astype(np.float32), expected_hw))


def _extract_array_by_keys(mat_dict: Dict[str, Any], candidate_keys: Tuple[str, ...]) -> np.ndarray:
    """Find and extract the first matching array from a loaded .mat dictionary."""
    clean_keys = {k: v for k, v in mat_dict.items() if not k.startswith("__")}
    for key in candidate_keys:
        if key in clean_keys:
            return np.asarray(clean_keys[key])
    if len(clean_keys) == 1:
        return np.asarray(next(iter(clean_keys.values())))
    raise KeyError(
        f"Could not find any of {candidate_keys} in keys {list(clean_keys.keys())}"
    )


def _normalize_spatial_cube(arr: np.ndarray, expected_hw: Tuple[int, int]) -> np.ndarray:
    """Ensure a 2D or 3D array has shape (H, W, C)."""
    h, w = expected_hw
    if arr.ndim == 2:
        if arr.shape == (w, h):
            arr = arr.T
        if arr.shape != (h, w):
            raise ValueError(f"Expected spatial shape {(h, w)}, got {arr.shape}")
        return arr[:, :, np.newaxis]

    if arr.ndim == 3:
        if arr.shape[:2] == (h, w):
            return arr
        if arr.shape[1:] == (h, w):
            return np.transpose(arr, (1, 2, 0))
        if arr.shape[:2] == (w, h):
            return np.transpose(arr, (1, 0, 2))
        raise ValueError(f"Cannot align 3D array shape {arr.shape} to {(h, w)}")

    raise ValueError(f"Expected 2D or 3D array, got {arr.ndim}D with shape {arr.shape}")


def _resolve_dataset_dir(data_dir: Path, cfg: DatasetConfig) -> Path:
    """Locate dataset subfolder supporting common naming variations."""
    base = Path(data_dir)
    candidates = [cfg.name, cfg.name.lower(), cfg.name.replace("2013", ""), "Houston", "MUUFL", "Trento"]
    for cand in candidates:
        p = base / cand
        if p.exists() and p.is_dir():
            if cand.lower().startswith(cfg.name[:4].lower()):
                return p
    return base


def _first_existing(ds_dir: Path, names: Tuple[str, ...]) -> Optional[Path]:
    for name in names:
        if not name:
            continue
        p = ds_dir / name
        if p.exists():
            return p
    return None


def load_dataset(
    dataset_name: str, data_dir: Path
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], DatasetConfig]:
    """Load HSI, LiDAR, ground truth, and optional official train/test masks."""
    key = dataset_name.lower()
    if key not in DATASET_CONFIGS:
        raise ValueError(f"Unknown dataset '{dataset_name}'. Choose from {list(DATASET_CONFIGS)}")

    cfg = DATASET_CONFIGS[key]
    ds_dir = _resolve_dataset_dir(Path(data_dir), cfg)

    tr_mask: Optional[np.ndarray] = None
    ts_mask: Optional[np.ndarray] = None

    muufl_bundle = _first_existing(
        ds_dir,
        (
            cfg.default_files.get("bundle", ""),
            "muufl_gulfport_campus_1_hsi_220_label.mat",
            "muufl_gulfport_campus_1_hsi_lidar_label.mat",
            "muufl_gulfport_campus_w_lidar_1.mat",
        ),
    )

    if key == "muufl" and muufl_bundle is not None:
        mat = _load_mat_safe(muufl_bundle)
        hsi_struct = _unwrap_mat_obj(mat["hsi"])
        hsi = _normalize_spatial_cube(
            np.asarray(_get_mat_field(hsi_struct, "Data"), dtype=np.float32),
            cfg.spatial_shape,
        )

        lidar_parts: List[np.ndarray] = []
        _collect_spatial_arrays(_get_mat_field(hsi_struct, "Lidar"), cfg.spatial_shape, lidar_parts)
        if not lidar_parts:
            raise ValueError(f"Could not extract LiDAR arrays from {muufl_bundle.name}")
        lidar = np.concatenate(lidar_parts, axis=-1)[:, :, : cfg.lidar_channels]

        label_parts: List[np.ndarray] = []
        _collect_spatial_arrays(_get_mat_field(hsi_struct, "sceneLabels"), cfg.spatial_shape, label_parts)
        if not label_parts:
            raise ValueError(f"Could not extract sceneLabels from {muufl_bundle.name}")
        gt = label_parts[0][:, :, 0].astype(np.int64)
        gt = np.where(gt < 0, 0, gt)
    elif key == "houston2013" and (ds_dir / "2013_IEEE_GRSS_DF_Contest_CASI.tif").exists():
        hsi_raw = _load_tif_safe(ds_dir / "2013_IEEE_GRSS_DF_Contest_CASI.tif")
        lidar_raw = _load_tif_safe(ds_dir / "2013_IEEE_GRSS_DF_Contest_LiDAR.tif")
        tr_raw = _load_tif_safe(ds_dir / "2013_IEEE_GRSS_DF_Contest_Samples_TR.tif")
        ts_raw = _load_tif_safe(ds_dir / "2013_IEEE_GRSS_DF_Contest_Samples_VA.tif")

        hsi = _normalize_spatial_cube(hsi_raw, cfg.spatial_shape).astype(np.float32)
        lidar = _normalize_spatial_cube(lidar_raw, cfg.spatial_shape).astype(np.float32)
        tr_mask = _normalize_spatial_cube(tr_raw, cfg.spatial_shape)[:, :, 0].astype(np.int64)
        ts_mask = _normalize_spatial_cube(ts_raw, cfg.spatial_shape)[:, :, 0].astype(np.int64)
        gt = np.where(tr_mask > 0, tr_mask, ts_mask)
    else:
        hsi_path = _first_existing(ds_dir, (cfg.default_files["hsi"], "HSI.mat", "hsi.mat"))
        lidar_path = _first_existing(ds_dir, (cfg.default_files["lidar"], "LiDAR.mat", "Lidar.mat", "lidar.mat"))

        if hsi_path is None or lidar_path is None:
            raise FileNotFoundError(
                f"Required HSI/LiDAR files not found in {ds_dir}. "
                f"Download {cfg.name} from {cfg.source_url}."
            )

        hsi_raw = _extract_array_by_keys(
            _load_mat_safe(hsi_path), ("HSI", "hsi", "Houston", "Trento", "MUUFL", "data")
        )
        lidar_raw = _extract_array_by_keys(
            _load_mat_safe(lidar_path), ("LiDAR", "lidar", "Lidar", "DSM", "data")
        )
        hsi = _normalize_spatial_cube(hsi_raw, cfg.spatial_shape).astype(np.float32)
        lidar = _normalize_spatial_cube(lidar_raw, cfg.spatial_shape).astype(np.float32)

        gt_path = _first_existing(ds_dir, (cfg.default_files["gt"], "gt.mat", "GT.mat"))
        tr_path = _first_existing(ds_dir, ("TRLabel.mat", "tr_label.mat"))
        ts_path = _first_existing(ds_dir, ("TSLabel.mat", "ts_label.mat"))

        if gt_path is not None:
            gt_mat = _load_mat_safe(gt_path)
            gt_raw = _extract_array_by_keys(
                gt_mat, ("gt", "GT", "gt_map", "label", "labels", "TRLabel")
            )
            gt = _normalize_spatial_cube(gt_raw, cfg.spatial_shape)[:, :, 0].astype(np.int64)
            if "TRLabel" in gt_mat and "TSLabel" in gt_mat:
                tr_mask = _normalize_spatial_cube(np.asarray(gt_mat["TRLabel"]), cfg.spatial_shape)[:, :, 0].astype(np.int64)
                ts_mask = _normalize_spatial_cube(np.asarray(gt_mat["TSLabel"]), cfg.spatial_shape)[:, :, 0].astype(np.int64)
        elif tr_path is not None and ts_path is not None:
            tr_raw = _extract_array_by_keys(_load_mat_safe(tr_path), ("TRLabel", "tr_label", "gt", "label"))
            ts_raw = _extract_array_by_keys(_load_mat_safe(ts_path), ("TSLabel", "ts_label", "gt", "label"))
            tr_mask = _normalize_spatial_cube(tr_raw, cfg.spatial_shape)[:, :, 0].astype(np.int64)
            ts_mask = _normalize_spatial_cube(ts_raw, cfg.spatial_shape)[:, :, 0].astype(np.int64)
            gt = np.where(tr_mask > 0, tr_mask, ts_mask)
        else:
            raise FileNotFoundError(
                f"Ground-truth file (gt.mat or TRLabel.mat + TSLabel.mat) not found in {ds_dir}."
            )

    if hsi.shape[:2] != cfg.spatial_shape or lidar.shape[:2] != cfg.spatial_shape or gt.shape != cfg.spatial_shape:
        raise ValueError(
            f"Spatial misalignment in {cfg.name}: HSI={hsi.shape}, LiDAR={lidar.shape}, GT={gt.shape}"
        )

    return hsi, lidar, gt, tr_mask, ts_mask, cfg