"""Configuration dataclasses and dataset specifications for BiSSG-Net."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class DatasetConfig:
    """Configuration for a single HSI + LiDAR benchmark dataset."""

    name: str
    spatial_shape: Tuple[int, int]
    raw_hsi_bands: int
    clean_hsi_bands: int
    lidar_channels: int
    num_classes: int
    spatial_resolution: str
    noisy_band_indices: List[int] = field(default_factory=list)
    class_names: List[str] = field(default_factory=list)
    source_url: str = ""
    default_files: Dict[str, str] = field(default_factory=dict)


DATASET_CONFIGS: Dict[str, DatasetConfig] = {
    "houston2013": DatasetConfig(
        name="Houston2013",
        spatial_shape=(349, 1905),
        raw_hsi_bands=144,
        clean_hsi_bands=144,
        lidar_channels=1,
        num_classes=15,
        spatial_resolution="2.5 m",
        noisy_band_indices=[],
        class_names=[
            "Healthy grass",
            "Stressed grass",
            "Synthetic grass",
            "Trees",
            "Soil",
            "Water",
            "Residential",
            "Commercial",
            "Road",
            "Highway",
            "Railway",
            "Parking Lot 1",
            "Parking Lot 2",
            "Tennis Court",
            "Running Track",
        ],
        source_url="https://hyperspectral.ee.uh.edu/?page_id=1075",
        default_files={
            "hsi": "Houston.mat",
            "lidar": "Houston_LiDAR.mat",
            "gt": "Houston_gt.mat",
        },
    ),
    "muufl": DatasetConfig(
        name="MUUFL",
        spatial_shape=(325, 220),
        raw_hsi_bands=72,
        clean_hsi_bands=64,
        lidar_channels=2,
        num_classes=11,
        spatial_resolution="0.54 m x 1.0 m (HSI), 0.6 m x 0.78 m (LiDAR)",
        noisy_band_indices=[0, 1, 2, 3, 68, 69, 70, 71],
        class_names=[
            "Trees",
            "Mostly grass",
            "Mixed ground surface",
            "Dirt and sand",
            "Road",
            "Water",
            "Building shadow",
            "Buildings",
            "Sidewalk",
            "Yellow curb",
            "Cloth panels",
        ],
        source_url="https://github.com/GatorSense/MUUFLGulfport/",
        default_files={
            "bundle": "muufl_gulfport_campus_w_lidar_1.mat",
            "hsi": "MUUFL_HSI.mat",
            "lidar": "MUUFL_LiDAR.mat",
            "gt": "MUUFL_gt.mat",
        },
    ),
    "trento": DatasetConfig(
        name="Trento",
        spatial_shape=(166, 600),
        raw_hsi_bands=63,
        clean_hsi_bands=63,
        lidar_channels=1,
        num_classes=6,
        spatial_resolution="1.0 m",
        noisy_band_indices=[],
        class_names=[
            "Apple trees",
            "Buildings",
            "Ground",
            "Woods",
            "Vineyard",
            "Roads",
        ],
        source_url="https://github.com/Ding-Kexin/IF_CALC",
        default_files={
            "hsi": "Trento_HSI.mat",
            "lidar": "Trento_LiDAR.mat",
            "gt": "Trento_gt.mat",
        },
    ),
}


@dataclass
class TrainConfig:
    """Training, splitting, and model hyperparameters."""

    dataset_name: str = "trento"
    data_dir: Path = Path("./data")
    output_dir: Path = Path("./outputs")
    patch_size: int = 15
    split_mode: str = "stratified_random"  # 'stratified_random' | 'spatial_block' | 'official'
    train_ratio: float = 0.10
    val_ratio: float = 0.10  # Held out from training budget or separate; test = 1 - train - val
    batch_size: int = 64
    epochs: int = 100
    lr: float = 0.005
    weight_decay: float = 1e-4
    scheduler: str = "cosine"  # 'cosine' | 'plateau' | 'none'
    early_stopping_patience: int = 20
    num_workers: int = 2
    seed: int = 42
    model_variant: str = "bissg_net"
    base_channels: int = 48
    dropout: float = 0.30
    use_amp: bool = True
    resume_checkpoint: Optional[Path] = None
