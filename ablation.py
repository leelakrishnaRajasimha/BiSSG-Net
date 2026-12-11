"""Ablation study registry and factory for BiSSG-Net."""

from typing import Dict

from model import BiSSGNet


ABLATION_VARIANTS: Dict[str, Dict[str, object]] = {
    "full": {
        "use_multiscale": True,
        "use_spectral_recal": True,
        "use_cross_interaction": True,
        "use_gated_fusion": True,
        "modality": "both",
        "description": "Full BiSSG-Net (all modules enabled)",
    },
    "no_cross_interaction": {
        "use_multiscale": True,
        "use_spectral_recal": True,
        "use_cross_interaction": False,
        "use_gated_fusion": True,
        "modality": "both",
        "description": "Without Symmetric FiLM cross-modal interaction",
    },
    "no_spectral_recal": {
        "use_multiscale": True,
        "use_spectral_recal": False,
        "use_cross_interaction": True,
        "use_gated_fusion": True,
        "modality": "both",
        "description": "Without ECA spectral feature recalibration",
    },
    "no_multiscale": {
        "use_multiscale": False,
        "use_spectral_recal": True,
        "use_cross_interaction": True,
        "use_gated_fusion": True,
        "modality": "both",
        "description": "Without Multi-Scale Dilated Spatial Pyramid",
    },
    "simple_fusion": {
        "use_multiscale": True,
        "use_spectral_recal": True,
        "use_cross_interaction": True,
        "use_gated_fusion": False,
        "modality": "both",
        "description": "Replaced Gated Residual Bottleneck Fusion with SimpleConcatFusion",
    },
    "hsi_only": {
        "use_multiscale": True,
        "use_spectral_recal": True,
        "use_cross_interaction": False,
        "use_gated_fusion": False,
        "modality": "hsi",
        "description": "HSI branch only (no LiDAR modality)",
    },
    "lidar_only": {
        "use_multiscale": False,
        "use_spectral_recal": False,
        "use_cross_interaction": False,
        "use_gated_fusion": False,
        "modality": "lidar",
        "description": "LiDAR branch only (no HSI modality)",
    },
}


def build_ablation_model(
    variant_name: str,
    hsi_bands: int,
    lidar_channels: int,
    num_classes: int,
    base_ch: int = 48,
    dropout: float = 0.30,
) -> BiSSGNet:
    """Instantiate a BiSSG-Net ablation variant by name."""
    if variant_name not in ABLATION_VARIANTS:
        raise ValueError(
            f"Unknown ablation variant '{variant_name}'. Available: {list(ABLATION_VARIANTS)}"
        )
    cfg = ABLATION_VARIANTS[variant_name]
    return BiSSGNet(
        hsi_bands=hsi_bands,
        lidar_channels=lidar_channels,
        num_classes=num_classes,
        base_ch=base_ch,
        dropout=dropout,
        use_multiscale=bool(cfg["use_multiscale"]),
        use_spectral_recal=bool(cfg["use_spectral_recal"]),
        use_cross_interaction=bool(cfg["use_cross_interaction"]),
        use_gated_fusion=bool(cfg["use_gated_fusion"]),
        modality=str(cfg["modality"]),
    )
