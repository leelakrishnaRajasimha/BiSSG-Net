"""Attention and cross-modal interaction modules for BiSSG-Net."""

import math
from typing import Tuple

import torch
import torch.nn as nn


class SpectralECARecalibration(nn.Module):
    """Lightweight 1D-Conv Efficient Channel Attention for spectral recalibration.

    Unlike CBAM's dual-pooling + dimensionality-reduction MLP in AFC-CNN,
    this module preserves full channel dimensionality and captures local
    cross-band spectral dependencies using an adaptive 1D convolution.
    """

    def __init__(self, channels: int, gamma: int = 2, b: int = 1) -> None:
        super().__init__()
        t = int(abs((math.log2(max(channels, 2)) + b) / gamma))
        k_size = t if t % 2 == 1 else t + 1
        k_size = max(3, k_size)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv1d = nn.Conv1d(
            in_channels=1,
            out_channels=1,
            kernel_size=k_size,
            padding=k_size // 2,
            bias=False,
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        y = self.pool(x).squeeze(-1).transpose(-1, -2)  # (B, 1, C)
        y = self.conv1d(y).transpose(-1, -2).unsqueeze(-1)  # (B, C, 1, 1)
        weights = self.sigmoid(y)
        return x * weights


class SymmetricFiLMInteraction(nn.Module):
    """Bidirectional cross-modal interaction via Spatial FiLM & Spectral Gating.

    1. LiDAR -> HSI: Predicts spatial scale (gamma) and shift (beta) maps from
       encoded LiDAR features to sharpen elevation boundaries in HSI features.
    2. HSI -> LiDAR: Uses global HSI spectral context to gate LiDAR channels,
       suppressing ambiguous elevation cues on spectrally distinct flat surfaces.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        # LiDAR -> HSI pixel-wise FiLM generator
        self.lidar_to_film = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels * 2, kernel_size=1, bias=True),
        )
        # HSI -> LiDAR global spectral context gate
        self.hsi_pool = nn.AdaptiveAvgPool2d(1)
        self.hsi_to_gate = nn.Sequential(
            nn.Conv2d(channels, max(8, channels // 4), kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(max(8, channels // 4), channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(
        self, feat_hsi: torch.Tensor, feat_lidar: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # LiDAR modulates HSI spatially
        film_params = self.lidar_to_film(feat_lidar)
        gamma, beta = torch.chunk(film_params, 2, dim=1)
        hsi_modulated = feat_hsi * (1.0 + torch.tanh(gamma)) + beta

        # HSI gates LiDAR channel-wise
        spectral_gate = self.hsi_to_gate(self.hsi_pool(feat_hsi))
        lidar_gated = feat_lidar * spectral_gate

        return hsi_modulated, lidar_gated
