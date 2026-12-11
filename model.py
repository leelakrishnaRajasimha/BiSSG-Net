"""BiSSG-Net: Bi-Directional Spectral-Spatial Gated Fusion Network."""

from typing import Optional

import torch
import torch.nn as nn

from attention_modules import SpectralECARecalibration, SymmetricFiLMInteraction
from fusion_modules import GatedResidualBottleneckFusion, SimpleConcatFusion


class FactorizedSpectralSpatialConv(nn.Module):
    """(2+1)D factorized convolution: spectral 1D-3D conv followed by spatial 3D conv."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        spectral_k: int = 7,
        spectral_stride: int = 2,
    ) -> None:
        super().__init__()
        self.spectral_conv = nn.Sequential(
            nn.Conv3d(
                in_ch,
                out_ch,
                kernel_size=(spectral_k, 1, 1),
                stride=(spectral_stride, 1, 1),
                padding=(spectral_k // 2, 0, 0),
                bias=False,
            ),
            nn.BatchNorm3d(out_ch),
            nn.SiLU(inplace=True),
        )
        self.spatial_conv = nn.Sequential(
            nn.Conv3d(
                out_ch,
                out_ch,
                kernel_size=(1, 3, 3),
                stride=1,
                padding=(0, 1, 1),
                bias=False,
            ),
            nn.BatchNorm3d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial_conv(self.spectral_conv(x))


class MultiScaleDilatedPyramid(nn.Module):
    """Parallel 1x1, 3x3 (d=1), and 3x3 (d=2) dilated spatial pyramid."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        branch_ch = out_ch // 3
        rem_ch = out_ch - branch_ch * 2
        self.b1 = nn.Sequential(
            nn.Conv2d(in_ch, branch_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.SiLU(inplace=True),
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(in_ch, branch_ch, kernel_size=3, padding=1, dilation=1, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.SiLU(inplace=True),
        )
        self.b3 = nn.Sequential(
            nn.Conv2d(in_ch, rem_ch, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(rem_ch),
            nn.SiLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([self.b1(x), self.b2(x), self.b3(x)], dim=1)
        return self.fuse(out)


class HSIEncoderBranch(nn.Module):
    """Factorized Spectral-Spatial Multi-Scale Encoder with ECA recalibration."""

    def __init__(
        self,
        hsi_bands: int,
        base_ch: int = 48,
        use_multiscale: bool = True,
        use_spectral_recal: bool = True,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            FactorizedSpectralSpatialConv(1, 16, spectral_k=7, spectral_stride=2),
            FactorizedSpectralSpatialConv(16, 24, spectral_k=5, spectral_stride=2),
        )
        # Collapse remaining spectral dimension via adaptive pooling to 1
        # so any HSI band count (144, 64, 63) maps cleanly to (B, 24, P, P)
        self.spectral_pool = nn.AdaptiveAvgPool3d((1, None, None))
        self.proj2d = nn.Sequential(
            nn.Conv2d(24, base_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch),
            nn.SiLU(inplace=True),
        )
        self.use_multiscale = use_multiscale
        if use_multiscale:
            self.spatial_block = MultiScaleDilatedPyramid(base_ch, base_ch)
        else:
            self.spatial_block = nn.Sequential(
                nn.Conv2d(base_ch, base_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(base_ch),
                nn.SiLU(inplace=True),
            )
        self.use_spectral_recal = use_spectral_recal
        self.recal = SpectralECARecalibration(base_ch) if use_spectral_recal else nn.Identity()

    def forward(self, x_hsi: torch.Tensor) -> torch.Tensor:
        # x_hsi: (B, 1, Bands, P, P)
        f = self.stem(x_hsi)
        f = self.spectral_pool(f).squeeze(2)  # (B, 24, P, P)
        f = self.proj2d(f)
        f = self.spatial_block(f)
        return self.recal(f)


class LiDAREncoderBranch(nn.Module):
    """Multi-Channel Structural Pyramid Encoder supporting 1 or 2+ LiDAR channels."""

    def __init__(self, lidar_channels: int, base_ch: int = 48) -> None:
        super().__init__()
        mid_ch = max(16, base_ch // 2)
        self.block1 = nn.Sequential(
            nn.Conv2d(lidar_channels, mid_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(mid_ch, base_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch),
            nn.SiLU(inplace=True),
        )
        self.res_conv = nn.Sequential(
            nn.Conv2d(base_ch, base_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(base_ch, base_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x_lidar: torch.Tensor) -> torch.Tensor:
        # x_lidar: (B, C_L, P, P)
        f = self.block2(self.block1(x_lidar))
        return self.act(f + self.res_conv(f))


class BiSSGNet(nn.Module):
    """Bi-Directional Spectral-Spatial Gated Fusion Network."""

    def __init__(
        self,
        hsi_bands: int,
        lidar_channels: int,
        num_classes: int,
        base_ch: int = 48,
        dropout: float = 0.30,
        use_multiscale: bool = True,
        use_spectral_recal: bool = True,
        use_cross_interaction: bool = True,
        use_gated_fusion: bool = True,
        modality: str = "both",  # 'both' | 'hsi' | 'lidar'
    ) -> None:
        super().__init__()
        self.modality = modality
        self.use_cross_interaction = use_cross_interaction

        if modality in ("both", "hsi"):
            self.hsi_encoder = HSIEncoderBranch(
                hsi_bands=hsi_bands,
                base_ch=base_ch,
                use_multiscale=use_multiscale,
                use_spectral_recal=use_spectral_recal,
            )
        if modality in ("both", "lidar"):
            self.lidar_encoder = LiDAREncoderBranch(
                lidar_channels=lidar_channels,
                base_ch=base_ch,
            )

        if modality == "both":
            self.cross_interaction = (
                SymmetricFiLMInteraction(base_ch) if use_cross_interaction else None
            )
            fused_ch = base_ch * 2
            self.fusion = (
                GatedResidualBottleneckFusion(base_ch, fused_ch)
                if use_gated_fusion
                else SimpleConcatFusion(base_ch, fused_ch)
            )
            head_in = fused_ch * 2
        else:
            head_in = base_ch * 2

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.gmp = nn.AdaptiveMaxPool2d(1)
        self.classifier = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(
        self, x_hsi: Optional[torch.Tensor] = None, x_lidar: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if self.modality == "hsi":
            assert x_hsi is not None
            feat = self.hsi_encoder(x_hsi)
        elif self.modality == "lidar":
            assert x_lidar is not None
            feat = self.lidar_encoder(x_lidar)
        else:
            assert x_hsi is not None and x_lidar is not None
            f_h = self.hsi_encoder(x_hsi)
            f_l = self.lidar_encoder(x_lidar)
            if self.cross_interaction is not None:
                f_h, f_l = self.cross_interaction(f_h, f_l)
            feat = self.fusion(f_h, f_l)

        pooled = torch.cat(
            [self.gap(feat).flatten(1), self.gmp(feat).flatten(1)], dim=1
        )
        return self.classifier(pooled)
