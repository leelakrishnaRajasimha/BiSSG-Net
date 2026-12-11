"""Feature fusion modules for BiSSG-Net."""

import torch
import torch.nn as nn


class InvertedResidualBlock(nn.Module):
    """Compact MBConv-style residual block (1x1 expand -> 3x3 DW -> 1x1 project)."""

    def __init__(self, channels: int, expand_ratio: int = 2) -> None:
        super().__init__()
        hidden = channels * expand_ratio
        self.block = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                hidden,
                hidden,
                kernel_size=3,
                padding=1,
                groups=hidden,
                bias=False,
            ),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class GatedResidualBottleneckFusion(nn.Module):
    """Adaptive modality-gated fusion combining additive and bilinear interactions.

    Computes a spatial-channel modality gate alpha = sigmoid(Conv1x1([F_H, F_L])),
    forms a weighted blend F_blend = alpha * F_H + (1 - alpha) * F_L concatenated
    with element-wise product (F_H * F_L), projects to out_channels, and refines
    through two compact InvertedResidualBlocks.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.gate_conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels * 2, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )
        self.refine = nn.Sequential(
            InvertedResidualBlock(out_channels, expand_ratio=2),
            InvertedResidualBlock(out_channels, expand_ratio=2),
        )

    def forward(self, feat_hsi: torch.Tensor, feat_lidar: torch.Tensor) -> torch.Tensor:
        concat = torch.cat([feat_hsi, feat_lidar], dim=1)
        alpha = self.gate_conv(concat)
        f_blend = alpha * feat_hsi + (1.0 - alpha) * feat_lidar
        f_prod = feat_hsi * feat_lidar
        fused = self.proj(torch.cat([f_blend, f_prod], dim=1))
        return self.refine(fused)


class SimpleConcatFusion(nn.Module):
    """Plain concatenation + 1x1 projection baseline fusion for ablation."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels * 2, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, feat_hsi: torch.Tensor, feat_lidar: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([feat_hsi, feat_lidar], dim=1))
