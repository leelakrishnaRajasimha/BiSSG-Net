"""Baseline models: HSI-only CNN, LiDAR-only CNN, Simple Concat CNN, Compact FusAtNet, and SVM."""

from typing import Optional

import numpy as np
import torch
import torch.nn as nn


class HSIOnlyCNN(nn.Module):
    """Lightweight 2D+Spectral baseline CNN using only HSI patches."""

    def __init__(self, hsi_bands: int, num_classes: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(hsi_bands, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(96, num_classes),
        )

    def forward(
        self, x_hsi: torch.Tensor, x_lidar: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # x_hsi: (B, 1, Bands, P, P) -> squeeze channel dim to (B, Bands, P, P)
        x = x_hsi.squeeze(1)
        return self.head(self.features(x))


class LiDAROnlyCNN(nn.Module):
    """2D CNN baseline using only LiDAR patches."""

    def __init__(self, lidar_channels: int, num_classes: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(lidar_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(
        self, x_hsi: Optional[torch.Tensor] = None, x_lidar: torch.Tensor = None  # type: ignore
    ) -> torch.Tensor:
        return self.head(self.features(x_lidar))


class SimpleConcatCNN(nn.Module):
    """Early/late concatenation dual-branch 2D CNN baseline without attention or gating."""

    def __init__(
        self, hsi_bands: int, lidar_channels: int, num_classes: int, dropout: float = 0.3
    ) -> None:
        super().__init__()
        self.hsi_net = nn.Sequential(
            nn.Conv2d(hsi_bands, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.lidar_net = nn.Sequential(
            nn.Conv2d(lidar_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(96, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(96, num_classes),
        )

    def forward(self, x_hsi: torch.Tensor, x_lidar: torch.Tensor) -> torch.Tensor:
        fh = self.hsi_net(x_hsi.squeeze(1))
        fl = self.lidar_net(x_lidar)
        return self.head(self.fusion(torch.cat([fh, fl], dim=1)))


class CompactFusAtNet(nn.Module):
    """PyTorch re-implementation of dual-attention FusAtNet-style baseline (Mohla et al., 2020)."""

    def __init__(
        self, hsi_bands: int, lidar_channels: int, num_classes: int, dropout: float = 0.4
    ) -> None:
        super().__init__()
        self.hsi_feat = nn.Sequential(
            nn.Conv2d(hsi_bands, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        # Spectral self-attention
        self.spec_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(64, 16, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 64, kernel_size=1),
            nn.Sigmoid(),
        )
        # LiDAR spatial cross-attention mask
        self.lidar_attn = nn.Sequential(
            nn.Conv2d(lidar_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(64, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x_hsi: torch.Tensor, x_lidar: torch.Tensor) -> torch.Tensor:
        fh = self.hsi_feat(x_hsi.squeeze(1))
        fh = fh * self.spec_attn(fh)
        mask = self.lidar_attn(x_lidar)
        return self.classifier(fh * mask)


def run_svm_baseline(
    hsi_norm: np.ndarray,
    lidar_norm: np.ndarray,
    train_coords: np.ndarray,
    train_labels: np.ndarray,
    test_coords: np.ndarray,
    test_labels: np.ndarray,
) -> dict:
    """Train and evaluate an RBF-SVM baseline on stacked pixel-level HSI+LiDAR vectors."""
    from sklearn.svm import SVC  # type: ignore
    from evaluate import compute_classification_metrics

    tr_h = hsi_norm[train_coords[:, 0], train_coords[:, 1], :]
    tr_l = lidar_norm[train_coords[:, 0], train_coords[:, 1], :]
    ts_h = hsi_norm[test_coords[:, 0], test_coords[:, 1], :]
    ts_l = lidar_norm[test_coords[:, 0], test_coords[:, 1], :]

    x_train = np.concatenate([tr_h, tr_l], axis=1)
    x_test = np.concatenate([ts_h, ts_l], axis=1)

    clf = SVC(kernel="rbf", C=10.0, gamma="scale", random_state=42)
    clf.fit(x_train, train_labels)
    preds = clf.predict(x_test)
    return compute_classification_metrics(test_labels, preds)
