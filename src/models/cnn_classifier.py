"""Task 2: Custom 2D CNN Audio Classifier built from scratch with PyTorch nn.Module."""

from typing import Tuple

import torch
import torch.nn as nn


class ConvBlock2D(nn.Module):
    """Standard 2D Convolutional block: Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        pool_size: Tuple[int, int] = (2, 2),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        layers = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=pool_size),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(p=dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class MelSpectrogramCNN(nn.Module):
    """Custom 4-block 2D CNN treating a log-Mel-Spectrogram as a single-channel image.

    Input shape:  (batch_size, 1, 64, 101)
    Output shape: (batch_size, num_classes)
    """

    def __init__(self, num_classes: int = 10, dropout: float = 0.25) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock2D(1, 32, kernel_size=3, pool_size=(2, 2), dropout=0.05),
            ConvBlock2D(32, 64, kernel_size=3, pool_size=(2, 2), dropout=0.10),
            ConvBlock2D(64, 128, kernel_size=3, pool_size=(2, 2), dropout=0.15),
            ConvBlock2D(128, 256, kernel_size=3, pool_size=(2, 2), dropout=0.15),
        )
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.global_pool(x)
        return self.classifier(x)
