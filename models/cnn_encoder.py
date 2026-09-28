"""
CNN-based Local Feature Extraction Module.
Captures high-resolution local spatial details, micro-infiltrative tumor borders,
and high-frequency anatomical texture from multimodal 3D brain MRI.
"""

import torch
import torch.nn as nn
from typing import List, Tuple

class Conv3DBlock(nn.Module):
    """
    3D Residual Convolutional Block with Instance Normalization and GELU activation.
    Designed specifically for volumetric medical imaging to avoid batch size 1 instability.
    """
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, dropout: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv3d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.norm1 = nn.InstanceNorm3d(out_channels, affine=True)
        self.act1 = nn.GELU()
        self.dropout = nn.Dropout3d(dropout) if dropout > 0 else nn.Identity()

        self.conv2 = nn.Conv3d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.norm2 = nn.InstanceNorm3d(out_channels, affine=True)
        self.act2 = nn.GELU()

        # Residual shortcut connection
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.InstanceNorm3d(out_channels, affine=True)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.shortcut(x)
        out = self.act1(self.norm1(self.conv1(x)))
        out = self.dropout(out)
        out = self.norm2(self.conv2(out))
        out = self.act2(out + res)
        return out


class CNNEncoder(nn.Module):
    """
    Hierarchical 3D CNN Feature Extractor.
    Extracts multi-scale local feature representations across 4 resolution stages.
    Inputs: (B, C_in, D, H, W) where C_in is 4 (FLAIR, T1, T1ce, T2).
    Outputs: Multi-scale feature maps [F1, F2, F3, F4].
    """
    def __init__(
        self,
        in_channels: int = 4,
        channels: List[int] = [32, 64, 128, 256],
        dropout: float = 0.1
    ):
        super().__init__()
        self.channels = channels

        # Initial stem
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, channels[0], kernel_size=3, stride=1, padding=1, bias=False),
            nn.InstanceNorm3d(channels[0], affine=True),
            nn.GELU()
        )

        # Stage 1: Full resolution features (D, H, W)
        self.stage1 = Conv3DBlock(channels[0], channels[0], stride=1, dropout=dropout)

        # Stage 2: 1/2 resolution (D/2, H/2, W/2)
        self.stage2 = nn.Sequential(
            Conv3DBlock(channels[0], channels[1], stride=2, dropout=dropout),
            Conv3DBlock(channels[1], channels[1], stride=1, dropout=dropout)
        )

        # Stage 3: 1/4 resolution (D/4, H/4, W/4)
        self.stage3 = nn.Sequential(
            Conv3DBlock(channels[1], channels[2], stride=2, dropout=dropout),
            Conv3DBlock(channels[2], channels[2], stride=1, dropout=dropout)
        )

        # Stage 4: 1/8 resolution (D/8, H/8, W/8) - Deep semantic local features
        self.stage4 = nn.Sequential(
            Conv3DBlock(channels[2], channels[3], stride=2, dropout=dropout),
            Conv3DBlock(channels[3], channels[3], stride=1, dropout=dropout)
        )

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        x0 = self.stem(x)
        f1 = self.stage1(x0)  # Shape: (B, C0, D, H, W)
        f2 = self.stage2(f1)  # Shape: (B, C1, D/2, H/2, W/2)
        f3 = self.stage3(f2)  # Shape: (B, C2, D/4, H/4, W/4)
        f4 = self.stage4(f3)  # Shape: (B, C3, D/8, H/8, W/8)
        return [f1, f2, f3, f4]
