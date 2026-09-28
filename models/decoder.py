"""
3D Progressive Segmentation Decoder Module with Attention Gated Skip Connections
and Deep Supervision for High-Precision Tumor Mask Generation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional

class AttentionGate3D(nn.Module):
    """
    3D Attention Gate.
    Filters the features propagated through skip connections,
    suppressing irrelevant background activations while highlighting tumor core and infiltrative edema.
    """
    def __init__(self, f_g: int, f_l: int, f_int: int):
        super().__init__()
        self.w_g = nn.Sequential(
            nn.Conv3d(f_g, f_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.InstanceNorm3d(f_int, affine=True)
        )
        self.w_x = nn.Sequential(
            nn.Conv3d(f_l, f_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.InstanceNorm3d(f_int, affine=True)
        )
        self.psi = nn.Sequential(
            nn.Conv3d(f_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.InstanceNorm3d(1, affine=True),
            nn.Sigmoid()
        )
        self.act = nn.GELU()

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # g: gating signal from deeper decoder stage (B, f_g, D, H, W)
        # x: skip connection from encoder (B, f_l, D, H, W)
        g1 = self.w_g(g)
        x1 = self.w_x(x)
        psi = self.act(g1 + x1)
        alpha = self.psi(psi)
        return x * alpha


class DecoderBlock3D(nn.Module):
    """
    Decoder block with trilinear upsampling, concatenation with gated skip connection,
    and residual 3D convolutions.
    """
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int, dropout: float = 0.1):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False)
        self.attn_gate = AttentionGate3D(f_g=in_channels, f_l=skip_channels, f_int=out_channels)

        total_in = in_channels + skip_channels
        self.conv = nn.Sequential(
            nn.Conv3d(total_in, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.GELU(),
            nn.Dropout3d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.GELU()
        )

        self.shortcut = nn.Sequential(
            nn.Conv3d(total_in, out_channels, kernel_size=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True)
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x_up = self.upsample(x)
        # Align spatial sizes if needed
        if x_up.shape[2:] != skip.shape[2:]:
            x_up = F.interpolate(x_up, size=skip.shape[2:], mode="trilinear", align_corners=False)

        skip_gated = self.attn_gate(g=x_up, x=skip)
        cat = torch.cat([x_up, skip_gated], dim=1)
        res = self.shortcut(cat)
        out = self.conv(cat) + res
        return out


class SegmentationDecoder(nn.Module):
    """
    Multi-stage 3D Segmentation Decoder with Deep Supervision.
    Takes fused bottleneck features and encoder skip connections [f1, f2, f3]
    to reconstruct high-resolution multi-class tumor segmentation masks.
    """
    def __init__(
        self,
        encoder_channels: List[int] = [32, 64, 128, 256],
        num_classes: int = 4,
        use_deep_supervision: bool = True,
        dropout: float = 0.1
    ):
        super().__init__()
        self.use_deep_supervision = use_deep_supervision
        c0, c1, c2, c3 = encoder_channels

        # Decoder Stage 3: takes bottleneck (c3) and skip f3 (c2) -> out c2
        self.dec3 = DecoderBlock3D(in_channels=c3, skip_channels=c2, out_channels=c2, dropout=dropout)

        # Decoder Stage 2: takes dec3 output (c2) and skip f2 (c1) -> out c1
        self.dec2 = DecoderBlock3D(in_channels=c2, skip_channels=c1, out_channels=c1, dropout=dropout)

        # Decoder Stage 1: takes dec2 output (c1) and skip f1 (c0) -> out c0
        self.dec1 = DecoderBlock3D(in_channels=c1, skip_channels=c0, out_channels=c0, dropout=dropout)

        # Final Segmentation Head
        self.final_head = nn.Conv3d(c0, num_classes, kernel_size=1)

        # Deep Supervision auxiliary heads
        if use_deep_supervision:
            self.ds_head3 = nn.Conv3d(c2, num_classes, kernel_size=1)
            self.ds_head2 = nn.Conv3d(c1, num_classes, kernel_size=1)

    def forward(self, bottleneck: torch.Tensor, skips: List[torch.Tensor]) -> List[torch.Tensor]:
        f1, f2, f3 = skips[0], skips[1], skips[2]

        d3 = self.dec3(bottleneck, f3)
        d2 = self.dec2(d3, f2)
        d1 = self.dec1(d2, f1)

        final_out = self.final_head(d1)

        if self.use_deep_supervision and self.training:
            # Upsample intermediate predictions to target resolution
            ds2 = F.interpolate(self.ds_head2(d2), size=final_out.shape[2:], mode="trilinear", align_corners=False)
            ds3 = F.interpolate(self.ds_head3(d3), size=final_out.shape[2:], mode="trilinear", align_corners=False)
            return [final_out, ds2, ds3]

        return [final_out]
