"""
CNN-Transformer Feature Fusion Module.
Bridges local convolutional representations (sharp edges, boundaries)
and global self-attention contextual embeddings (tumor mass relationships, whole-brain topology).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

class CrossAttention3DFusion(nn.Module):
    """
    Cross-Attention Fusion Layer.
    Uses Transformer global features as Query (Q) to attend to CNN local features as Key/Value (K, V).
    This guides the model to attend to exact tumor boundaries using global semantic understanding.
    """
    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, cnn_feat: torch.Tensor, trans_feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            cnn_feat: (B, C, D, H, W)
            trans_feat: (B, C, D, H, W)
        """
        B, C, D, H, W = cnn_feat.shape
        N = D * H * W

        # Flatten into sequences
        f_cnn = cnn_feat.flatten(2).transpose(1, 2)    # (B, N, C)
        f_trans = trans_feat.flatten(2).transpose(1, 2) # (B, N, C)

        # Cross attention: Query from trans, Key/Value from CNN
        q = self.q_proj(f_trans).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(f_cnn).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(f_cnn).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)

        fused = (attn @ v).permute(0, 2, 1, 3).reshape(B, N, C)
        fused = self.out_proj(fused)

        # Residual connection with trans_feat + norm
        fused = self.norm(fused + f_trans)

        # Reshape back to 3D volume
        return fused.transpose(1, 2).reshape(B, C, D, H, W)


class AdaptiveChannelSpatialFusion(nn.Module):
    """
    Adaptive Channel and Spatial Attention Fusion (ACSF).
    Dynamically weighs channel-wise importance and voxel-level spatial salience
    between CNN and Transformer streams.
    """
    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        # Channel attention (Global Average Pooling + MLP)
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.max_pool = nn.AdaptiveMaxPool3d(1)
        mid_channels = max(8, in_channels // reduction)

        self.channel_mlp = nn.Sequential(
            nn.Conv3d(in_channels * 2, mid_channels, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv3d(mid_channels, in_channels * 2, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

        # Spatial attention (7x7x7 conv over channel-pooled features)
        self.spatial_conv = nn.Sequential(
            nn.Conv3d(2, 1, kernel_size=3, padding=1, bias=False),
            nn.Sigmoid()
        )

        # Output projection
        self.proj = nn.Sequential(
            nn.Conv3d(in_channels * 2, in_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(in_channels, affine=True),
            nn.GELU()
        )

    def forward(self, cnn_feat: torch.Tensor, trans_feat: torch.Tensor) -> torch.Tensor:
        # Concatenate along channel dimension: (B, 2*C, D, H, W)
        concat = torch.cat([cnn_feat, trans_feat], dim=1)

        # Channel Attention
        avg_out = self.avg_pool(concat)
        max_out = torch.amax(concat, dim=(2, 3, 4), keepdim=True)
        ch_weight = self.channel_mlp(avg_out + max_out)
        calibrated = concat * ch_weight

        # Spatial Attention
        sp_avg = torch.mean(calibrated, dim=1, keepdim=True)
        sp_max, _ = torch.max(calibrated, dim=1, keepdim=True)
        sp_concat = torch.cat([sp_avg, sp_max], dim=1)
        sp_weight = self.spatial_conv(sp_concat)
        calibrated = calibrated * sp_weight

        # Project back to in_channels
        out = self.proj(calibrated)
        return out


class CNNTransformerFusion(nn.Module):
    """
    Dual-Stage Fusion Engine:
    Combines Cross-Attention with Adaptive Channel/Spatial Fusion for optimal representation.
    """
    def __init__(self, channels: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.cross_attn = CrossAttention3DFusion(dim=channels, num_heads=num_heads, dropout=dropout)
        self.adaptive_fusion = AdaptiveChannelSpatialFusion(in_channels=channels)

    def forward(self, cnn_feat: torch.Tensor, trans_feat: torch.Tensor) -> torch.Tensor:
        # Cross-attended features
        cross_out = self.cross_attn(cnn_feat, trans_feat)
        # Fused with adaptive weighting
        fused = self.adaptive_fusion(cnn_feat, cross_out)
        return fused
