"""
Transformer-based Global Contextual Modeling Module.
Models long-range volumetric dependencies across entire brain MRI volumes,
capturing anatomical context and distant tumor satellite lesions.
"""

import math
import torch
import torch.nn as nn
from typing import Optional, Tuple

class PatchEmbed3D(nn.Module):
    """
    3D Patch Embedding layer.
    Splits 3D feature volume into non-overlapping patches and projects them to embed_dim.
    """
    def __init__(self, in_channels: int, embed_dim: int, patch_size: Tuple[int, int, int] = (2, 2, 2)):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv3d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
            bias=False
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int, int]]:
        # x shape: (B, C, D, H, W)
        x_proj = self.proj(x)  # (B, embed_dim, D', H', W')
        grid_size = (x_proj.shape[2], x_proj.shape[3], x_proj.shape[4])
        # Flatten spatial dims into sequence of tokens: (B, embed_dim, N) -> (B, N, embed_dim)
        tokens = x_proj.flatten(2).transpose(1, 2)
        tokens = self.norm(tokens)
        return tokens, grid_size


class MultiHeadSelfAttention3D(nn.Module):
    """
    Multi-Head Self-Attention with scaled dot-product attention and relative position bias.
    """
    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = True, attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divisible by num_heads {num_heads}."
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, N, C)
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # each: (B, num_heads, N, head_dim)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn_weights = attn
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out, attn_weights


class MLP(nn.Module):
    """
    Two-layer Feed-Forward Network with GELU non-linearity.
    """
    def __init__(self, in_features: int, hidden_features: Optional[int] = None, out_features: Optional[int] = None, drop: float = 0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features * 4
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class TransformerBlock(nn.Module):
    """
    Standard Pre-LN Transformer Encoder Block.
    """
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention3D(dim, num_heads=num_heads, attn_drop=dropout, proj_drop=dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(in_features=dim, hidden_features=int(dim * mlp_ratio), drop=dropout)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Pre-LN architecture for stable training
        norm_x = self.norm1(x)
        attn_out, attn_weights = self.attn(norm_x)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, attn_weights


class GlobalTransformerEncoder(nn.Module):
    """
    Volumetric Global Transformer Contextual Modeling Stack.
    Accepts deep feature representation from CNN stage or raw MRI patches,
    computes multi-layer global self-attention, and reshapes back to 3D feature volume.
    """
    def __init__(
        self,
        in_channels: int = 256,
        embed_dim: int = 256,
        depth: int = 4,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1
    ):
        super().__init__()
        self.embed_dim = embed_dim
        # Optional input projection if in_channels != embed_dim
        if in_channels != embed_dim:
            self.input_proj = nn.Conv3d(in_channels, embed_dim, kernel_size=1)
        else:
            self.input_proj = nn.Identity()

        self.blocks = nn.ModuleList([
            TransformerBlock(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, dropout=dropout)
            for _ in range(depth)
        ])
        self.final_norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: 3D feature tensor of shape (B, C, D, H, W)
        Returns:
            out: Contextually modeled 3D feature tensor of shape (B, embed_dim, D, H, W)
            last_attn: Attention weights from the final transformer layer (for visualization)
        """
        x = self.input_proj(x)
        B, C, D, H, W = x.shape

        # Flatten into tokens: (B, D*H*W, C)
        tokens = x.flatten(2).transpose(1, 2)

        last_attn = None
        for block in self.blocks:
            tokens, last_attn = block(tokens)

        tokens = self.final_norm(tokens)

        # Reshape back to 3D spatial tensor: (B, C, D, H, W)
        out = tokens.transpose(1, 2).reshape(B, C, D, H, W)
        return out, last_attn
