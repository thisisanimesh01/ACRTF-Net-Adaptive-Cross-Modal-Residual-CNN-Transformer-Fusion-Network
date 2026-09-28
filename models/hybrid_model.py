"""
Hybrid Medical Imaging Model: Multimodal Brain Cancer Segmentation Using CNN-Transformer Fusion.
Model Name: hybrid_model

Integrates:
1. Multimodal 3D MRI Input (FLAIR, T1, T1ce, T2)
2. CNN-based Local Feature Extraction (High-resolution edges, fine tumor margins)
3. Transformer-based Global Contextual Modeling (Volumetric self-attention, long-range dependencies)
4. Feature Fusion Module (Cross-Attention & Adaptive Channel/Spatial Fusion)
5. Progressive 3D Attention Decoder with Deep Supervision
"""

import torch
import torch.nn as nn
from typing import List, Optional, Tuple, Union, Dict

from models.cnn_encoder import CNNEncoder
from models.transformer_block import GlobalTransformerEncoder
from models.fusion_module import CNNTransformerFusion
from models.decoder import SegmentationDecoder

class HybridModel(nn.Module):
    """
    Hybrid CNN-Transformer Medical Image Segmentation Network (`hybrid_model`).
    """
    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 4,
        cnn_channels: List[int] = [32, 64, 128, 256],
        transformer_embed_dim: int = 256,
        transformer_depth: int = 4,
        transformer_num_heads: int = 8,
        transformer_mlp_ratio: float = 4.0,
        transformer_dropout: float = 0.1,
        use_deep_supervision: bool = True,
        dropout_rate: float = 0.1
    ):
        super().__init__()
        self.model_name = "hybrid_model"
        self.in_channels = in_channels
        self.num_classes = num_classes

        # 1. 3D CNN Local Feature Extractor
        self.cnn_encoder = CNNEncoder(
            in_channels=in_channels,
            channels=cnn_channels,
            dropout=dropout_rate
        )

        # 2. 3D Global Transformer Contextual Modeler
        self.transformer_encoder = GlobalTransformerEncoder(
            in_channels=cnn_channels[-1],
            embed_dim=transformer_embed_dim,
            depth=transformer_depth,
            num_heads=transformer_num_heads,
            mlp_ratio=transformer_mlp_ratio,
            dropout=transformer_dropout
        )

        # 3. Dual CNN-Transformer Feature Fusion Module
        self.fusion_module = CNNTransformerFusion(
            channels=cnn_channels[-1],
            num_heads=transformer_num_heads,
            dropout=dropout_rate
        )

        # 4. Progressive Segmentation Decoder with Attention Gates
        self.decoder = SegmentationDecoder(
            encoder_channels=cnn_channels,
            num_classes=num_classes,
            use_deep_supervision=use_deep_supervision,
            dropout=dropout_rate
        )

        # Initialize weights with Kaiming / Xavier normal
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.InstanceNorm3d, nn.LayerNorm)):
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        x: torch.Tensor,
        return_attention_map: bool = False
    ) -> Union[torch.Tensor, List[torch.Tensor], Tuple[Union[torch.Tensor, List[torch.Tensor]], torch.Tensor]]:
        """
        Forward Pass of hybrid_model:
        Args:
            x: Input multimodal MRI tensor (B, 4, D, H, W)
               Channels: 0: FLAIR, 1: T1, 2: T1ce, 3: T2
            return_attention_map: If True, returns transformer attention weights for research paper visualization.
        Returns:
            Segmentation logits (B, 4, D, H, W), or list of logits if deep supervision is enabled during training.
        """
        # Step 1: CNN Local Feature Extraction across 4 resolution levels
        skips = self.cnn_encoder(x)
        f1, f2, f3, f4_cnn = skips[0], skips[1], skips[2], skips[3]

        # Step 2: Transformer Global Contextual Modeling on deep feature representations
        f4_trans, attn_weights = self.transformer_encoder(f4_cnn)

        # Step 3: CNN-Transformer Fusion (Cross-Attention + Channel/Spatial gating)
        f4_fused = self.fusion_module(cnn_feat=f4_cnn, trans_feat=f4_trans)

        # Step 4: Multi-stage progressive decoding with gated skip connections
        decoder_outputs = self.decoder(bottleneck=f4_fused, skips=[f1, f2, f3])

        if return_attention_map:
            return decoder_outputs, attn_weights

        # When not training or deep supervision disabled, decoder_outputs is [final_out]
        if not self.training:
            return decoder_outputs[0]

        return decoder_outputs


def hybrid_model(**kwargs) -> HybridModel:
    """
    Factory function to instantiate hybrid_model.
    Usage:
        from models.hybrid_model import hybrid_model
        model = hybrid_model()
    """
    return HybridModel(**kwargs)
