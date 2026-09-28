"""
Unit tests for hybrid_model architecture and components.
"""

import pytest
import torch
from models.hybrid_model import hybrid_model, HybridModel
from models.cnn_encoder import CNNEncoder
from models.transformer_block import GlobalTransformerEncoder
from models.fusion_module import CNNTransformerFusion

def test_cnn_encoder_shapes():
    # Input batch: 2, 4 channels (FLAIR, T1, T1ce, T2), 32x32x32 volume
    x = torch.randn(2, 4, 32, 32, 32)
    encoder = CNNEncoder(in_channels=4, channels=[16, 32, 64, 128], dropout=0.0)
    skips = encoder(x)

    assert len(skips) == 4
    assert skips[0].shape == (2, 16, 32, 32, 32)
    assert skips[1].shape == (2, 32, 16, 16, 16)
    assert skips[2].shape == (2, 64, 8, 8, 8)
    assert skips[3].shape == (2, 128, 4, 4, 4)

def test_transformer_encoder():
    x = torch.randn(2, 64, 4, 4, 4)
    trans = GlobalTransformerEncoder(in_channels=64, embed_dim=64, depth=2, num_heads=4)
    out, attn = trans(x)

    assert out.shape == (2, 64, 4, 4, 4)
    assert attn is not None

def test_fusion_module():
    cnn_f = torch.randn(2, 64, 4, 4, 4)
    trans_f = torch.randn(2, 64, 4, 4, 4)
    fusion = CNNTransformerFusion(channels=64, num_heads=4)
    fused = fusion(cnn_f, trans_f)

    assert fused.shape == (2, 64, 4, 4, 4)

def test_hybrid_model_forward():
    model = hybrid_model(
        in_channels=4,
        num_classes=4,
        cnn_channels=[16, 32, 64, 128],
        transformer_embed_dim=128,
        transformer_depth=2,
        transformer_num_heads=4,
        use_deep_supervision=False
    )
    model.eval()
    x = torch.randn(1, 4, 32, 32, 32)
    with torch.no_grad():
        out = model(x)

    assert out.shape == (1, 4, 32, 32, 32), f"Expected (1, 4, 32, 32, 32), got {out.shape}"
    print("hybrid_model forward pass test passed successfully!")

if __name__ == "__main__":
    test_cnn_encoder_shapes()
    test_transformer_encoder()
    test_fusion_module()
    test_hybrid_model_forward()
    print("All architecture unit tests passed!")
