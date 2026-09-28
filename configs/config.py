"""
Configuration module for Multimodal Brain Cancer Segmentation Using CNN-Transformer Fusion.
Project Title: Multimodal Brain Cancer Segmentation Using CNN-Transformer Fusion
Model Name: hybrid_model
"""

import os
from dataclasses import dataclass, field
from typing import List, Tuple
import torch

try:
    _BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except Exception:
    _BASE_DIR = "."

@dataclass
class ModelConfig:
    model_name: str = "hybrid_model"
    in_channels: int = 4          # FLAIR, T1, T1ce, T2
    num_classes: int = 4          # 0:BG  1:NCR/NET  2:ED  3:ET
    cnn_channels: List[int] = field(default_factory=lambda: [32, 64, 128, 256])
    transformer_embed_dim: int = 256
    transformer_depth: int = 6    # Increased: deeper global context
    transformer_num_heads: int = 8
    transformer_mlp_ratio: float = 4.0
    transformer_dropout: float = 0.05  # Reduced: better fitting on small cohort
    fusion_type: str = "cross_attention"
    use_deep_supervision: bool = True
    dropout_rate: float = 0.05    # Reduced: crucial for 2-patient cohort

@dataclass
class DataConfig:
    data_dir: str = os.path.join(_BASE_DIR, "data")
    modalities: List[str] = field(default_factory=lambda: ["flair", "t1", "t1ce", "t2"])
    patch_size: Tuple[int, int, int] = (64, 64, 64)
    stride: Tuple[int, int, int] = (32, 32, 32)
    batch_size: int = 2
    num_workers: int = 2
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    crop_foreground: bool = True
    normalize_type: str = "zscore_nonzero"
    random_seed: int = 42

@dataclass
class TrainConfig:
    epochs: int = 30
    learning_rate: float = 5e-4        # Increased peak LR for OneCycleLR
    min_learning_rate: float = 1e-6
    weight_decay: float = 1e-4
    warmup_epochs: int = 3
    lr_scheduler: str = "onecycle"     # OneCycleLR for faster convergence
    patience: int = 10
    mixed_precision: bool = True
    gradient_accumulation_steps: int = 2   # Effective batch_size = 4
    max_grad_norm: float = 1.0
    dice_loss_weight: float = 0.5
    focal_loss_weight: float = 0.3
    ce_loss_weight: float = 0.2
    label_smoothing: float = 0.05      # Stabilizes cross-entropy training
    target_accuracy: float = 0.98
    use_sliding_window_eval: bool = True  # Full-volume eval for accurate metrics
    checkpoint_dir: str = os.path.join(_BASE_DIR, "checkpoints")
    graph_dir: str = os.path.join(_BASE_DIR, "graph")
    best_model_name: str = "best_hybrid_model.pth"
    latest_model_name: str = "latest_hybrid_model.pth"

@dataclass
class SystemConfig:
    def get_device(self) -> torch.device:
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    system: SystemConfig = field(default_factory=SystemConfig)

    def __post_init__(self):
        os.makedirs(self.train.checkpoint_dir, exist_ok=True)
        os.makedirs(self.train.graph_dir, exist_ok=True)

default_config = Config()
