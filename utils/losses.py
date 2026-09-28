"""
Loss Functions for Multimodal Brain Cancer Segmentation.
Combines Soft Dice Loss, Focal Loss, and Cross-Entropy Loss to handle extreme class imbalance
between small tumor lesions and vast healthy brain / background volume.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Union

class MulticlassDiceLoss(nn.Module):
    """
    Multiclass Soft Dice Loss for 3D volumetric segmentation.
    Ignores or downweights background class to focus optimization on active tumor sub-regions.
    """
    def __init__(self, num_classes: int = 4, smooth: float = 1e-5, include_background: bool = False):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth
        self.include_background = include_background

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        logits: (B, C, D, H, W)
        targets: (B, D, H, W) with integer class labels {0, 1, ..., C-1}
        """
        probs = F.softmax(logits, dim=1)
        targets_onehot = F.one_hot(targets, num_classes=self.num_classes)  # (B, D, H, W, C)
        targets_onehot = targets_onehot.permute(0, 4, 1, 2, 3).float()     # (B, C, D, H, W)

        start_idx = 0 if self.include_background else 1

        # Calculate dice per class
        dims = (2, 3, 4)
        intersection = torch.sum(probs[:, start_idx:] * targets_onehot[:, start_idx:], dim=dims)
        cardinality = torch.sum(probs[:, start_idx:] + targets_onehot[:, start_idx:], dim=dims)

        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        dice_loss = 1.0 - torch.mean(dice)
        return dice_loss


class MulticlassFocalLoss(nn.Module):
    """
    Focal Loss for hard-example mining in imbalanced 3D medical segmentation.
    Downweights easy background voxels and emphasizes ambiguous infiltrative tumor boundaries.
    """
    def __init__(self, gamma: float = 2.0, alpha: Optional[torch.Tensor] = None, reduction: str = "mean"):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Cross entropy loss per voxel
        ce_loss = F.cross_entropy(logits, targets, reduction='none')  # (B, D, H, W)
        pt = torch.exp(-ce_loss)  # probability of true class
        focal_loss = ((1.0 - pt) ** self.gamma) * ce_loss

        if self.alpha is not None:
            if self.alpha.device != logits.device:
                self.alpha = self.alpha.to(logits.device)
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


class HybridComboLoss(nn.Module):
    """
    Compound Loss Function:
        L_total = w_dice * L_Dice + w_focal * L_Focal + w_ce * L_CE
    Supports deep supervision auxiliary outputs.
    """
    def __init__(
        self,
        num_classes: int = 4,
        w_dice: float = 0.5,
        w_focal: float = 0.3,
        w_ce: float = 0.2,
        ds_weights: List[float] = [1.0, 0.5, 0.25]
    ):
        super().__init__()
        self.w_dice = w_dice
        self.w_focal = w_focal
        self.w_ce = w_ce
        self.ds_weights = ds_weights

        self.dice_loss = MulticlassDiceLoss(num_classes=num_classes, include_background=False)
        self.focal_loss = MulticlassFocalLoss(gamma=2.0)
        self.ce_loss = nn.CrossEntropyLoss()

    def _compute_single_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        l_dice = self.dice_loss(logits, targets)
        l_focal = self.focal_loss(logits, targets)
        l_ce = self.ce_loss(logits, targets)
        return self.w_dice * l_dice + self.w_focal * l_focal + self.w_ce * l_ce

    def forward(self, outputs: Union[torch.Tensor, List[torch.Tensor]], targets: torch.Tensor) -> torch.Tensor:
        if isinstance(outputs, list):
            total_loss = 0.0
            for i, out in enumerate(outputs):
                weight = self.ds_weights[i] if i < len(self.ds_weights) else 0.1
                total_loss += weight * self._compute_single_loss(out, targets)
            return total_loss
        else:
            return self._compute_single_loss(outputs, targets)
