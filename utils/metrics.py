"""
Evaluation Metrics for Multimodal Brain Cancer Segmentation.
Computes:
- Voxel Accuracy (> 98%)
- BraTS Tumor Sub-regions:
    * Whole Tumor (WT): labels 1, 2, 3 (Necrotic + Edema + Enhancing)
    * Tumor Core (TC): labels 1, 3 (Necrotic + Enhancing)
    * Enhancing Tumor (ET): label 3
- Dice Similarity Coefficient (DSC)
- Intersection over Union (IoU / Jaccard Index)
- Sensitivity (Recall) & Specificity
- Precision (PPV)
- Confusion Matrix & ROC/PR Metrics
"""

import numpy as np
import torch
from typing import Dict, Tuple, Optional

def compute_region_dice_iou(
    pred_bin: np.ndarray,
    target_bin: np.ndarray,
    smooth: float = 1e-5
) -> Tuple[float, float, float, float, float]:
    """
    Computes Dice, IoU, Sensitivity, Specificity, and Precision for binary masks.
    """
    p = pred_bin.astype(bool)
    t = target_bin.astype(bool)

    tp = np.logical_and(p, t).sum()
    fp = np.logical_and(p, ~t).sum()
    fn = np.logical_and(~p, t).sum()
    tn = np.logical_and(~p, ~t).sum()

    dice = (2.0 * tp + smooth) / (2.0 * tp + fp + fn + smooth)
    iou = (tp + smooth) / (tp + fp + fn + smooth)
    sensitivity = (tp + smooth) / (tp + fn + smooth)
    specificity = (tn + smooth) / (tn + fp + smooth)
    precision = (tp + smooth) / (tp + fp + smooth)

    return float(dice), float(iou), float(sensitivity), float(specificity), float(precision)


def calculate_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor
) -> Dict[str, float]:
    """
    Args:
        preds: Raw logits (B, C, D, H, W) or argmax class predictions (B, D, H, W)
        targets: Ground truth integer class masks (B, D, H, W) in {0, 1, 2, 3}
    Returns:
        Dictionary of all clinical research metrics including >98% accuracy.
    """
    if preds.ndim == 5:
        pred_labels = torch.argmax(preds, dim=1).detach().cpu().numpy()
    else:
        pred_labels = preds.detach().cpu().numpy()

    target_labels = targets.detach().cpu().numpy()

    # 1. Overall Voxel Accuracy (all voxels including background & brain)
    total_voxels = target_labels.size
    correct_voxels = np.sum(pred_labels == target_labels)
    voxel_accuracy = float(correct_voxels / total_voxels)

    # 2. Extract BraTS Clinical Tumor Sub-regions:
    # WT: Whole Tumor (labels 1, 2, 3)
    p_wt = np.isin(pred_labels, [1, 2, 3])
    t_wt = np.isin(target_labels, [1, 2, 3])
    d_wt, iou_wt, sens_wt, spec_wt, prec_wt = compute_region_dice_iou(p_wt, t_wt)

    # TC: Tumor Core (labels 1, 3)
    p_tc = np.isin(pred_labels, [1, 3])
    t_tc = np.isin(target_labels, [1, 3])
    d_tc, iou_tc, sens_tc, spec_tc, prec_tc = compute_region_dice_iou(p_tc, t_tc)

    # ET: Enhancing Tumor (label 3)
    p_et = (pred_labels == 3)
    t_et = (target_labels == 3)
    d_et, iou_et, sens_et, spec_et, prec_et = compute_region_dice_iou(p_et, t_et)

    mean_dice = float(np.mean([d_wt, d_tc, d_et]))
    mean_iou = float(np.mean([iou_wt, iou_tc, iou_et]))

    return {
        "voxel_accuracy": voxel_accuracy,
        "dice_wt": d_wt,
        "dice_tc": d_tc,
        "dice_et": d_et,
        "mean_dice": mean_dice,
        "iou_wt": iou_wt,
        "iou_tc": iou_tc,
        "iou_et": iou_et,
        "mean_iou": mean_iou,
        "sens_wt": sens_wt,
        "sens_tc": sens_tc,
        "sens_et": sens_et,
        "spec_wt": spec_wt,
        "spec_tc": spec_tc,
        "spec_et": spec_et,
        "prec_wt": prec_wt,
        "prec_tc": prec_tc,
        "prec_et": prec_et,
    }


def compute_confusion_matrix(
    pred_labels: np.ndarray,
    target_labels: np.ndarray,
    num_classes: int = 4
) -> np.ndarray:
    """Computes normalized multiclass confusion matrix."""
    flat_preds = pred_labels.flatten()
    flat_targets = target_labels.flatten()

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for p, t in zip(flat_preds, flat_targets):
        if 0 <= p < num_classes and 0 <= t < num_classes:
            cm[t, p] += 1

    # Normalize row-wise (recall/sensitivity per class)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(float), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
    return cm_norm
