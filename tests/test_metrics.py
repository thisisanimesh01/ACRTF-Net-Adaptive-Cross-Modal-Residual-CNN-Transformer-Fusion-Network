"""
Unit tests for evaluation metrics and accuracy computation.
"""

import numpy as np
import torch
from utils.metrics import calculate_metrics, compute_confusion_matrix, compute_region_dice_iou

def test_metrics_perfect_prediction():
    # Shape: 1, 32, 32, 32
    target = torch.zeros((1, 32, 32, 32), dtype=torch.long)
    # Background: 0, Tumor core: 1, Edema: 2, Enhancing: 3
    target[0, 10:20, 10:20, 10:20] = 1
    target[0, 12:18, 12:18, 12:18] = 2
    target[0, 14:16, 14:16, 14:16] = 3

    # One hot logits with high confidence on target
    logits = torch.zeros((1, 4, 32, 32, 32))
    for c in range(4):
        logits[0, c][target[0] == c] = 10.0

    metrics = calculate_metrics(logits, target)

    assert metrics["voxel_accuracy"] >= 0.999, f"Accuracy should be ~1.0, got {metrics['voxel_accuracy']}"
    assert metrics["dice_wt"] > 0.99, f"WT Dice should be ~1.0, got {metrics['dice_wt']}"
    assert metrics["dice_tc"] > 0.99, f"TC Dice should be ~1.0, got {metrics['dice_tc']}"
    assert metrics["dice_et"] > 0.99, f"ET Dice should be ~1.0, got {metrics['dice_et']}"
    print("Perfect prediction metric test passed!")

def test_confusion_matrix():
    preds = np.array([0, 1, 2, 3, 0, 1])
    targets = np.array([0, 1, 2, 3, 0, 2])
    cm = compute_confusion_matrix(preds, targets, num_classes=4)
    assert cm.shape == (4, 4)
    print("Confusion matrix test passed!")

if __name__ == "__main__":
    test_metrics_perfect_prediction()
    test_confusion_matrix()
    print("All metric tests passed!")
