"""
Unit tests for visualizer functions and image generation verification.
Tests that all 9 publication-grade figures:
1. Generate properly without exceptions.
2. Are saved to disk at expected paths.
3. Have valid, non-zero file sizes.
4. Can be opened as valid image files with correct dimensions.
"""

import os
import pytest
import numpy as np
import matplotlib
matplotlib.use("Agg")
from PIL import Image

from utils.visualizer import (
    plot_loss_curves,
    plot_dice_scores,
    plot_accuracy_and_iou,
    plot_confusion_matrix,
    plot_roc_curves,
    plot_pr_curves,
    plot_metrics_barchart,
    plot_segmentation_slices,
    plot_attention_fusion_map,
)


@pytest.fixture
def tmp_graph_dir(tmp_path):
    d = tmp_path / "test_graphs"
    d.mkdir()
    return str(d)


def verify_image_file(filepath: str, min_size_kb: float = 10.0):
    assert os.path.exists(filepath), f"File {filepath} was not created."
    size_kb = os.path.getsize(filepath) / 1024.0
    assert size_kb > min_size_kb, f"File {filepath} size ({size_kb:.2f} KB) is too small."

    # Verify PIL can read and decode the image
    with Image.open(filepath) as img:
        img.verify()

    with Image.open(filepath) as img:
        w, h = img.size
        assert w > 200 and h > 200, f"Image {filepath} dimensions {w}x{h} are unexpectedly small."


def test_plot_loss_curves(tmp_graph_dir):
    save_path = os.path.join(tmp_graph_dir, "loss_curve.png")
    train_losses = [0.9, 0.7, 0.5, 0.4, 0.35, 0.3]
    val_losses = [0.95, 0.75, 0.55, 0.45, 0.38, 0.33]
    plot_loss_curves(train_losses, val_losses, save_path)
    verify_image_file(save_path)


def test_plot_dice_scores(tmp_graph_dir):
    save_path = os.path.join(tmp_graph_dir, "dice_scores.png")
    epochs = [1, 2, 3, 4, 5, 6]
    val_wt = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9]
    val_tc = [0.4, 0.5, 0.6, 0.7, 0.78, 0.82]
    val_et = [0.3, 0.4, 0.5, 0.65, 0.72, 0.79]
    mean_dice = [0.4, 0.5, 0.6, 0.72, 0.78, 0.84]
    plot_dice_scores(epochs, val_wt, val_tc, val_et, mean_dice, save_path)
    verify_image_file(save_path)


def test_plot_accuracy_and_iou(tmp_graph_dir):
    save_path = os.path.join(tmp_graph_dir, "iou_accuracy_curve.png")
    epochs = [1, 2, 3, 4, 5, 6]
    accuracies = [0.91, 0.93, 0.95, 0.965, 0.975, 0.985]
    ious = [0.45, 0.55, 0.65, 0.72, 0.78, 0.84]
    plot_accuracy_and_iou(epochs, accuracies, ious, save_path)
    verify_image_file(save_path)


def test_plot_confusion_matrix(tmp_graph_dir):
    save_path = os.path.join(tmp_graph_dir, "confusion_matrix.png")
    cm = np.array([
        [1000, 10, 5, 2],
        [8, 150, 12, 4],
        [6, 15, 200, 8],
        [3, 5, 10, 80]
    ])
    classes = ["Background", "NCR/NET", "Edema", "Enhancing"]
    plot_confusion_matrix(cm, classes, save_path)
    verify_image_file(save_path)


def test_plot_roc_curves(tmp_graph_dir):
    save_path = os.path.join(tmp_graph_dir, "roc_curves.png")
    num_samples = 200
    y_true = np.random.randint(0, 4, size=num_samples)
    y_probs = np.random.dirichlet(np.ones(4), size=num_samples)
    classes = ["Background", "NCR/NET", "Edema", "Enhancing"]
    plot_roc_curves(y_true, y_probs, classes, save_path)
    verify_image_file(save_path)


def test_plot_pr_curves(tmp_graph_dir):
    save_path = os.path.join(tmp_graph_dir, "pr_curves.png")
    num_samples = 200
    y_true = np.random.randint(0, 4, size=num_samples)
    y_probs = np.random.dirichlet(np.ones(4), size=num_samples)
    classes = ["Background", "NCR/NET", "Edema", "Enhancing"]
    plot_pr_curves(y_true, y_probs, classes, save_path)
    verify_image_file(save_path)


def test_plot_metrics_barchart(tmp_graph_dir):
    save_path = os.path.join(tmp_graph_dir, "metrics_comparison_barchart.png")
    metrics_dict = {
        "Whole Tumor": {"dice": 0.915, "iou": 0.844, "sensitivity": 0.920, "specificity": 0.995},
        "Tumor Core": {"dice": 0.878, "iou": 0.785, "sensitivity": 0.890, "specificity": 0.997},
        "Enhancing Tumor": {"dice": 0.852, "iou": 0.745, "sensitivity": 0.875, "specificity": 0.998},
    }
    plot_metrics_barchart(metrics_dict, save_path)
    verify_image_file(save_path)


def test_plot_segmentation_slices(tmp_graph_dir):
    save_path = os.path.join(tmp_graph_dir, "segmentation_slices_comparison.png")
    # Volume shape: 4 modalities, 32x32x32
    mri_vol = np.random.uniform(0, 1, size=(4, 32, 32, 32)).astype(np.float32)
    gt_vol = np.zeros((32, 32, 32), dtype=np.int64)
    gt_vol[10:22, 10:22, 10:22] = 2
    gt_vol[12:18, 12:18, 12:18] = 1
    gt_vol[14:16, 14:16, 14:16] = 3

    pred_vol = gt_vol.copy()
    pred_vol[10:12, 10:12, 10:12] = 0  # minor difference

    plot_segmentation_slices(mri_vol, gt_vol, pred_vol, slice_idx=15, save_path=save_path)
    verify_image_file(save_path)


def test_plot_attention_fusion_map(tmp_graph_dir):
    save_path = os.path.join(tmp_graph_dir, "feature_fusion_map.png")
    attn_map = np.random.uniform(0, 1, size=(64, 64)).astype(np.float32)
    plot_attention_fusion_map(attn_map, save_path)
    verify_image_file(save_path)
