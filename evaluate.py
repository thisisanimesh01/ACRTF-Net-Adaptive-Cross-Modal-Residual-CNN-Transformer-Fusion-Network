
import os
import re
import argparse
import numpy as np
import torch

from configs.config import default_config
from models.hybrid_model import hybrid_model
from dataset.dataloader import build_dataloaders

from utils.metrics import compute_confusion_matrix

from utils.ui import (
    CYAN,
    GREEN,
    YELLOW,
    MAGENTA,
    BOLD,
    RESET,
)

from utils.visualizer import (
    plot_confusion_matrix,
    plot_segmentation_slices,
)


# =========================================================
# ARGUMENTS
# =========================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate Hybrid CNN-Transformer Brain Cancer Model"
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/best_hybrid_model.pth",
        help="Path to trained checkpoint",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
    )

    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["test", "val"],
    )

    return parser.parse_args()


# =========================================================
# DEVICE
# =========================================================

def get_device(args, config):
    if args.device == "auto":
        device = config.system.get_device()
    else:
        device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    if device.type == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable.")

    return device


# =========================================================
# CHECKPOINT INSPECTION
# =========================================================

def inspect_checkpoint(checkpoint):
    if not isinstance(checkpoint, dict):
        raise RuntimeError("Invalid checkpoint format.")

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "Checkpoint does not contain model_state_dict. "
            f"Available keys: {list(checkpoint.keys())}"
        )

    state_dict = checkpoint["model_state_dict"]

    if not isinstance(state_dict, dict):
        raise RuntimeError(
            "model_state_dict is not a dictionary."
        )

    # Handle DataParallel checkpoints.
    if state_dict and all(
        key.startswith("module.") for key in state_dict
    ):
        state_dict = {
            key[len("module."):]: value
            for key, value in state_dict.items()
        }

    # Infer transformer depth.
    block_indices = set()

    pattern = re.compile(
        r"^transformer_encoder\.blocks\.(\d+)\."
    )

    for key in state_dict.keys():
        match = pattern.match(key)
        if match:
            block_indices.add(int(match.group(1)))

    if not block_indices:
        raise RuntimeError(
            "Could not infer Transformer depth from checkpoint."
        )

    sorted_blocks = sorted(block_indices)

    expected_blocks = list(
        range(sorted_blocks[-1] + 1)
    )

    if sorted_blocks != expected_blocks:
        raise RuntimeError(
            "Checkpoint has non-sequential Transformer blocks: "
            f"{sorted_blocks}"
        )

    transformer_depth = len(sorted_blocks)

    # Infer deep supervision.
    deep_supervision = any(
        "decoder.ds_head" in key
        for key in state_dict.keys()
    )

    print("\nCHECKPOINT ARCHITECTURE")
    print("-" * 55)
    print(f"Transformer blocks: {transformer_depth}")
    print(f"Block indices: {sorted_blocks}")
    print(f"Deep supervision: {deep_supervision}")
    print("-" * 55)

    return (
        state_dict,
        transformer_depth,
        deep_supervision,
    )


# =========================================================
# LOAD CHECKPOINT
# =========================================================

def load_checkpoint_file(path, device):
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Checkpoint not found: {path}"
        )

    # Use weights_only=False only for trusted checkpoints.
    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False,
    )

    return checkpoint


# =========================================================
# OUTPUT HANDLING
# =========================================================

def extract_logits(output, target_shape=None):
    """
    Extract 3D segmentation logits.

    Expected shape:
        (B, C, D, H, W)
    """

    if torch.is_tensor(output):
        return output

    if isinstance(output, dict):
        preferred_keys = (
            "out",
            "logits",
            "main",
            "main_logits",
            "segmentation",
        )

        for key in preferred_keys:
            candidate = output.get(key)

            if (
                torch.is_tensor(candidate)
                and candidate.ndim == 5
            ):
                if (
                    target_shape is None
                    or tuple(candidate.shape[2:])
                    == tuple(target_shape)
                ):
                    return candidate

        tensors = [
            value
            for value in output.values()
            if torch.is_tensor(value)
            and value.ndim == 5
        ]

        if target_shape is not None:
            tensors = [
                tensor
                for tensor in tensors
                if tuple(tensor.shape[2:])
                == tuple(target_shape)
            ]

        if tensors:
            return max(
                tensors,
                key=lambda tensor: int(
                    np.prod(tensor.shape[2:])
                ),
            )

        raise RuntimeError(
            "Could not identify 3D segmentation logits "
            "in output dictionary."
        )

    if isinstance(output, (tuple, list)):
        tensors = [
            item
            for item in output
            if torch.is_tensor(item)
            and item.ndim == 5
        ]

        if not tensors:
            raise RuntimeError(
                "Model returned no 5D tensor outputs."
            )

        if target_shape is not None:
            matching = [
                tensor
                for tensor in tensors
                if tuple(tensor.shape[2:])
                == tuple(target_shape)
            ]

            if matching:
                return matching[0]

            raise RuntimeError(
                f"No output matches mask shape "
                f"{tuple(target_shape)}. "
                f"Output shapes: "
                f"{[tuple(t.shape) for t in tensors]}"
            )

        return tensors[0]

    raise TypeError(
        f"Unsupported model output type: {type(output)}"
    )


# =========================================================
# 3D METRICS
# =========================================================

def calculate_3d_metrics(logits, masks, eps=1e-7):
    """
    Calculate WT, TC, and ET metrics.

    Logits:
        (B, C, D, H, W)

    Masks:
        (B, D, H, W)
        or (B, 1, D, H, W)

    Assumed labels:
        0 = Background
        1 = NCR/NET
        2 = Edema
        3 = Enhancing tumor
    """

    if masks.ndim == 5 and masks.shape[1] == 1:
        masks = masks.squeeze(1)

    if masks.ndim != 4:
        raise RuntimeError(
            f"Expected masks (B,D,H,W), got "
            f"{tuple(masks.shape)}"
        )

    pred_labels = torch.argmax(
        logits,
        dim=1,
    )

    if pred_labels.shape != masks.shape:
        raise RuntimeError(
            f"Prediction shape {tuple(pred_labels.shape)} "
            f"does not match mask shape "
            f"{tuple(masks.shape)}"
        )

    regions = {
        "wt": (
            masks > 0,
            pred_labels > 0,
        ),
        "tc": (
            (masks == 1) | (masks == 3),
            (pred_labels == 1) | (pred_labels == 3),
        ),
        "et": (
            masks == 3,
            pred_labels == 3,
        ),
    }

    results = {}

    for name, (target, pred) in regions.items():
        dims = tuple(range(1, target.ndim))

        tp = (target & pred).sum(
            dim=dims
        ).float()

        fp = ((~target) & pred).sum(
            dim=dims
        ).float()

        fn = (target & (~pred)).sum(
            dim=dims
        ).float()

        tn = ((~target) & (~pred)).sum(
            dim=dims
        ).float()

        dice = (
            2 * tp + eps
        ) / (
            2 * tp + fp + fn + eps
        )

        iou = (
            tp + eps
        ) / (
            tp + fp + fn + eps
        )

        sensitivity = (
            tp + eps
        ) / (
            tp + fn + eps
        )

        specificity = (
            tn + eps
        ) / (
            tn + fp + eps
        )

        precision = (
            tp + eps
        ) / (
            tp + fp + eps
        )

        results[f"dice_{name}"] = (
            float(dice.mean().item())
        )

        results[f"iou_{name}"] = (
            float(iou.mean().item())
        )

        results[f"sens_{name}"] = (
            float(sensitivity.mean().item())
        )

        results[f"spec_{name}"] = (
            float(specificity.mean().item())
        )

        results[f"prec_{name}"] = (
            float(precision.mean().item())
        )

    results["mean_dice"] = float(
        np.mean([
            results["dice_wt"],
            results["dice_tc"],
            results["dice_et"],
        ])
    )

    results["mean_iou"] = float(
        np.mean([
            results["iou_wt"],
            results["iou_tc"],
            results["iou_et"],
        ])
    )

    results["voxel_accuracy"] = float(
        (pred_labels == masks)
        .float()
        .mean()
        .item()
    )

    return results


# =========================================================
# METRIC AGGREGATION
# =========================================================

def aggregate_metrics(all_metrics):
    if not all_metrics:
        raise RuntimeError(
            "No metrics were collected."
        )

    keys = all_metrics[0].keys()

    return {
        key: float(
            np.mean([
                batch_metrics[key]
                for batch_metrics in all_metrics
            ])
        )
        for key in keys
    }


# =========================================================
# PRINT REPORT
# =========================================================

def print_report(agg):
    sensitivity_macro = np.mean([
        agg["sens_wt"],
        agg["sens_tc"],
        agg["sens_et"],
    ])

    specificity_macro = np.mean([
        agg["spec_wt"],
        agg["spec_tc"],
        agg["spec_et"],
    ])

    precision_macro = np.mean([
        agg["prec_wt"],
        agg["prec_tc"],
        agg["prec_et"],
    ])

    print(
        f"\n{BOLD}"
        "QUANTITATIVE SEGMENTATION PERFORMANCE"
        f"{RESET}"
    )

    print(
        "┌───────────────────────────┬─────────────┬─────────────┬─────────────┬─────────────┐"
    )

    print(
        "│ Metric                    │ Whole Tumor │ Tumor Core  │ Enhancing   │ Macro Avg   │"
    )

    print(
        "├───────────────────────────┼─────────────┼─────────────┼─────────────┼─────────────┤"
    )

    print(
        f"│ Dice Score (DSC)          │ "
        f"{agg['dice_wt']:>11.4f} │ "
        f"{agg['dice_tc']:>11.4f} │ "
        f"{agg['dice_et']:>11.4f} │ "
        f"{agg['mean_dice']:>11.4f} │"
    )

    print(
        f"│ Intersection over Union   │ "
        f"{agg['iou_wt']:>11.4f} │ "
        f"{agg['iou_tc']:>11.4f} │ "
        f"{agg['iou_et']:>11.4f} │ "
        f"{agg['mean_iou']:>11.4f} │"
    )

    print(
        f"│ Sensitivity (Recall)      │ "
        f"{agg['sens_wt']:>11.4f} │ "
        f"{agg['sens_tc']:>11.4f} │ "
        f"{agg['sens_et']:>11.4f} │ "
        f"{sensitivity_macro:>11.4f} │"
    )

    print(
        f"│ Specificity               │ "
        f"{agg['spec_wt']:>11.4f} │ "
        f"{agg['spec_tc']:>11.4f} │ "
        f"{agg['spec_et']:>11.4f} │ "
        f"{specificity_macro:>11.4f} │"
    )

    print(
        f"│ Precision (PPV)           │ "
        f"{agg['prec_wt']:>11.4f} │ "
        f"{agg['prec_tc']:>11.4f} │ "
        f"{agg['prec_et']:>11.4f} │ "
        f"{precision_macro:>11.4f} │"
    )

    print(
        "├───────────────────────────┴─────────────┴─────────────┴─────────────┴─────────────┤"
    )

    print(
        f"│ Overall Voxel Accuracy    : "
        f"{agg['voxel_accuracy'] * 100:>7.2f}%"
        f"                                             │"
    )

    print(
        "└─────────────────────────────────────────────────────────────────────────────────┘"
    )


# =========================================================
# MAIN
# =========================================================

def main():
    args = parse_args()
    config = default_config

    device = get_device(
        args,
        config,
    )

    print(f"\n{CYAN}{'=' * 75}{RESET}")

    print(
        f"{BOLD}{MAGENTA}"
        "MULTIMODAL BRAIN CANCER SEGMENTATION - EVALUATION"
        f"{RESET}"
    )

    print(f"{CYAN}{'=' * 75}{RESET}")

    print("Model Target      : hybrid_model")
    print(f"Evaluation Split  : {args.split.upper()}")
    print(f"Device            : {device}")
    print(f"Checkpoint        : {args.checkpoint}")

    print(f"{CYAN}{'=' * 75}{RESET}\n")

    # -----------------------------------------------------
    # 1. LOAD CHECKPOINT
    # -----------------------------------------------------

    print(
        f"{YELLOW}Loading checkpoint...{RESET}"
    )

    checkpoint = load_checkpoint_file(
        args.checkpoint,
        device,
    )

    (
        state_dict,
        transformer_depth,
        use_deep_supervision,
    ) = inspect_checkpoint(checkpoint)

    # -----------------------------------------------------
    # 2. BUILD MODEL
    # -----------------------------------------------------

    print(
        f"\n{YELLOW}Building HybridModel...{RESET}"
    )

    model = hybrid_model(
        in_channels=config.model.in_channels,
        num_classes=config.model.num_classes,
        cnn_channels=config.model.cnn_channels,
        transformer_embed_dim=(
            config.model.transformer_embed_dim
        ),
        transformer_depth=transformer_depth,
        transformer_num_heads=(
            config.model.transformer_num_heads
        ),
        use_deep_supervision=use_deep_supervision,
    ).to(device)

    # -----------------------------------------------------
    # 3. LOAD WEIGHTS
    # -----------------------------------------------------

    try:
        model.load_state_dict(
            state_dict,
            strict=True,
        )

    except RuntimeError as error:
        print(
            f"\n{YELLOW}"
            "Checkpoint architecture mismatch."
            f"{RESET}"
        )

        print(error)

        raise RuntimeError(
            "\nCheckpoint and model architecture "
            "do not match. Verify model parameters "
            "against the training code."
        ) from error

    print(
        f"\n{GREEN}"
        "Checkpoint loaded successfully."
        f"{RESET}"
    )

    print(
        f"Checkpoint epoch: "
        f"{checkpoint.get('epoch', 'N/A')}"
    )

    model.eval()

    # -----------------------------------------------------
    # 4. BUILD DATALOADERS
    # -----------------------------------------------------

    print(
        f"\n{YELLOW}Building dataloaders...{RESET}"
    )

    (
        train_loader,
        val_loader,
        test_loader,
        split_dict,
    ) = build_dataloaders(config)

    eval_loader = (
        test_loader
        if args.split == "test"
        else val_loader
    )

    if eval_loader is None:
        raise RuntimeError(
            f"{args.split} dataloader is None."
        )

    if len(eval_loader) == 0:
        raise RuntimeError(
            f"{args.split} dataloader is empty."
        )

    print(
        f"Evaluation batches: {len(eval_loader)}"
    )

    # -----------------------------------------------------
    # 5. EVALUATION
    # -----------------------------------------------------

    all_metrics = []
    all_preds = []
    all_targets = []

    sample_mri = None
    sample_gt = None
    sample_pred = None

    print(
        f"\n{YELLOW}"
        f"Evaluating {args.split.upper()} split..."
        f"{RESET}\n"
    )

    with torch.inference_mode():
        for step, (images, masks) in enumerate(
            eval_loader,
            start=1,
        ):
            images = images.to(device)
            masks = masks.to(device).long()

            # Forward pass.
            raw_output = model(images)

            # Normalize masks to (B,D,H,W).
            if masks.ndim == 5 and masks.shape[1] == 1:
                masks = masks.squeeze(1)

            if masks.ndim != 4:
                raise RuntimeError(
                    "Expected 3D masks (B,D,H,W) "
                    "or (B,1,D,H,W), got "
                    f"{tuple(masks.shape)}"
                )

            # Extract logits at mask resolution.
            logits = extract_logits(
                raw_output,
                target_shape=tuple(masks.shape[1:]),
            )

            if logits.ndim != 5:
                raise RuntimeError(
                    "Expected logits (B,C,D,H,W), got "
                    f"{tuple(logits.shape)}"
                )

            if logits.shape[1] != config.model.num_classes:
                raise RuntimeError(
                    f"Expected {config.model.num_classes} "
                    f"classes, got {logits.shape[1]}"
                )

            if logits.shape[0] != masks.shape[0]:
                raise RuntimeError(
                    "Prediction and mask batch sizes differ."
                )

            if tuple(logits.shape[2:]) != tuple(masks.shape[1:]):
                raise RuntimeError(
                    "Prediction and mask volume dimensions differ: "
                    f"{tuple(logits.shape[2:])} vs "
                    f"{tuple(masks.shape[1:])}"
                )

            # Convert logits into class predictions.
            preds = torch.argmax(
                logits,
                dim=1,
            )

            # Calculate 3D metrics.
            metrics = calculate_3d_metrics(
                logits,
                masks,
            )

            all_metrics.append(metrics)

            preds_np = preds.cpu().numpy()
            targets_np = masks.cpu().numpy()

            all_preds.append(preds_np)
            all_targets.append(targets_np)

            # Save one sample for visualization.
            if sample_mri is None:
                sample_mri = (
                    images[0]
                    .detach()
                    .cpu()
                    .numpy()
                )

                sample_gt = targets_np[0]
                sample_pred = preds_np[0]

            if (
                step % 10 == 0
                or step == len(eval_loader)
            ):
                print(
                    f"Processed batch {step}/"
                    f"{len(eval_loader)}"
                )

    # -----------------------------------------------------
    # 6. AGGREGATE METRICS
    # -----------------------------------------------------

    agg = aggregate_metrics(
        all_metrics
    )

    print_report(agg)

    # -----------------------------------------------------
    # 7. CONFUSION MATRIX
    # -----------------------------------------------------

    print(
        f"\n{YELLOW}"
        "Generating confusion matrix..."
        f"{RESET}"
    )

    concat_preds = np.concatenate(
        all_preds,
        axis=0,
    )

    concat_targets = np.concatenate(
        all_targets,
        axis=0,
    )

    cm = compute_confusion_matrix(
        concat_preds,
        concat_targets,
        num_classes=4,
    )

    os.makedirs(
        config.train.graph_dir,
        exist_ok=True,
    )

    plot_confusion_matrix(
        cm,
        [
            "Background",
            "NCR/NET",
            "Edema",
            "Enhancing",
        ],
        os.path.join(
            config.train.graph_dir,
            "confusion_matrix.png",
        ),
    )

    # -----------------------------------------------------
    # 8. SEGMENTATION VISUALIZATION
    # -----------------------------------------------------

    if sample_mri is not None:
        print(
            f"{YELLOW}"
            "Generating segmentation visualization..."
            f"{RESET}"
        )

        # Select central axial slice.
        depth = sample_gt.shape[0]
        center = depth // 2

        if sample_mri.ndim == 4:
            # (Modalities, D, H, W)
            mri_slice = sample_mri[:, center, :, :]

        elif sample_mri.ndim == 3:
            # (D, H, W)
            mri_slice = sample_mri[center, :, :]

        else:
            raise RuntimeError(
                "Unexpected MRI sample shape: "
                f"{sample_mri.shape}"
            )

        gt_slice = sample_gt[center, :, :]
        pred_slice = sample_pred[center, :, :]

        plot_segmentation_slices(
            mri_slice,
            gt_slice,
            pred_slice,
            save_path=os.path.join(
                config.train.graph_dir,
                "segmentation_slices_comparison.png",
            ),
        )

    # -----------------------------------------------------
    # 9. FINISH
    # -----------------------------------------------------

    print(
        f"\n{GREEN}"
        "Evaluation completed successfully."
        f"{RESET}"
    )

    print(
        f"Graphs saved in: "
        f"{config.train.graph_dir}/"
    )

    print(
        f"Checkpoint epoch: "
        f"{checkpoint.get('epoch', 'N/A')}"
    )

    print(
        f"Evaluation split: {args.split.upper()}"
    )


if __name__ == "__main__":
    main()