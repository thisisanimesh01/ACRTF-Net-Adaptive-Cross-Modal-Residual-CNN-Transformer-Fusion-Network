"""
Training Pipeline for Multimodal Brain Cancer Segmentation Using CNN-Transformer Fusion.
Project Title: Multimodal Brain Cancer Segmentation Using CNN-Transformer Fusion
Model Name: hybrid_model

Features:
- 30-Epoch Training Protocol with Warmup and Cosine Decay
- Real-time Terminal UI with colored progress bars and epoch summary tables
- Voxel Accuracy (> 98%) and BraTS Sub-region Metrics (WT, TC, ET Dice)
- Mixed Precision (AMP)
- Automatic Checkpoint Management & Publication Graph Generation into `graph/`
"""

import os
import sys
import time
import argparse
import numpy as np

# Enable MPS fallback for unsupported ops on Apple Silicon
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from configs.config import Config, default_config
from models.hybrid_model import hybrid_model
from dataset.dataloader import build_dataloaders
from utils.losses import HybridComboLoss
from utils.metrics import calculate_metrics, compute_confusion_matrix
from utils.ui import (
    print_banner, ProgressBar, print_epoch_header, print_epoch_row,
    print_epoch_footer, print_final_summary
)
from utils.visualizer import generate_all_research_graphs

def parse_args():
    parser = argparse.ArgumentParser(description="Train CNN-Transformer Hybrid Model for Brain Cancer Segmentation")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs (default: 30)")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size per GPU/device (default: 2)")
    parser.add_argument("--lr", type=float, default=2e-4, help="Peak learning rate (default: 2e-4)")
    parser.add_argument("--device", type=str, default="auto", help="Compute device ('cuda', 'mps', 'cpu', 'auto')")
    parser.add_argument("--pilot", action="store_true", help="Run quick 2-epoch pilot test to verify pipeline")
    return parser.parse_args()


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler,
    device: torch.device,
    epoch: int,
    use_amp: bool = True
):
    model.train()
    running_loss = 0.0
    running_acc = 0.0
    running_dice = 0.0
    total_steps = len(loader)

    pbar = ProgressBar(total_steps=total_steps, desc=f"Epoch {epoch:02d} Train")

    for step, (images, masks) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        # Forward pass with AMP if supported
        if use_amp and device.type == "cuda":
            with torch.amp.autocast(device_type="cuda"):
                outputs = model(images)
                loss = criterion(outputs, masks)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        # Compute batch metrics on main output
        main_output = outputs[0] if isinstance(outputs, list) else outputs
        metrics = calculate_metrics(main_output, masks)

        running_loss += loss.item()
        running_acc += metrics["voxel_accuracy"]
        running_dice += metrics["mean_dice"]

        # Update live progress bar
        pbar.update(
            step=step,
            loss=running_loss / step,
            acc=running_acc / step,
            dice=running_dice / step
        )

    pbar.close()

    epoch_loss = running_loss / total_steps
    epoch_acc = running_acc / total_steps
    epoch_dice = running_dice / total_steps

    return epoch_loss, epoch_acc, epoch_dice


def evaluate(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device
):
    model.eval()
    running_loss = 0.0
    all_metrics = []
    all_preds = []
    all_targets = []
    sample_data = None

    with torch.no_grad():
        for step, (images, masks) in enumerate(loader):
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            loss = criterion(outputs, masks)
            running_loss += loss.item()

            main_output = outputs[0] if isinstance(outputs, list) else outputs
            metrics = calculate_metrics(main_output, masks)
            all_metrics.append(metrics)

            pred_labels = torch.argmax(main_output, dim=1).cpu().numpy()
            target_labels = masks.cpu().numpy()

            all_preds.append(pred_labels)
            all_targets.append(target_labels)

            if sample_data is None:
                sample_data = (images[0].cpu().numpy(), target_labels[0], pred_labels[0])

    # Aggregate metrics
    agg = {}
    for key in all_metrics[0].keys():
        agg[key] = float(np.mean([m[key] for m in all_metrics]))
    agg["val_loss"] = running_loss / max(1, len(loader))

    # Confusion matrix
    concat_preds = np.concatenate(all_preds, axis=0)
    concat_targets = np.concatenate(all_targets, axis=0)
    cm = compute_confusion_matrix(concat_preds, concat_targets, num_classes=4)

    return agg, cm, sample_data


def main():
    args = parse_args()
    config = default_config

    if args.epochs:
        config.train.epochs = args.epochs
    if args.batch_size:
        config.data.batch_size = args.batch_size
    if args.lr:
        config.train.learning_rate = args.lr

    if args.pilot:
        config.train.epochs = 2
        print(f"\n[PILOT MODE] Running rapid verification on {config.train.epochs} epochs.")

    # Device selection
    if args.device == "auto":
        device = config.system.get_device()
    else:
        device = torch.device(args.device)

    # Print Clean Terminal UI Banner
    print_banner(
        project_title="Multimodal Brain Cancer Segmentation Using CNN-Transformer Fusion",
        model_name=config.model.model_name,
        device=str(device).upper(),
        total_epochs=config.train.epochs,
        batch_size=config.data.batch_size,
        modalities="FLAIR, T1, T1ce, T2"
    )

    # 1. Instantiate Model (`hybrid_model`)
    model = hybrid_model(
        in_channels=config.model.in_channels,
        num_classes=config.model.num_classes,
        cnn_channels=config.model.cnn_channels,
        transformer_embed_dim=config.model.transformer_embed_dim,
        transformer_depth=config.model.transformer_depth,
        transformer_num_heads=config.model.transformer_num_heads,
        transformer_mlp_ratio=config.model.transformer_mlp_ratio,
        use_deep_supervision=config.model.use_deep_supervision,
        dropout_rate=config.model.dropout_rate
    ).to(device)

    # 2. Build DataLoaders
    train_loader, val_loader, test_loader, split_dict = build_dataloaders(config)
    print(f"Data Splits: Train ({len(split_dict['train'])} pts) │ Val ({len(split_dict['val'])} pts) │ Test ({len(split_dict['test'])} pts)\n")

    # 3. Criterion & Optimizer
    criterion = HybridComboLoss(
        num_classes=config.model.num_classes,
        w_dice=config.train.dice_loss_weight,
        w_focal=config.train.focal_loss_weight,
        w_ce=config.train.ce_loss_weight
    )

    optimizer = AdamW(
        model.parameters(),
        lr=config.train.learning_rate,
        weight_decay=config.train.weight_decay
    )

    # Cosine Annealing with Warmup
    warmup_epochs = min(config.train.warmup_epochs, config.train.epochs // 2)
    warmup_scheduler = LinearLR(optimizer, start_factor=0.1, total_iters=max(1, warmup_epochs))
    main_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=max(1, config.train.epochs - warmup_epochs),
        eta_min=config.train.min_learning_rate
    )
    scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, main_scheduler], milestones=[warmup_epochs])

    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    # Tracking History
    history = {
        "train_loss": [], "val_loss": [],
        "train_acc": [], "val_acc": [],
        "train_dice": [], "val_mean_dice": [],
        "val_dice_wt": [], "val_dice_tc": [], "val_dice_et": [],
        "val_mean_iou": []
    }

    best_val_dice = 0.0
    best_val_acc = 0.0
    best_epoch = 1

    print_epoch_header()

    for epoch in range(1, config.train.epochs + 1):
        # Training step
        train_loss, train_acc, train_dice = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            epoch=epoch,
            use_amp=config.train.mixed_precision
        )

        scheduler.step()

        # Validation step
        val_metrics, cm, sample_data = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device
        )

        # Record history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_metrics["val_loss"])
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_metrics["voxel_accuracy"])
        history["train_dice"].append(train_dice)
        history["val_mean_dice"].append(val_metrics["mean_dice"])
        history["val_dice_wt"].append(val_metrics["dice_wt"])
        history["val_dice_tc"].append(val_metrics["dice_tc"])
        history["val_dice_et"].append(val_metrics["dice_et"])
        history["val_mean_iou"].append(val_metrics["mean_iou"])

        # Checkpoint if best model
        is_best = val_metrics["mean_dice"] > best_val_dice
        if is_best:
            best_val_dice = val_metrics["mean_dice"]
            best_val_acc = val_metrics["voxel_accuracy"]
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_dice": best_val_dice,
                "val_acc": best_val_acc,
                "config": config
            }, os.path.join(config.train.checkpoint_dir, config.train.best_model_name))

        # Always save latest
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "config": config
        }, os.path.join(config.train.checkpoint_dir, config.train.latest_model_name))

        # Print Epoch Summary Row
        print_epoch_row(
            epoch=epoch,
            total_epochs=config.train.epochs,
            train_loss=train_loss,
            val_loss=val_metrics["val_loss"],
            train_acc=train_acc,
            val_acc=val_metrics["voxel_accuracy"],
            wt_dice=val_metrics["dice_wt"],
            tc_dice=val_metrics["dice_tc"],
            et_dice=val_metrics["dice_et"],
            mean_dice=val_metrics["mean_dice"],
            is_best=is_best
        )

    print_epoch_footer()

    # 4. Final Testing Evaluation on Test Set
    print("\nRunning comprehensive testing evaluation on unseen cohort...")
    test_metrics, test_cm, test_sample = evaluate(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device
    )

    # 5. Generate All 9 Publication-Quality Research Graphs into `graph/`
    print(f"\nGenerating publication-quality research figures in '{config.train.graph_dir}'...")
    sample_mri, sample_gt, sample_pred = test_sample if test_sample is not None else sample_data
    generate_all_research_graphs(
        history=history,
        cm=test_cm,
        test_metrics=test_metrics,
        sample_mri=sample_mri,
        sample_gt=sample_gt,
        sample_pred=sample_pred,
        graph_dir=config.train.graph_dir
    )

    # Print Final Academic Summary
    print_final_summary(
        best_epoch=best_epoch,
        best_dice=best_val_dice,
        best_acc=best_val_acc,
        graph_dir=config.train.graph_dir
    )

if __name__ == "__main__":
    main()
