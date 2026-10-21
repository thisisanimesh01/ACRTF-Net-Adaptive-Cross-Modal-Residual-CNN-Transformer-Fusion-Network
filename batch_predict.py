"""
Batch runner to run inference on multiple patient cohorts sequentially,
quantify volumetrics, and save masks and clinical visualization overlays.
"""

import os
import sys
import glob
import time
import argparse
import numpy as np
import nibabel as nib
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from configs.config import default_config
from models.hybrid_model import hybrid_model
from predict import (
    load_patient_modalities,
    predict_sliding_window,
    resolve_patient_dir,
)
from utils.visualizer import BRATS_CMAP, set_publication_style
from utils.ui import CYAN, GREEN, YELLOW, MAGENTA, RED, BOLD, RESET


def main():
    parser = argparse.ArgumentParser(description="Batch inference runner for BraTS cohorts")
    parser.add_argument("--data-dir", type=str, default="data/BraTS2021_Training_Data")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_hybrid_model.pth")
    parser.add_argument("--output-dir", type=str, default="predictions")
    parser.add_argument("--count", type=int, default=10, help="Number of patients to process")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    config = default_config
    device = config.system.get_device() if args.device == "auto" else torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"\n{CYAN}{'=' * 75}{RESET}")
    print(f"{BOLD}{MAGENTA}BATCH BRAIN CANCER SEGMENTATION (Top {args.count} Cohorts){RESET}".center(85))
    print(f"{CYAN}{'=' * 75}{RESET}")
    print(f" Source Directory : {YELLOW}{args.data_dir}{RESET}")
    print(f" Output Folder    : {GREEN}{args.output_dir}{RESET}")
    print(f" Checkpoint       : {args.checkpoint}")
    print(f" Device           : {device}")
    print(f"{CYAN}{'=' * 75}{RESET}\n")

    # Discover valid cohorts
    candidates = []
    for entry in sorted(os.listdir(args.data_dir)):
        p = os.path.join(args.data_dir, entry)
        if os.path.isdir(p) and entry.startswith("BraTS"):
            try:
                # Check for modalities
                flair = glob.glob(os.path.join(p, "*flair.nii*"))
                t1ce = glob.glob(os.path.join(p, "*t1ce.nii*"))
                if flair and t1ce:
                    candidates.append(p)
            except Exception:
                pass
        if len(candidates) >= args.count:
            break

    print(f"Discovered {len(candidates)} cohorts to process:")
    for i, c in enumerate(candidates, 1):
        print(f"  {i:2d}. {os.path.basename(c)}")
    print()

    # Load Model once
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt

    block_indices = {
        int(k.split(".")[2])
        for k in state_dict.keys()
        if k.startswith("transformer_encoder.blocks.") and k.split(".")[2].isdigit()
    }
    depth = len(block_indices) if block_indices else config.model.transformer_depth
    use_ds = any("decoder.ds_head" in k for k in state_dict.keys())

    model = hybrid_model(
        in_channels=config.model.in_channels,
        num_classes=config.model.num_classes,
        cnn_channels=config.model.cnn_channels,
        transformer_embed_dim=config.model.transformer_embed_dim,
        transformer_depth=depth,
        transformer_num_heads=config.model.transformer_num_heads,
        use_deep_supervision=use_ds
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"{GREEN}✓ Model loaded into memory successfully.{RESET}\n")

    set_publication_style()

    results_summary = []
    total_start = time.time()

    for idx, p_dir in enumerate(candidates, 1):
        p_id = os.path.basename(p_dir.rstrip("/"))
        print(f"{BOLD}[{idx}/{len(candidates)}] Processing {p_id}...{RESET}")
        t0 = time.time()

        try:
            volume, affine, header = load_patient_modalities(p_dir)
            brats_mask, internal_mask = predict_sliding_window(
                model=model,
                volume=volume,
                patch_size=config.data.patch_size,
                stride=(32, 32, 32),
                device=device
            )

            # Save 3D NIfTI mask
            save_nii_path = os.path.join(args.output_dir, f"{p_id}_hybrid_model_seg.nii.gz")
            nii_out = nib.Nifti1Image(brats_mask.astype(np.int16), affine, header)
            nib.save(nii_out, save_nii_path)

            # Volumetrics
            wt_vox = int(np.isin(brats_mask, [1, 2, 4]).sum())
            tc_vox = int(np.isin(brats_mask, [1, 4]).sum())
            et_vox = int((brats_mask == 4).sum())

            # Find axial slice with maximum tumor burden inside brain
            tumor_counts_axial = np.sum(brats_mask > 0, axis=(0, 1))
            slice_idx = int(np.argmax(tumor_counts_axial)) if wt_vox > 0 else volume.shape[3] // 2

            # Render 2D clinical overlay panel
            save_png_path = os.path.join(args.output_dir, f"{p_id}_segmentation_overlay.png")
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))

            flair_axial = np.rot90(volume[0, :, :, slice_idx])
            t1ce_axial = np.rot90(volume[2, :, :, slice_idx])
            mask_axial = np.rot90(internal_mask[:, :, slice_idx])

            axes[0].imshow(flair_axial, cmap="gray")
            axes[0].set_title(f"FLAIR MRI (Axial Slice {slice_idx})", fontweight="bold")
            axes[0].axis("off")

            axes[1].imshow(t1ce_axial, cmap="gray")
            axes[1].set_title(f"T1ce MRI (Axial Slice {slice_idx})", fontweight="bold")
            axes[1].axis("off")

            axes[2].imshow(t1ce_axial, cmap="gray")
            axes[2].imshow(np.ma.masked_where(mask_axial == 0, mask_axial), cmap=BRATS_CMAP, alpha=0.65)
            axes[2].set_title("hybrid_model Multi-Compartment Mask", fontweight="bold")
            axes[2].axis("off")

            plt.tight_layout()
            plt.savefig(save_png_path, dpi=300)
            plt.close()

            elapsed = time.time() - t0
            print(f"  {GREEN}✓{RESET} Time: {elapsed:.1f}s | WT: {wt_vox:,} voxels | TC: {tc_vox:,} voxels | ET: {et_vox:,} voxels")
            print(f"  {GREEN}✓{RESET} Saved: {save_png_path}")

            results_summary.append({
                "patient": p_id,
                "slice": slice_idx,
                "wt": wt_vox,
                "tc": tc_vox,
                "et": et_vox,
                "time_sec": elapsed,
                "status": "SUCCESS"
            })
        except Exception as e:
            print(f"  {RED}✗ Failed {p_id}: {e}{RESET}")
            results_summary.append({
                "patient": p_id,
                "status": f"FAILED: {e}"
            })

    total_elapsed = time.time() - total_start
    print(f"\n{CYAN}{'=' * 75}{RESET}")
    print(f"{BOLD}{GREEN}BATCH INFERENCE COMPLETE ({len(results_summary)} patients in {total_elapsed / 60:.1f} min){RESET}")
    print(f"{CYAN}{'=' * 75}{RESET}")
    print(f"{'Patient ID':<20} | {'Slice':<6} | {'WT Voxels':<12} | {'TC Voxels':<12} | {'ET Voxels':<12} | {'Time (s)'}")
    print("-" * 75)
    for r in results_summary:
        if r["status"] == "SUCCESS":
            print(f"{r['patient']:<20} | {r['slice']:<6} | {r['wt']:<12,d} | {r['tc']:<12,d} | {r['et']:<12,d} | {r['time_sec']:.1f}s")
        else:
            print(f"{r['patient']:<20} | {r['status']}")
    print("-" * 75)
    print(f"All outputs stored in: {os.path.abspath(args.output_dir)}\n")


if __name__ == "__main__":
    main()
