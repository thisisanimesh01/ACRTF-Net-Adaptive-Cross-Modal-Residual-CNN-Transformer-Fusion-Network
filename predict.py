"""
Inference & Prediction Pipeline for Multimodal Brain Cancer Segmentation.
Takes a multimodal patient folder, performs 3D patch/sliding-window segmentation with hybrid_model,
and saves NIfTI mask (.nii.gz) along with diagnostic multi-planar overlay figures.
"""

import os
import glob
import argparse
import numpy as np
import torch
import nibabel as nib
import matplotlib.pyplot as plt

from configs.config import Config, default_config
from models.hybrid_model import hybrid_model
from dataset.transforms import RobustZScoreNormalize
from utils.visualizer import BRATS_CMAP, set_publication_style
from utils.ui import CYAN, GREEN, YELLOW, MAGENTA, RED, BOLD, RESET

def parse_args():
    parser = argparse.ArgumentParser(description="Run inference using hybrid_model on brain MRI patient data")
    parser.add_argument("--patient-dir", type=str, default="data/BraTS2021_00495",
                        help="Path to patient MRI folder containing FLAIR, T1, T1ce, and T2 sequences")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_hybrid_model.pth",
                        help="Path to trained model weights")
    parser.add_argument("--output-dir", type=str, default="predictions",
                        help="Directory to save predicted NIfTI masks and visualizations")
    parser.add_argument("--device", type=str, default="auto", help="Compute device ('cuda', 'mps', 'cpu', 'auto')")
    return parser.parse_args()


def resolve_patient_dir(patient_dir: str) -> str:
    candidates = [
        patient_dir,
        os.path.join("data", patient_dir),
        os.path.join("data", "BraTS2021_Training_Data", patient_dir),
        os.path.join("data", "BraTS2021_Training_Data", os.path.basename(patient_dir.rstrip("/")))
    ]
    for c in candidates:
        if os.path.isdir(c):
            return c
    return patient_dir


def load_patient_modalities(patient_dir: str):
    patient_dir = resolve_patient_dir(patient_dir)
    if not os.path.isdir(patient_dir):
        raise FileNotFoundError(f"Patient directory does not exist: {patient_dir}")

    flair = glob.glob(os.path.join(patient_dir, "*flair.nii*")) or glob.glob(os.path.join(patient_dir, "*FLAIR.nii*"))
    t1 = [f for f in glob.glob(os.path.join(patient_dir, "*t1.nii*")) if "t1ce" not in f.lower()]
    t1ce = glob.glob(os.path.join(patient_dir, "*t1ce.nii*")) or glob.glob(os.path.join(patient_dir, "*T1CE.nii*"))
    t2 = glob.glob(os.path.join(patient_dir, "*t2.nii*")) or glob.glob(os.path.join(patient_dir, "*T2.nii*"))

    if not (flair and t1 and t1ce and t2):
        missing = []
        if not flair: missing.append("FLAIR")
        if not t1: missing.append("T1")
        if not t1ce: missing.append("T1ce")
        if not t2: missing.append("T2")
        raise FileNotFoundError(f"Missing required MRI modalities {missing} in '{patient_dir}'.")

    nii_ref = nib.load(flair[0])
    affine = nii_ref.affine
    header = nii_ref.header

    f_data = nii_ref.get_fdata().astype(np.float32)
    t1_data = nib.load(t1[0]).get_fdata().astype(np.float32)
    t1ce_data = nib.load(t1ce[0]).get_fdata().astype(np.float32)
    t2_data = nib.load(t2[0]).get_fdata().astype(np.float32)

    volume = np.stack([f_data, t1_data, t1ce_data, t2_data], axis=0)
    return volume, affine, header


def predict_sliding_window(
    model: torch.nn.Module,
    volume: np.ndarray,
    patch_size=(64, 64, 64),
    stride=(32, 32, 32),
    device: torch.device = torch.device("cpu")
) -> np.ndarray:
    """Sliding-window volumetric patch inference with smooth overlapping blending."""
    model.eval()
    norm = RobustZScoreNormalize()
    volume_norm = norm(volume)

    C, D, H, W = volume_norm.shape
    pd, ph, pw = patch_size
    sd, sh, sw = stride

    num_classes = 4
    prob_map = np.zeros((num_classes, D, H, W), dtype=np.float32)
    count_map = np.zeros((D, H, W), dtype=np.float32)

    z_steps = list(range(0, max(1, D - pd + 1), sd))
    if z_steps[-1] + pd < D:
        z_steps.append(D - pd)

    y_steps = list(range(0, max(1, H - ph + 1), sh))
    if y_steps[-1] + ph < H:
        y_steps.append(H - ph)

    x_steps = list(range(0, max(1, W - pw + 1), sw))
    if x_steps[-1] + pw < W:
        x_steps.append(W - pw)

    with torch.no_grad():
        for z in z_steps:
            for y in y_steps:
                for x in x_steps:
                    patch = volume_norm[:, z:z + pd, y:y + ph, x:x + pw]
                    inp = torch.from_numpy(patch).unsqueeze(0).float().to(device)

                    logits = model(inp)
                    probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

                    prob_map[:, z:z + pd, y:y + ph, x:x + pw] += probs
                    count_map[z:z + pd, y:y + ph, x:x + pw] += 1.0

    count_map[count_map == 0] = 1.0
    prob_map = prob_map / count_map
    pred_mask = np.argmax(prob_map, axis=0)

    # Restrict predictions to brain tissue (mask out external air background)
    brain_mask = np.any(volume > 0, axis=0)
    pred_mask[~brain_mask] = 0

    # Remap label 3 back to BraTS standard label 4 (Enhancing Tumor) for official format
    brats_output = pred_mask.copy()
    brats_output[brats_output == 3] = 4

    return brats_output, pred_mask


def main():
    args = parse_args()
    config = default_config
    device = config.system.get_device() if args.device == "auto" else torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"\n{CYAN}{'=' * 75}{RESET}")
    print(f"{BOLD}{MAGENTA}BRAIN CANCER RADIOLOGY INFERENCE (hybrid_model){RESET}".center(85))
    print(f"{CYAN}{'=' * 75}{RESET}")
    print(f" Patient Folder : {YELLOW}{args.patient_dir}{RESET}")
    print(f" Output Folder  : {GREEN}{args.output_dir}{RESET}")
    print(f" Device         : {device}")
    print(f"{CYAN}{'=' * 75}{RESET}\n")

    # Load Model
    if os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt

        # Detect transformer_depth from state_dict if present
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
        print(f"Successfully loaded model weights from {args.checkpoint} (depth={depth}, deep_supervision={use_ds})")
    else:
        print(f"{YELLOW}Warning: Checkpoint not found at {args.checkpoint}. Running inference with initialization.{RESET}")
        model = hybrid_model(
            in_channels=config.model.in_channels,
            num_classes=config.model.num_classes,
            cnn_channels=config.model.cnn_channels,
            transformer_embed_dim=config.model.transformer_embed_dim,
            transformer_depth=config.model.transformer_depth,
            transformer_num_heads=config.model.transformer_num_heads,
            use_deep_supervision=False
        ).to(device)

    # Load MRI Data
    try:
        volume, affine, header = load_patient_modalities(args.patient_dir)
        print(f"Loaded multimodal MRI from {resolve_patient_dir(args.patient_dir)} with dimensions: {volume.shape}")
    except Exception as e:
        print(f"\n{RED}Error loading MRI data: {e}{RESET}")
        print(f"Please provide a valid patient directory containing FLAIR, T1, T1ce, and T2 sequences.")
        sys.exit(1)

    # Predict Segmentation Mask
    print("Performing 3D sliding-window prediction with CNN-Transformer Fusion...")
    brats_mask, internal_mask = predict_sliding_window(
        model=model,
        volume=volume,
        patch_size=config.data.patch_size,
        stride=(32, 32, 32),
        device=device
    )

    # Save NIfTI mask
    patient_id = os.path.basename(args.patient_dir.rstrip("/"))
    save_nii_path = os.path.join(args.output_dir, f"{patient_id}_hybrid_model_seg.nii.gz")
    nii_out = nib.Nifti1Image(brats_mask.astype(np.int16), affine, header)
    nib.save(nii_out, save_nii_path)
    print(f"{GREEN}✓ Saved predicted 3D segmentation mask to: {save_nii_path}{RESET}")

    # Quantify Tumor Volumes
    wt_vox = np.isin(brats_mask, [1, 2, 4]).sum()
    tc_vox = np.isin(brats_mask, [1, 4]).sum()
    et_vox = (brats_mask == 4).sum()

    print(f"\n{BOLD}QUANTIFIED TUMOR VOLUMETRICS:{RESET}")
    print(f" • Whole Tumor (WT) : {wt_vox:,} voxels")
    print(f" • Tumor Core (TC)  : {tc_vox:,} voxels")
    print(f" • Enhancing Tumor (ET): {et_vox:,} voxels")

    # Generate 2D Multi-Planar Overlay (Axial plane: axis 2 of BraTS NIfTI)
    tumor_counts_axial = np.sum(brats_mask > 0, axis=(0, 1))
    slice_idx = int(np.argmax(tumor_counts_axial)) if wt_vox > 0 else volume.shape[3] // 2
    save_png_path = os.path.join(args.output_dir, f"{patient_id}_segmentation_overlay.png")

    set_publication_style()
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
    print(f"{GREEN}✓ Saved clinical visualization slice to: {save_png_path}{RESET}\n")

if __name__ == "__main__":
    main()
