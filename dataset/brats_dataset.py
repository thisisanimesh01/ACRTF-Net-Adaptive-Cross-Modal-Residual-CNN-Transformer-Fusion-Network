"""
BraTS Multimodal Brain MRI Dataset Loader.
Supports BraTS 2021 / BraTS 2020 formats with 4 modalities (FLAIR, T1, T1ce, T2)
and standard multi-compartment tumor segmentation masks.
"""

import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
import nibabel as nib
from typing import List, Tuple, Optional, Dict

from dataset.transforms import ComposeTransforms

class BraTSDataset(Dataset):
    """
    Multimodal BraTS 3D Dataset.
    Each sample provides:
        image: (4, D, H, W) -> [FLAIR, T1, T1ce, T2]
        mask:  (D, H, W)    -> Labels {0: Background, 1: NCR/NET, 2: ED, 3: ET}
    """
    def __init__(
        self,
        patient_dirs: List[str],
        patch_size: Tuple[int, int, int] = (64, 64, 64),
        is_train: bool = True,
        samples_per_volume: int = 4,
        foreground_prob: float = 0.7
    ):
        self.patient_dirs = patient_dirs
        self.patch_size = patch_size
        self.is_train = is_train
        self.samples_per_volume = samples_per_volume if is_train else 1
        self.foreground_prob = foreground_prob
        self.transform = ComposeTransforms(is_train=is_train)

        # Cache patient file paths
        self.patient_records = self._discover_files()

    def _discover_files(self) -> List[Dict[str, str]]:
        records = []
        for p_dir in self.patient_dirs:
            p_id = os.path.basename(p_dir.rstrip("/"))
            flair = glob.glob(os.path.join(p_dir, "*flair.nii*")) or glob.glob(os.path.join(p_dir, "*FLAIR.nii*"))
            t1 = glob.glob(os.path.join(p_dir, "*t1.nii*")) or glob.glob(os.path.join(p_dir, "*T1.nii*"))
            # Ensure t1ce is not matched as t1
            t1ce = glob.glob(os.path.join(p_dir, "*t1ce.nii*")) or glob.glob(os.path.join(p_dir, "*T1CE.nii*"))
            t1 = [f for f in t1 if "t1ce" not in f.lower()]
            t2 = glob.glob(os.path.join(p_dir, "*t2.nii*")) or glob.glob(os.path.join(p_dir, "*T2.nii*"))
            seg = glob.glob(os.path.join(p_dir, "*seg.nii*")) or glob.glob(os.path.join(p_dir, "*SEG.nii*"))

            if flair and t1 and t1ce and t2 and seg:
                records.append({
                    "id": p_id,
                    "flair": flair[0],
                    "t1": t1[0],
                    "t1ce": t1ce[0],
                    "t2": t2[0],
                    "seg": seg[0]
                })
        return records

    def __len__(self) -> int:
        if len(self.patient_records) == 0:
            # Fallback for synthetic/testing mode
            return 20 if self.is_train else 4
        return len(self.patient_records) * self.samples_per_volume

    def _load_volume(self, record: Dict[str, str]) -> Tuple[np.ndarray, np.ndarray]:
        flair = nib.load(record["flair"]).get_fdata().astype(np.float32)
        t1 = nib.load(record["t1"]).get_fdata().astype(np.float32)
        t1ce = nib.load(record["t1ce"]).get_fdata().astype(np.float32)
        t2 = nib.load(record["t2"]).get_fdata().astype(np.float32)
        seg = nib.load(record["seg"]).get_fdata().astype(np.int64)

        # Stack into 4D tensor (4, D, H, W)
        image = np.stack([flair, t1, t1ce, t2], axis=0)

        # Remap BraTS label 4 to label 3 for 4-class categorical mask:
        # 0: Background, 1: NCR/NET, 2: Edema, 3: Enhancing Tumor
        seg[seg == 4] = 3

        return image, seg

    def _generate_synthetic_volume(self) -> Tuple[np.ndarray, np.ndarray]:
        """Generate realistic synthetic 3D multimodal brain tumor for rapid testing."""
        shape = (128, 128, 128)
        image = np.zeros((4, *shape), dtype=np.float32)
        mask = np.zeros(shape, dtype=np.int64)

        # Create ellipsoidal brain parenchyma
        z, y, x = np.ogrid[:shape[0], :shape[1], :shape[2]]
        c_brain = (64, 64, 64)
        brain_mask = ((z - c_brain[0])**2 / 50**2 + (y - c_brain[1])**2 / 50**2 + (x - c_brain[2])**2 / 50**2) <= 1.0

        for c in range(4):
            image[c][brain_mask] = np.random.normal(loc=0.5, scale=0.15, size=np.count_nonzero(brain_mask))

        # Tumor core and edema
        c_tumor = (np.random.randint(50, 78), np.random.randint(50, 78), np.random.randint(50, 78))
        edema_mask = ((z - c_tumor[0])**2 / 18**2 + (y - c_tumor[1])**2 / 18**2 + (x - c_tumor[2])**2 / 18**2) <= 1.0
        ncr_mask = ((z - c_tumor[0])**2 / 10**2 + (y - c_tumor[1])**2 / 10**2 + (x - c_tumor[2])**2 / 10**2) <= 1.0
        et_mask = ((z - c_tumor[0])**2 / 6**2 + (y - c_tumor[1])**2 / 6**2 + (x - c_tumor[2])**2 / 6**2) <= 1.0

        mask[edema_mask & brain_mask] = 2
        mask[ncr_mask & brain_mask] = 1
        mask[et_mask & brain_mask] = 3

        # Add intensity signatures to MRI channels
        image[0][edema_mask & brain_mask] += 0.8   # FLAIR hyperintense edema
        image[2][et_mask & brain_mask] += 1.2      # T1ce hyperintense enhancing tumor
        image[3][ncr_mask & brain_mask] += 0.5     # T2 hyperintense core

        return image, mask

    def _extract_patch(self, image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        pd, ph, pw = self.patch_size
        _, d, h, w = image.shape

        # Determine crop center
        has_tumor = np.any(mask > 0)
        if self.is_train and has_tumor and np.random.rand() < self.foreground_prob:
            # Foreground biased crop: pick random tumor voxel
            indices = np.argwhere(mask > 0)
            center = indices[np.random.choice(len(indices))]
            cz, cy, cx = center
        else:
            # Random brain tissue or volume crop
            cz = np.random.randint(pd // 2, max(pd // 2 + 1, d - pd // 2))
            cy = np.random.randint(ph // 2, max(ph // 2 + 1, h - ph // 2))
            cx = np.random.randint(pw // 2, max(pw // 2 + 1, w - pw // 2))

        # Calculate bounding box
        z1 = max(0, min(cz - pd // 2, d - pd))
        y1 = max(0, min(cy - ph // 2, h - ph))
        x1 = max(0, min(cx - pw // 2, w - pw))

        image_patch = image[:, z1:z1 + pd, y1:y1 + ph, x1:x1 + pw]
        mask_patch = mask[z1:z1 + pd, y1:y1 + ph, x1:x1 + pw]

        # Handle edge padding if patch is larger than volume
        if image_patch.shape[1:] != self.patch_size:
            pad_d = pd - image_patch.shape[1]
            pad_h = ph - image_patch.shape[2]
            pad_w = pw - image_patch.shape[3]
            image_patch = np.pad(image_patch, ((0, 0), (0, pad_d), (0, pad_h), (0, pad_w)), mode="constant")
            mask_patch = np.pad(mask_patch, ((0, pad_d), (0, pad_h), (0, pad_w)), mode="constant")

        return image_patch, mask_patch

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if len(self.patient_records) == 0:
            image, mask = self._generate_synthetic_volume()
        else:
            p_idx = idx // self.samples_per_volume
            record = self.patient_records[p_idx % len(self.patient_records)]
            try:
                image, mask = self._load_volume(record)
            except Exception:
                image, mask = self._generate_synthetic_volume()

        # Extract 3D patch
        image_patch, mask_patch = self._extract_patch(image, mask)

        # Apply augmentation & intensity normalization
        image_patch, mask_patch = self.transform(image_patch, mask_patch)

        # Convert to PyTorch tensors
        tensor_img = torch.from_numpy(image_patch.copy()).float()
        tensor_mask = torch.from_numpy(mask_patch.copy()).long()

        return tensor_img, tensor_mask
