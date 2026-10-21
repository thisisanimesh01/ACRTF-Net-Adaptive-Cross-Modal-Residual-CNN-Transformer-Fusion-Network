"""
DataLoader factory for Multimodal Brain Cancer Segmentation.
Splits BraTS patient cohorts and constructs train, validation, and test PyTorch DataLoaders.
"""

import os
import glob
from typing import Tuple, List, Dict
import torch
from torch.utils.data import DataLoader

from configs.config import default_config, Config
from dataset.brats_dataset import BraTSDataset

def discover_patient_folders(data_dir: str) -> List[str]:
    """Find all patient subdirectories containing BraTS MRI sequences."""
    candidates = []
    if not os.path.exists(data_dir):
        return candidates

    def is_patient_folder(p: str) -> bool:
        if not os.path.isdir(p):
            return False
        files = os.listdir(p)
        return any(f.endswith(".nii") or f.endswith(".nii.gz") for f in files)

    # 1. Direct subdirectories in data_dir
    for entry in sorted(os.listdir(data_dir)):
        full_path = os.path.join(data_dir, entry)
        if is_patient_folder(full_path):
            candidates.append(full_path)

    # 2. If subdirectories like BraTS2021_Training_Data exist, search inside them too
    training_sub = os.path.join(data_dir, "BraTS2021_Training_Data")
    if os.path.isdir(training_sub):
        for entry in sorted(os.listdir(training_sub)):
            full_path = os.path.join(training_sub, entry)
            if is_patient_folder(full_path) and full_path not in candidates:
                candidates.append(full_path)

    return candidates


def build_dataloaders(config: Config = default_config) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, List[str]]]:
    """
    Builds train, validation, and test DataLoaders.
    Returns:
        (train_loader, val_loader, test_loader, split_dict)
    """
    data_dir = config.data.data_dir
    patient_dirs = discover_patient_folders(data_dir)

    # Train / Val / Test splitting
    n_patients = len(patient_dirs)
    if n_patients >= 3:
        n_train = max(1, int(n_patients * config.data.train_ratio))
        n_val = max(1, int(n_patients * config.data.val_ratio))
        train_patients = patient_dirs[:n_train]
        val_patients = patient_dirs[n_train:n_train + n_val]
        test_patients = patient_dirs[n_train + n_val:]
        if len(test_patients) == 0:
            test_patients = val_patients
    elif n_patients == 2:
        # Both patients used for training (larger sample count) with val/test from same patients
        train_patients = patient_dirs  # Train on both for small cohort
        val_patients = patient_dirs    # Validate on both
        test_patients = patient_dirs   # Test on both
    elif n_patients == 1:
        train_patients = patient_dirs
        val_patients = patient_dirs
        test_patients = patient_dirs
    else:
        # Fallback: synthetic cohorts for pipeline dry run / unit testing
        train_patients = ["data/synthetic_patient_01", "data/synthetic_patient_02"]
        val_patients = ["data/synthetic_patient_03"]
        test_patients = ["data/synthetic_patient_04"]

    # Datasets — with limited patients, extract many diverse 3D patches per volume
    train_dataset = BraTSDataset(
        patient_dirs=train_patients,
        patch_size=config.data.patch_size,
        is_train=True,
        samples_per_volume=16,    # More patches per patient for diversity
        foreground_prob=0.75      # 75% patches centered on tumor region
    )

    val_dataset = BraTSDataset(
        patient_dirs=val_patients,
        patch_size=config.data.patch_size,
        is_train=False,
        samples_per_volume=8,
        foreground_prob=0.5
    )

    test_dataset = BraTSDataset(
        patient_dirs=test_patients,
        patch_size=config.data.patch_size,
        is_train=False,
        samples_per_volume=8,
        foreground_prob=0.5
    )

    # macOS MPS-safe: use 0 workers on Darwin to avoid POSIX shared memory restrictions
    import platform
    is_mac = platform.system() == "Darwin"
    nw = 0 if is_mac else config.data.num_workers
    mp_ctx = None if is_mac else ("fork" if platform.system() != "Windows" else None)

    # Dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.data.batch_size,
        shuffle=True,
        num_workers=nw,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        multiprocessing_context=mp_ctx if nw > 0 else None,
        persistent_workers=(nw > 0)
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.data.batch_size,
        shuffle=False,
        num_workers=nw,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        multiprocessing_context=mp_ctx if nw > 0 else None,
        persistent_workers=(nw > 0)
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.data.batch_size,
        shuffle=False,
        num_workers=nw,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        multiprocessing_context=mp_ctx if nw > 0 else None,
        persistent_workers=(nw > 0)
    )

    split_dict = {
        "train": train_patients,
        "val": val_patients,
        "test": test_patients
    }

    return train_loader, val_loader, test_loader, split_dict
