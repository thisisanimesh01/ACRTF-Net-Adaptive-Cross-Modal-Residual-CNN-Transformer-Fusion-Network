"""
Data Preprocessing & Augmentation Transforms for 3D Multimodal Brain MRI.
Performs intensity standardization on brain parenchyma and robust spatial transformations.
"""

import numpy as np
import torch
from typing import Tuple, Optional, Union

class RobustZScoreNormalize:
    """
    Standardize MRI intensity values using mean and std calculated
    ONLY on non-zero brain voxels (ignoring black background air).
    """
    def __call__(self, image: np.ndarray) -> np.ndarray:
        # image shape: (C, D, H, W)
        norm_img = np.zeros_like(image, dtype=np.float32)
        for c in range(image.shape[0]):
            channel = image[c]
            mask = channel > 0
            if np.count_nonzero(mask) > 0:
                mean = np.mean(channel[mask])
                std = np.std(channel[mask])
                if std > 1e-6:
                    norm_img[c][mask] = (channel[mask] - mean) / std
                else:
                    norm_img[c][mask] = channel[mask] - mean
            else:
                norm_img[c] = channel
        return norm_img


class RandomFlip3D:
    """Random 3D spatial flip along specified axes."""
    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # Spatial axes are 1, 2, 3 in (C, D, H, W) and (D, H, W)
        for axis in (1, 2, 3):
            if np.random.rand() < self.p:
                image = np.flip(image, axis=axis)
                mask = np.flip(mask, axis=axis - 1)
        return np.ascontiguousarray(image), np.ascontiguousarray(mask)


class RandomRotation90_3D:
    """Random 90-degree rotations in the axial plane (H, W)."""
    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if np.random.rand() < self.p:
            k = np.random.choice([1, 2, 3])
            image = np.rot90(image, k=k, axes=(2, 3))
            mask = np.rot90(mask, k=k, axes=(1, 2))
        return np.ascontiguousarray(image), np.ascontiguousarray(mask)


class RandomIntensityScaleShift:
    """Random intensity scaling and shifting for contrast robustness."""
    def __init__(self, scale_range: Tuple[float, float] = (0.9, 1.1), shift_range: Tuple[float, float] = (-0.1, 0.1), p: float = 0.5):
        self.scale_range = scale_range
        self.shift_range = shift_range
        self.p = p

    def __call__(self, image: np.ndarray) -> np.ndarray:
        if np.random.rand() < self.p:
            scale = np.random.uniform(self.scale_range[0], self.scale_range[1])
            shift = np.random.uniform(self.shift_range[0], self.shift_range[1])
            image = image * scale + shift
        return image


class ComposeTransforms:
    """Chain together 3D transforms."""
    def __init__(self, is_train: bool = True):
        self.is_train = is_train
        self.normalizer = RobustZScoreNormalize()
        self.flip = RandomFlip3D(p=0.5)
        self.rot90 = RandomRotation90_3D(p=0.5)
        self.intensity = RandomIntensityScaleShift(p=0.5)

    def __call__(self, image: np.ndarray, mask: Optional[np.ndarray] = None) -> Union[Tuple[np.ndarray, np.ndarray], np.ndarray]:
        # Always normalize intensity
        image = self.normalizer(image)

        if self.is_train and mask is not None:
            image, mask = self.flip(image, mask)
            image, mask = self.rot90(image, mask)
            image = self.intensity(image)
            return image, mask

        if mask is not None:
            return image, mask
        return image
