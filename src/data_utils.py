"""
Data preprocessing utilities for brain tumor segmentation.
"""

import os
import numpy as np
import nibabel as nib
from pathlib import Path
from typing import Tuple, List, Optional
import yaml


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def load_nifti(file_path: str) -> Tuple[np.ndarray, nib.Nifti1Image]:
    """
    Load a NIfTI file and return the data array and image object.
    
    Args:
        file_path: Path to .nii or .nii.gz file
        
    Returns:
        data: numpy array of image data
        img: nibabel image object
    """
    img = nib.load(file_path)
    data = img.get_fdata()
    return data, img


def normalize_image(image: np.ndarray, method: str = 'z-score') -> np.ndarray:
    """
    Normalize image intensity values.
    
    Args:
        image: Input image array
        method: Normalization method ('z-score', 'min-max', or 'percentile')
        
    Returns:
        Normalized image array
    """
    if method == 'z-score':
        # Z-score normalization (mean=0, std=1)
        mean = np.mean(image[image > 0])  # Exclude background
        std = np.std(image[image > 0])
        if std > 0:
            normalized = (image - mean) / std
        else:
            normalized = image - mean
            
    elif method == 'min-max':
        # Min-max normalization to [0, 1]
        min_val = np.min(image)
        max_val = np.max(image)
        if max_val > min_val:
            normalized = (image - min_val) / (max_val - min_val)
        else:
            normalized = image
            
    elif method == 'percentile':
        # Percentile-based normalization (robust to outliers)
        p1, p99 = np.percentile(image[image > 0], [1, 99])
        normalized = np.clip(image, p1, p99)
        normalized = (normalized - p1) / (p99 - p1)
        
    else:
        raise ValueError(f"Unknown normalization method: {method}")
    
    return normalized


def extract_2d_slices(
    volume: np.ndarray,
    slice_range: Optional[Tuple[int, int]] = None,
    axis: int = 2
) -> np.ndarray:
    """
    Extract 2D slices from 3D volume.
    
    Args:
        volume: 3D numpy array (H, W, D)
        slice_range: Tuple of (start_slice, end_slice). If None, use all slices.
        axis: Axis along which to slice (0=sagittal, 1=coronal, 2=axial)
        
    Returns:
        Array of 2D slices (N, H, W)
    """
    if slice_range is None:
        slice_range = (0, volume.shape[axis])
    
    start_idx, end_idx = slice_range
    
    if axis == 2:  # Axial (most common)
        slices = volume[:, :, start_idx:end_idx]
        slices = np.transpose(slices, (2, 0, 1))  # (D, H, W)
    elif axis == 1:  # Coronal
        slices = volume[:, start_idx:end_idx, :]
        slices = np.transpose(slices, (1, 0, 2))  # (D, H, W)
    elif axis == 0:  # Sagittal
        slices = volume[start_idx:end_idx, :, :]
    else:
        raise ValueError(f"Invalid axis: {axis}. Must be 0, 1, or 2.")
    
    return slices


def resize_slice(slice_2d: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """
    Resize a 2D slice to target size.
    
    Args:
        slice_2d: 2D numpy array
        target_size: Tuple of (height, width)
        
    Returns:
        Resized 2D array
    """
    from skimage.transform import resize
    
    # Use order=1 for bilinear interpolation (images) or order=0 for nearest neighbor (masks)
    # Preserve range to avoid changing intensity values
    resized = resize(slice_2d, target_size, order=1, preserve_range=True, anti_aliasing=True)
    return resized


def process_segmentation_mask(mask: np.ndarray) -> dict:
    """
    Process segmentation mask to create binary masks for different tumor regions.
    
    BraTS labels:
    - 0: Background
    - 1: Necrotic and non-enhancing tumor core (NCR/NET)
    - 2: Peritumoral edema
    - 4: GD-enhancing tumor (ET)
    
    Args:
        mask: Segmentation mask with BraTS labels
        
    Returns:
        Dictionary with binary masks for different regions
    """
    masks = {
        'whole_tumor': np.isin(mask, [1, 2, 4]).astype(np.float32),  # All tumor
        'tumor_core': np.isin(mask, [1, 4]).astype(np.float32),      # NCR + ET
        'enhancing_tumor': (mask == 4).astype(np.float32),            # Only ET
        'original': mask.astype(np.float32)
    }
    
    return masks


def check_slice_validity(slice_2d: np.ndarray, mask_slice: np.ndarray, min_tumor_pixels: int = 10) -> bool:
    """
    Check if a slice contains enough tumor pixels to be useful for training.
    
    Args:
        slice_2d: 2D image slice
        mask_slice: 2D mask slice
        min_tumor_pixels: Minimum number of tumor pixels required
        
    Returns:
        True if slice is valid, False otherwise
    """
    tumor_pixels = np.sum(mask_slice > 0)
    return tumor_pixels >= min_tumor_pixels


def get_brats_file_paths(patient_dir: Path, modality: str = 'flair') -> dict:
    """
    Get file paths for a BraTS patient directory.
    
    Args:
        patient_dir: Path to patient directory
        modality: MRI modality to use ('t1', 't1ce', 't2', 'flair')
        
    Returns:
        Dictionary with paths to image and segmentation files
    """
    patient_id = patient_dir.name
    
    # BraTS naming convention
    image_file = patient_dir / f"{patient_id}_{modality}.nii.gz"
    seg_file = patient_dir / f"{patient_id}_seg.nii.gz"
    
    # Alternative naming (older BraTS versions)
    if not image_file.exists():
        image_file = patient_dir / f"{patient_id}_{modality.upper()}.nii.gz"
    
    if not seg_file.exists():
        seg_file = patient_dir / f"{patient_id}_seg.nii.gz"
    
    return {
        'image': image_file,
        'segmentation': seg_file,
        'patient_id': patient_id
    }


def create_train_val_split(
    patient_dirs: List[Path],
    val_split: float = 0.2,
    random_seed: int = 42
) -> Tuple[List[Path], List[Path]]:
    """
    Split patient directories into training and validation sets.
    
    Args:
        patient_dirs: List of patient directory paths
        val_split: Fraction of data to use for validation
        random_seed: Random seed for reproducibility
        
    Returns:
        Tuple of (train_dirs, val_dirs)
    """
    np.random.seed(random_seed)
    
    # Shuffle patient directories
    patient_dirs = list(patient_dirs)
    np.random.shuffle(patient_dirs)
    
    # Split
    n_val = int(len(patient_dirs) * val_split)
    val_dirs = patient_dirs[:n_val]
    train_dirs = patient_dirs[n_val:]
    
    return train_dirs, val_dirs


if __name__ == "__main__":
    # Test loading config
    config = load_config()
    print("Configuration loaded successfully:")
    print(f"Image size: {config['IMAGE_SIZE']}")
    print(f"Modality: {config['USE_MODALITY']}")
    print(f"Batch size: {config['BATCH_SIZE']}")