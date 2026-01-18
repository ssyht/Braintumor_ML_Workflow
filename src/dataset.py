"""
PyTorch Dataset class for brain tumor segmentation.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Tuple, Optional, Callable
import albumentations as A
from albumentations.pytorch import ToTensorV2


class BrainTumorDataset(Dataset):
    """
    PyTorch Dataset for brain tumor segmentation.
    
    Loads preprocessed 2D slices and their corresponding masks.
    """
    
    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        transform: Optional[Callable] = None
    ):
        """
        Args:
            data_dir: Path to processed data directory
            split: 'train' or 'val'
            transform: Optional transform to apply to images and masks
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        
        # Get image and mask paths
        self.image_dir = self.data_dir / split / 'images'
        self.mask_dir = self.data_dir / split / 'masks'
        
        # List all image files
        self.image_files = sorted(list(self.image_dir.glob('*.npy')))
        
        if len(self.image_files) == 0:
            raise ValueError(f"No images found in {self.image_dir}")
        
        print(f"Loaded {len(self.image_files)} {split} samples")
    
    def __len__(self) -> int:
        return len(self.image_files)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single sample.
        
        Returns:
            image: Tensor of shape (1, H, W)
            mask: Tensor of shape (1, H, W)
        """
        # Load image and mask
        img_path = self.image_files[idx]
        mask_path = self.mask_dir / img_path.name
        
        image = np.load(img_path)  # (H, W)
        mask = np.load(mask_path)   # (H, W)
        
        # Add channel dimension for transform
        image = image[..., np.newaxis]  # (H, W, 1)
        mask = mask[..., np.newaxis]    # (H, W, 1)
        
        # Apply transforms if any
        if self.transform:
            transformed = self.transform(image=image, mask=mask)
            image = transformed['image']
            mask = transformed['mask']
        else:
            # Convert to tensors manually
            image = torch.from_numpy(image).permute(2, 0, 1).float()  # (1, H, W)
            mask = torch.from_numpy(mask).permute(2, 0, 1).float()    # (1, H, W)
        
        return image, mask


def get_train_transforms(image_size: Tuple[int, int] = (240, 240)):
    """
    Get augmentation transforms for training.
    
    Args:
        image_size: Target image size (H, W)
        
    Returns:
        Albumentations compose object
    """
    return A.Compose([
        A.Resize(height=image_size[0], width=image_size[1]),
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=15, p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.1,
            rotate_limit=0,
            p=0.5
        ),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        A.GaussNoise(var_limit=(0.01, 0.05), p=0.2),
        ToTensorV2()
    ])


def get_val_transforms(image_size: Tuple[int, int] = (240, 240)):
    """
    Get transforms for validation (no augmentation).
    
    Args:
        image_size: Target image size (H, W)
        
    Returns:
        Albumentations compose object
    """
    return A.Compose([
        A.Resize(height=image_size[0], width=image_size[1]),
        ToTensorV2()
    ])


def get_dataloaders(
    data_dir: str,
    batch_size: int = 8,
    image_size: Tuple[int, int] = (240, 240),
    num_workers: int = 4,
    use_augmentation: bool = True
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation dataloaders.
    
    Args:
        data_dir: Path to processed data directory
        batch_size: Batch size
        image_size: Image size (H, W)
        num_workers: Number of workers for data loading
        use_augmentation: Whether to use data augmentation
        
    Returns:
        Tuple of (train_loader, val_loader)
    """
    # Get transforms
    if use_augmentation:
        train_transform = get_train_transforms(image_size)
    else:
        train_transform = get_val_transforms(image_size)
    
    val_transform = get_val_transforms(image_size)
    
    # Create datasets
    train_dataset = BrainTumorDataset(
        data_dir=data_dir,
        split='train',
        transform=train_transform
    )
    
    val_dataset = BrainTumorDataset(
        data_dir=data_dir,
        split='val',
        transform=val_transform
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader


if __name__ == "__main__":
    # Test dataset loading
    import yaml
    
    # Load config
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Create dataloaders
    try:
        train_loader, val_loader = get_dataloaders(
            data_dir=config['PROCESSED_DIR'],
            batch_size=config['BATCH_SIZE'],
            image_size=tuple(config['IMAGE_SIZE']),
            num_workers=0  # Use 0 for testing
        )
        
        print(f"\nTrain batches: {len(train_loader)}")
        print(f"Val batches: {len(val_loader)}")
        
        # Test loading one batch
        images, masks = next(iter(train_loader))
        print(f"\nBatch shape:")
        print(f"  Images: {images.shape}")
        print(f"  Masks: {masks.shape}")
        print(f"  Image range: [{images.min():.2f}, {images.max():.2f}]")
        print(f"  Mask values: {torch.unique(masks)}")
        
        print("\n✓ Dataset loading successful!")
        
    except Exception as e:
        print(f"\nError loading dataset: {e}")
        print("\nMake sure you've run preprocessing first:")
        print("  python src/preprocess_data.py")