"""
Loss functions and metrics for segmentation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Dice Loss for binary segmentation.
    
    Dice coefficient measures overlap between prediction and ground truth.
    Dice Loss = 1 - Dice Coefficient
    """
    
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, predictions, targets):
        """
        Args:
            predictions: Model output (B, 1, H, W) - values between 0 and 1
            targets: Ground truth masks (B, 1, H, W) - binary 0 or 1
        
        Returns:
            Dice loss value
        """
        # Flatten
        predictions = predictions.view(-1)
        targets = targets.view(-1)
        
        # Calculate Dice coefficient
        intersection = (predictions * targets).sum()
        dice_coef = (2. * intersection + self.smooth) / (
            predictions.sum() + targets.sum() + self.smooth
        )
        
        # Dice loss
        return 1 - dice_coef


class DiceBCELoss(nn.Module):
    """
    Combined Dice Loss and Binary Cross Entropy Loss.
    
    This combination often works better than either loss alone:
    - Dice Loss: Handles class imbalance well
    - BCE Loss: Provides smooth gradients
    """
    
    def __init__(self, dice_weight=0.5, bce_weight=0.5):
        super(DiceBCELoss, self).__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.dice_loss = DiceLoss()
        self.bce_loss = nn.BCELoss()
    
    def forward(self, predictions, targets):
        dice = self.dice_loss(predictions, targets)
        bce = self.bce_loss(predictions, targets)
        
        return self.dice_weight * dice + self.bce_weight * bce


def dice_coefficient(predictions, targets, threshold=0.5, smooth=1e-6):
    """
    Calculate Dice coefficient (evaluation metric).
    
    Args:
        predictions: Model output (B, 1, H, W)
        targets: Ground truth (B, 1, H, W)
        threshold: Threshold to binarize predictions
        smooth: Smoothing factor
    
    Returns:
        Dice coefficient (0 to 1, higher is better)
    """
    # Binarize predictions
    predictions = (predictions > threshold).float()
    
    # Flatten
    predictions = predictions.view(-1)
    targets = targets.view(-1)
    
    # Calculate intersection and union
    intersection = (predictions * targets).sum()
    
    dice = (2. * intersection + smooth) / (
        predictions.sum() + targets.sum() + smooth
    )
    
    return dice.item()


def iou_score(predictions, targets, threshold=0.5, smooth=1e-6):
    """
    Calculate Intersection over Union (IoU) score.
    
    Args:
        predictions: Model output (B, 1, H, W)
        targets: Ground truth (B, 1, H, W)
        threshold: Threshold to binarize predictions
        smooth: Smoothing factor
    
    Returns:
        IoU score (0 to 1, higher is better)
    """
    # Binarize predictions
    predictions = (predictions > threshold).float()
    
    # Flatten
    predictions = predictions.view(-1)
    targets = targets.view(-1)
    
    # Calculate intersection and union
    intersection = (predictions * targets).sum()
    union = predictions.sum() + targets.sum() - intersection
    
    iou = (intersection + smooth) / (union + smooth)
    
    return iou.item()


def pixel_accuracy(predictions, targets, threshold=0.5):
    """
    Calculate pixel-wise accuracy.
    
    Args:
        predictions: Model output (B, 1, H, W)
        targets: Ground truth (B, 1, H, W)
        threshold: Threshold to binarize predictions
    
    Returns:
        Accuracy (0 to 1)
    """
    # Binarize predictions
    predictions = (predictions > threshold).float()
    
    # Calculate accuracy
    correct = (predictions == targets).float().sum()
    total = torch.numel(predictions)
    
    return (correct / total).item()


def test_losses():
    """Test loss functions with dummy data."""
    print("Testing loss functions...")
    
    # Create dummy data
    batch_size = 4
    predictions = torch.rand(batch_size, 1, 240, 240)  # Random predictions [0, 1]
    targets = torch.randint(0, 2, (batch_size, 1, 240, 240)).float()  # Binary targets
    
    print(f"\nPredictions shape: {predictions.shape}")
    print(f"Targets shape: {targets.shape}")
    print(f"Predictions range: [{predictions.min():.3f}, {predictions.max():.3f}]")
    print(f"Targets unique values: {torch.unique(targets).tolist()}")
    
    # Test Dice Loss
    dice_loss = DiceLoss()
    loss_value = dice_loss(predictions, targets)
    print(f"\nDice Loss: {loss_value:.4f}")
    
    # Test Dice-BCE Loss
    dice_bce_loss = DiceBCELoss()
    combined_loss = dice_bce_loss(predictions, targets)
    print(f"Dice-BCE Loss: {combined_loss:.4f}")
    
    # Test metrics
    dice = dice_coefficient(predictions, targets)
    iou = iou_score(predictions, targets)
    acc = pixel_accuracy(predictions, targets)
    
    print(f"\nMetrics:")
    print(f"  Dice Coefficient: {dice:.4f}")
    print(f"  IoU Score: {iou:.4f}")
    print(f"  Pixel Accuracy: {acc:.4f}")
    
    print("\n✓ Loss functions test passed!")


if __name__ == "__main__":
    test_losses()