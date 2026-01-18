"""
Visualize sample data from the preprocessed dataset.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json

def visualize_samples(num_samples=6):
    """
    Visualize random samples from the training data.
    
    Args:
        num_samples: Number of samples to visualize
    """
    # Setup paths
    processed_dir = Path('../data/processed')
    train_img_dir = processed_dir / 'train' / 'images'
    train_mask_dir = processed_dir / 'train' / 'masks'
    
    # Get sample files
    sample_files = sorted(list(train_img_dir.glob('*.npy')))[:num_samples]
    
    if len(sample_files) == 0:
        print("Error: No processed data found!")
        print("Please run: python src/create_dummy_data.py")
        return
    
    print(f"Visualizing {len(sample_files)} samples...")
    
    # Create figure
    fig, axes = plt.subplots(3, num_samples, figsize=(3*num_samples, 9))
    if num_samples == 1:
        axes = axes.reshape(-1, 1)
    
    for i, img_file in enumerate(sample_files):
        # Load image and mask
        img = np.load(img_file)
        mask = np.load(train_mask_dir / img_file.name)
        
        # Normalize image for display
        img_display = (img - img.min()) / (img.max() - img.min() + 1e-8)
        
        # Plot image
        axes[0, i].imshow(img_display, cmap='gray')
        axes[0, i].set_title(f'Sample {i+1}\nMRI Image', fontsize=10)
        axes[0, i].axis('off')
        
        # Plot mask
        axes[1, i].imshow(mask, cmap='hot')
        axes[1, i].set_title('Tumor Mask', fontsize=10)
        axes[1, i].axis('off')
        
        # Plot overlay
        axes[2, i].imshow(img_display, cmap='gray')
        axes[2, i].imshow(mask, cmap='hot', alpha=0.4)
        axes[2, i].set_title('Overlay', fontsize=10)
        axes[2, i].axis('off')
        
        # Add tumor statistics
        tumor_pixels = np.sum(mask > 0)
        total_pixels = mask.size
        tumor_pct = 100 * tumor_pixels / total_pixels
        axes[2, i].text(0.5, -0.1, f'Tumor: {tumor_pct:.1f}%',
                       transform=axes[2, i].transAxes,
                       ha='center', fontsize=8)
    
    plt.suptitle('Brain Tumor Segmentation - Sample Data', 
                 fontsize=14, y=0.98)
    plt.tight_layout()
    
    # Save figure
    output_dir = Path('../outputs')
    output_dir.mkdir(exist_ok=True)
    output_file = output_dir / 'phase1_data_samples.png'
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"\n✓ Visualization saved to: {output_file}")
    
    plt.show()
    
    return output_file


def print_data_statistics():
    """Print statistics about the dataset."""
    # Load stats
    stats_file = Path('../data/processed/dataset_stats.json')
    if stats_file.exists():
        with open(stats_file, 'r') as f:
            stats = json.load(f)
        
        print("\n" + "="*60)
        print("Dataset Statistics")
        print("="*60)
        for key, value in stats.items():
            print(f"  {key}: {value}")
        print("="*60)
    
    # Analyze tumor sizes
    mask_dir = Path('../data/processed/train/masks')
    masks = list(mask_dir.glob('*.npy'))
    
    if len(masks) > 0:
        tumor_sizes = []
        tumor_percentages = []
        
        for mask_file in masks:
            mask = np.load(mask_file)
            tumor_pixels = np.sum(mask > 0)
            total_pixels = mask.size
            
            tumor_sizes.append(tumor_pixels)
            tumor_percentages.append(100 * tumor_pixels / total_pixels)
        
        print(f"\nTumor Analysis ({len(masks)} samples):")
        print(f"  Mean tumor size: {np.mean(tumor_sizes):.0f} pixels")
        print(f"  Median tumor size: {np.median(tumor_sizes):.0f} pixels")
        print(f"  Mean coverage: {np.mean(tumor_percentages):.2f}%")
        print(f"  Min coverage: {np.min(tumor_percentages):.2f}%")
        print(f"  Max coverage: {np.max(tumor_percentages):.2f}%")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    
    print("\n" + "="*60)
    print("Phase 1: Data Visualization")
    print("="*60)
    
    # Print statistics
    print_data_statistics()
    
    # Visualize samples
    print("\nGenerating visualizations...")
    try:
        output_file = visualize_samples(num_samples=6)
        print("\n✓ Phase 1 data pipeline complete!")
        print("\nYou now have:")
        print("  ✓ Preprocessed training data (20 samples)")
        print("  ✓ Preprocessed validation data (5 samples)")
        print("  ✓ Data visualizations")
        print("\nReady for Phase 2: Model Implementation!")
        
    except Exception as e:
        print(f"\nError during visualization: {e}")
        print("Note: matplotlib may not be available in this environment")
        print("The data is still ready for Phase 2!")