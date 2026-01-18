"""
Standalone script to create dummy training data.
This doesn't require medical imaging libraries - just numpy.
"""

import numpy as np
from pathlib import Path
import json

def create_dummy_data():
    """Create synthetic brain-like images with tumor masks for testing."""
    
    output_dir = Path('../data/processed')
    print("Creating dummy data for testing...")
    print(f"Output directory: {output_dir}")
    
    # Settings
    num_train = 20
    num_val = 5
    image_size = (240, 240)
    
    for split, num_samples in [('train', num_train), ('val', num_val)]:
        img_dir = output_dir / split / 'images'
        mask_dir = output_dir / split / 'masks'
        img_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nCreating {split} data ({num_samples} samples)...")
        
        for i in range(num_samples):
            if (i + 1) % 5 == 0 or i == 0:
                print(f"  Sample {i+1}/{num_samples}")
            
            # Create synthetic brain-like image
            img = np.random.randn(*image_size).astype(np.float32) * 0.3
            
            # Add circular "brain" region
            center = (image_size[0] // 2, image_size[1] // 2)
            y, x = np.ogrid[:image_size[0], :image_size[1]]
            brain_mask = ((x - center[1])**2 + (y - center[0])**2) < (min(image_size) // 2.5)**2
            img[brain_mask] += 1.0
            
            # Add some texture
            noise_scale = np.random.randn(*image_size) * 0.1
            img += noise_scale
            
            # Create synthetic tumor mask
            mask = np.zeros(image_size, dtype=np.float32)
            
            # Add 1-3 random tumor regions
            num_tumors = np.random.randint(1, 4)
            for _ in range(num_tumors):
                # Random position within brain
                tx = np.random.randint(image_size[0]//4, 3*image_size[0]//4)
                ty = np.random.randint(image_size[1]//4, 3*image_size[1]//4)
                tumor_size = np.random.randint(10, 30)
                
                # Create circular tumor
                tumor_mask = ((x - tx)**2 + (y - ty)**2) < tumor_size**2
                mask[tumor_mask & brain_mask] = 1.0
            
            # Save as numpy arrays
            slice_name = f"dummy_patient{i:03d}_slice000"
            np.save(img_dir / f"{slice_name}.npy", img)
            np.save(mask_dir / f"{slice_name}.npy", mask)
    
    # Save dataset statistics
    stats = {
        'num_train_patients': num_train,
        'num_val_patients': num_val,
        'num_train_slices': num_train,
        'num_val_slices': num_val,
        'image_size': list(image_size),
        'note': 'This is dummy/synthetic data for testing purposes',
        'modality': 'synthetic'
    }
    
    stats_file = output_dir / 'dataset_stats.json'
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"\n✓ Dummy data created successfully!")
    print(f"\nDataset Statistics:")
    print(f"  Training samples: {num_train}")
    print(f"  Validation samples: {num_val}")
    print(f"  Image size: {image_size}")
    print(f"\nFiles saved to: {output_dir}")
    print(f"  - {output_dir}/train/images/ ({num_train} files)")
    print(f"  - {output_dir}/train/masks/ ({num_train} files)")
    print(f"  - {output_dir}/val/images/ ({num_val} files)")
    print(f"  - {output_dir}/val/masks/ ({num_val} files)")
    print(f"  - {stats_file}")
    
    return output_dir

if __name__ == "__main__":
    import sys
    # Add parent directory to path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    
    print("\n" + "="*60)
    print("Brain Tumor Segmentation - Dummy Data Generator")
    print("="*60)
    print("\nThis will create synthetic brain MRI data for testing.")
    print("Perfect for trying out the pipeline before using real BraTS data!")
    
    output_dir = create_dummy_data()
    
    print("\n" + "="*60)
    print("Next Steps:")
    print("="*60)
    print("\n1. Verify the data was created:")
    print(f"   ls -lh {output_dir}/train/images/")
    print("\n2. Test loading the data:")
    print("   python test_data_loading.py")
    print("\n3. Explore with Jupyter notebook:")
    print("   jupyter notebook notebooks/phase1_data_pipeline.ipynb")
    print("\n4. Ready for Phase 2:")
    print("   Implement U-Net model and start training!")
    print("\n" + "="*60)