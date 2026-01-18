# Quick Start Guide

## Get Running in 5 Minutes

### Step 1: Install Basics (1 min)
```bash
pip install numpy matplotlib pyyaml
```

### Step 2: Generate Data (1 min)
```bash
cd src
python create_dummy_data.py
```

### Step 3: Visualize (1 min)
```bash
python visualize_data.py
```

### Step 4: Check Output
You should see:
- `data/processed/train/images/` - 20 training images
- `data/processed/train/masks/` - 20 tumor masks
- `data/processed/val/` - 5 validation samples
- `outputs/phase1_data_samples.png` - Visualization

## What You Have Now

✅ Working data pipeline  
✅ Synthetic test data  
✅ Visualization tools  
✅ Ready for Phase 2 (U-Net model)

## Next: Phase 2
```bash
# Install PyTorch
pip install torch torchvision

# Install augmentation library
pip install albumentations
```

Then we'll build the U-Net model!