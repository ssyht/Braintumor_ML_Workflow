# Brain Tumor Segmentation with 2D U-Net

A deep learning project for automated brain tumor segmentation using 2D U-Net on BraTS dataset.

## 🎯 Project Overview

This project implements a complete pipeline for brain tumor segmentation from MRI scans.

**Current Status**: Phase 1 Complete ✓ (Data Pipeline)

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install numpy matplotlib pyyaml
pip install torch torchvision  # For Phase 2
pip install albumentations  # For data augmentation (optional)
```

### 2. Create Test Data
```bash
cd src
python create_dummy_data.py
```

### 3. Visualize Data
```bash
python visualize_data.py
```

## 📁 Project Structure
```
brain_tumor_segmentation/
├── data/
│   ├── raw/              # Original BraTS data (download separately)
│   └── processed/        # Preprocessed 2D slices
├── src/
│   ├── create_dummy_data.py  # Generate synthetic test data
│   ├── visualize_data.py     # Visualize samples
│   ├── data_utils.py         # Data processing utilities
│   └── dataset.py            # PyTorch dataset class
├── outputs/              # Visualizations
├── models/               # Saved models (Phase 2)
├── config.yaml           # Configuration
└── requirements.txt      # Dependencies
```

## 📊 Dataset

**Using Dummy Data (Default)**
- 20 training samples
- 5 validation samples
- Synthetic brain-like images with tumors
- Perfect for testing the pipeline

**Using Real BraTS Data**
1. Download from: https://www.synapse.org/#!Synapse:syn25829067
2. Extract to `data/raw/`
3. Run preprocessing script

## ⚙️ Configuration

Edit `config.yaml` to customize:
- Image size
- Batch size
- Learning rate
- MRI modality
- Data augmentation parameters

## 🔬 Technical Details

- **Input**: 3D MRI volumes → 2D slices (240×240)
- **Normalization**: Percentile-based
- **Augmentation**: Rotation, flip, zoom, noise
- **Storage**: Efficient numpy arrays

## 📈 Next Steps - Phase 2

- [ ] Implement 2D U-Net architecture
- [ ] Create training loop with Dice loss
- [ ] Add evaluation metrics
- [ ] Model checkpointing

## 🤝 Contributing

This is a learning project for building ML portfolio experience.

## 📝 License

MIT License - Free for learning and research.

## 🙏 Acknowledgments

- BraTS Challenge organizers
- PyTorch team
- Medical imaging community