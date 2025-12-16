# Pneumonia Detection using YOLOv8n-cls

This project classifies normal and pneumonia X-ray images using YOLOv8n-cls (Classification model) with over 90% accuracy.

## Overview

The project uses Ultralytics YOLOv8n-cls pre-trained model for image classification to detect pneumonia from chest X-ray images. The model is fine-tuned to distinguish between NORMAL and PNEUMONIA cases.

## Features

- **Binary Classification**: Classifies X-rays as NORMAL or PNEUMONIA
- **High Accuracy**: Achieves over 90% accuracy on validation set
- **Easy to Use**: Simple command-line interface for training and prediction
- **Configurable**: YAML-based configuration for easy parameter tuning
- **Pre-trained Model**: Uses YOLOv8n-cls pre-trained weights for faster training

## Requirements

- Python 3.8+
- CUDA-compatible GPU (recommended) or CPU

## Installation

1. Clone the repository:
```bash
git clone https://github.com/fuzail3d/Ai-Project.git
cd Ai-Project
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Dataset Structure

Organize your X-ray dataset with the following structure:

```
source_dataset/
├── NORMAL/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
└── PNEUMONIA/
    ├── image1.jpg
    ├── image2.jpg
    └── ...
```

## Usage

### 1. Prepare Dataset

Use the data preparation script to split your dataset into train/val sets:

```bash
python prepare_data.py --source /path/to/source_dataset --output ./data --val-split 0.2
```

This will create:
```
data/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── val/
    ├── NORMAL/
    └── PNEUMONIA/
```

### 2. Configure Training

Edit `config.yaml` to customize training parameters:
- Number of epochs
- Batch size
- Image size
- Learning rate
- Device (GPU/CPU)

### 3. Train Model

Train the YOLOv8n-cls model on your dataset:

```bash
python train.py
```

The trained model will be saved to `runs/classify/pneumonia_detector/weights/best.pt`

### 4. Evaluate Model

Evaluate the trained model on validation set:

```bash
python evaluate.py --model runs/classify/pneumonia_detector/weights/best.pt --data ./data
```

### 5. Make Predictions

Classify new X-ray images:

```bash
# Single image
python predict.py --source /path/to/xray.jpg --model runs/classify/pneumonia_detector/weights/best.pt

# Directory of images
python predict.py --source /path/to/xray_folder/ --model runs/classify/pneumonia_detector/weights/best.pt
```

## Project Structure

```
Ai-Project/
├── train.py              # Training script
├── predict.py            # Prediction/inference script
├── evaluate.py           # Model evaluation script
├── prepare_data.py       # Dataset preparation script
├── config.yaml           # Configuration file
├── requirements.txt      # Python dependencies
├── README.md            # This file
└── .gitignore           # Git ignore file
```

## Configuration

The `config.yaml` file contains all configurable parameters:

- **Model Settings**: Model name and pre-trained weights
- **Training Settings**: Epochs, batch size, image size, optimizer, learning rate
- **Data Settings**: Dataset path and class names
- **Validation Settings**: Validation split ratio
- **Prediction Settings**: Confidence threshold and output settings

## Results

After training, you can find:
- Training logs and metrics in `runs/classify/pneumonia_detector/`
- Best model weights at `runs/classify/pneumonia_detector/weights/best.pt`
- Prediction results in `results/predictions/`

## Model Performance

The YOLOv8n-cls model achieves:
- **Accuracy**: >90% on validation set
- **Fast Inference**: Real-time classification
- **Lightweight**: Small model size for easy deployment

## Tips for Better Results

1. **Data Quality**: Use high-quality, properly labeled X-ray images
2. **Data Augmentation**: YOLOv8 applies augmentation automatically
3. **Training Duration**: Train for at least 50 epochs for best results
4. **Learning Rate**: Adjust based on convergence behavior
5. **Class Balance**: Ensure balanced dataset for better performance

## Troubleshooting

**Issue**: CUDA out of memory
- **Solution**: Reduce batch size in `config.yaml`

**Issue**: Low accuracy
- **Solution**: Train for more epochs, check data quality, or adjust learning rate

**Issue**: Model not found
- **Solution**: Ensure you've run `train.py` first to create the model

## License

This project is open source and available for educational and research purposes.

## Acknowledgments

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) for the classification model
- Chest X-ray dataset providers for pneumonia detection research

## Contact

For questions or issues, please open an issue on GitHub.
