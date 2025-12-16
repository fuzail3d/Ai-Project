# Quick Start Guide

Get started with pneumonia detection in 5 minutes!

## Prerequisites

- Python 3.8 or higher
- pip package manager
- (Optional) NVIDIA GPU with CUDA for faster training

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

This will install:
- ultralytics (YOLOv8)
- opencv-python
- numpy, pandas, matplotlib
- scikit-learn
- PyYAML

## Step 2: Prepare Your Dataset

Organize your X-ray images:

```
my_xray_dataset/
├── NORMAL/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
└── PNEUMONIA/
    ├── image1.jpg
    ├── image2.jpg
    └── ...
```

Then run:

```bash
python prepare_data.py --source /path/to/my_xray_dataset --output ./data
```

This creates the train/val split automatically.

## Step 3: Train the Model

```bash
python train.py
```

Training parameters are configured in `config.yaml`. Default settings:
- Epochs: 50
- Batch size: 16
- Image size: 224x224
- Device: GPU (if available)

The model will be saved to: `runs/classify/pneumonia_detector/weights/best.pt`

## Step 4: Make Predictions

Classify a single X-ray:

```bash
python predict.py --source /path/to/xray_image.jpg --model runs/classify/pneumonia_detector/weights/best.pt
```

Classify multiple images:

```bash
python predict.py --source /path/to/xray_folder/ --model runs/classify/pneumonia_detector/weights/best.pt
```

Results are saved to: `results/predictions/`

## Step 5: Evaluate Performance

```bash
python evaluate.py --model runs/classify/pneumonia_detector/weights/best.pt --data ./data
```

This shows accuracy metrics on the validation set.

## Example Output

When you run a prediction, you'll see:

```
--- Result 1 ---
Image: xray_sample.jpg
Prediction: PNEUMONIA
Confidence: 0.9523 (95.23%)

Top predictions:
  PNEUMONIA: 0.9523 (95.23%)
  NORMAL: 0.0477 (4.77%)
```

## Customization

Edit `config.yaml` to customize:
- Training epochs
- Batch size
- Learning rate
- Image size
- Device (GPU/CPU)

## Troubleshooting

**Problem**: CUDA out of memory  
**Solution**: Reduce `batch_size` in `config.yaml`

**Problem**: Low accuracy  
**Solution**: Train longer, check data quality, balance classes

**Problem**: Slow training  
**Solution**: Use GPU, increase batch size

## Need Help?

- Run `python example_workflow.py` to see the complete workflow
- Check `README.md` for detailed documentation
- Run `python test_structure.py` to verify installation

## Expected Performance

- **Training Time**: 10-30 minutes (depending on dataset size and hardware)
- **Accuracy**: >90% on validation set
- **Inference Speed**: Real-time (< 100ms per image on GPU)
- **Model Size**: ~6MB

Happy detecting! 🔬
