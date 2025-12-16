"""
Example workflow demonstrating the complete pipeline
for pneumonia detection using YOLOv8n-cls
"""
import os
from pathlib import Path


def print_step(step_number, description):
    """Print formatted step information"""
    print("\n" + "="*60)
    print(f"Step {step_number}: {description}")
    print("="*60)


def example_workflow():
    """
    Demonstrates the complete workflow for pneumonia detection
    """
    print("\n" + "#"*60)
    print("# YOLOv8 Pneumonia Detection - Example Workflow")
    print("#"*60)
    
    # Step 1: Dataset Preparation
    print_step(1, "Prepare Dataset")
    print("""
Organize your X-ray images in the following structure:

source_dataset/
├── NORMAL/
│   ├── normal_001.jpg
│   ├── normal_002.jpg
│   └── ...
└── PNEUMONIA/
    ├── pneumonia_001.jpg
    ├── pneumonia_002.jpg
    └── ...

Then run:
    python prepare_data.py --source /path/to/source_dataset --output ./data
    """)
    
    # Step 2: Configuration
    print_step(2, "Configure Training (Optional)")
    print("""
Edit config.yaml to customize:
- Training epochs (default: 50)
- Batch size (default: 16)
- Image size (default: 224)
- Learning rate (default: 0.001)
- Device (default: 0 for GPU)
    """)
    
    # Step 3: Training
    print_step(3, "Train the Model")
    print("""
Train YOLOv8n-cls on your dataset:
    python train.py

This will:
- Download YOLOv8n-cls pre-trained weights
- Fine-tune on your pneumonia dataset
- Save best model to runs/classify/pneumonia_detector/weights/best.pt
- Save training logs and metrics
    """)
    
    # Step 4: Evaluation
    print_step(4, "Evaluate the Model")
    print("""
Evaluate model performance:
    python evaluate.py --model runs/classify/pneumonia_detector/weights/best.pt

This will show:
- Top-1 Accuracy
- Top-5 Accuracy
- Other classification metrics
    """)
    
    # Step 5: Prediction
    print_step(5, "Make Predictions")
    print("""
Classify new X-ray images:

Single image:
    python predict.py --source /path/to/xray.jpg --model runs/classify/pneumonia_detector/weights/best.pt

Multiple images:
    python predict.py --source /path/to/xray_folder/ --model runs/classify/pneumonia_detector/weights/best.pt

Results will be saved to ./results/predictions/
    """)
    
    # Additional Information
    print("\n" + "#"*60)
    print("# Additional Information")
    print("#"*60)
    print("""
Expected Performance:
- Accuracy: >90% on validation set
- Inference Speed: Real-time classification
- Model Size: ~6MB (YOLOv8n-cls)

Minimum Requirements:
- Python 3.8+
- 4GB RAM (8GB+ recommended)
- NVIDIA GPU with CUDA (recommended) or CPU

For more details, see README.md
    """)
    
    print("\n" + "#"*60)
    print("# Ready to start!")
    print("#"*60 + "\n")


if __name__ == '__main__':
    example_workflow()
