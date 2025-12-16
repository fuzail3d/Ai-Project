"""
Evaluate trained YOLOv8 classification model
"""
import os
import argparse
import yaml
from ultralytics import YOLO


def load_config(config_path='config.yaml'):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def evaluate_model(model_path, data_path, config):
    """
    Evaluate model on validation dataset
    
    Args:
        model_path: Path to trained model weights
        data_path: Path to dataset
        config: Configuration dictionary
    """
    # Load model
    print(f"Loading model from: {model_path}")
    model = YOLO(model_path)
    
    # Validation parameters
    batch_size = config['train']['batch_size']
    imgsz = config['train']['image_size']
    
    # Evaluate on validation set
    print(f"Evaluating on validation dataset: {data_path}/val")
    
    # Run validation
    metrics = model.val(
        data=data_path,
        batch=batch_size,
        imgsz=imgsz,
        split='val'
    )
    
    # Display results
    print("\n" + "="*50)
    print("Evaluation Results")
    print("="*50)
    
    if hasattr(metrics, 'top1'):
        print(f"Top-1 Accuracy: {metrics.top1:.4f} ({metrics.top1*100:.2f}%)")
    if hasattr(metrics, 'top5'):
        print(f"Top-5 Accuracy: {metrics.top5:.4f} ({metrics.top5*100:.2f}%)")
    
    print("="*50)
    
    return metrics


def main():
    """Main evaluation function"""
    parser = argparse.ArgumentParser(description='Evaluate YOLOv8 pneumonia classification model')
    parser.add_argument('--model', type=str, default='runs/classify/pneumonia_detector/weights/best.pt',
                        help='Path to trained model weights')
    parser.add_argument('--data', type=str, default='./data',
                        help='Path to dataset directory')
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='Path to configuration file')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Check if model exists
    if not os.path.exists(args.model):
        print(f"Error: Model file '{args.model}' not found!")
        print("Please train the model first using train.py")
        return
    
    # Check if data path exists
    if not os.path.exists(args.data):
        print(f"Error: Data path '{args.data}' not found!")
        return
    
    # Run evaluation
    evaluate_model(args.model, args.data, config)


if __name__ == '__main__':
    main()
