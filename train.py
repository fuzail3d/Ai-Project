"""
Train YOLOv8 Classification Model for Pneumonia Detection
"""
import os
import yaml
from ultralytics import YOLO


def load_config(config_path='config.yaml'):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def train_model(config):
    """
    Train YOLOv8 classification model
    
    Args:
        config: Configuration dictionary
    """
    # Load model
    model_name = config['model']['name']
    print(f"Loading model: {model_name}")
    model = YOLO(model_name)
    
    # Training parameters
    data_path = config['data']['path']
    epochs = config['train']['epochs']
    batch_size = config['train']['batch_size']
    imgsz = config['train']['image_size']
    device = config['train']['device']
    patience = config['train']['patience']
    optimizer = config['train']['optimizer']
    lr0 = config['train']['lr0']
    workers = config['train']['workers']
    
    # Train the model
    print(f"Starting training for {epochs} epochs...")
    print(f"Dataset path: {data_path}")
    
    results = model.train(
        data=data_path,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch_size,
        device=device,
        patience=patience,
        optimizer=optimizer,
        lr0=lr0,
        workers=workers,
        project='runs/classify',
        name='pneumonia_detector'
    )
    
    print("Training completed!")
    print(f"Best model saved at: runs/classify/pneumonia_detector/weights/best.pt")
    
    return results


def main():
    """Main training function"""
    # Load configuration
    config = load_config()
    
    # Check if data path exists
    data_path = config['data']['path']
    if not os.path.exists(data_path):
        print(f"Warning: Data path '{data_path}' does not exist!")
        print("Please organize your dataset with the following structure:")
        print(f"{data_path}/")
        print("  ├── train/")
        print("  │   ├── NORMAL/")
        print("  │   └── PNEUMONIA/")
        print("  └── val/")
        print("      ├── NORMAL/")
        print("      └── PNEUMONIA/")
        return
    
    # Train model
    train_model(config)


if __name__ == '__main__':
    main()
