"""
Predict/Classify X-ray images using trained YOLOv8 model
"""
import os
import argparse
import yaml
from ultralytics import YOLO
from pathlib import Path


def load_config(config_path='config.yaml'):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def predict_image(model_path, image_path, config):
    """
    Predict classification for a single image or directory
    
    Args:
        model_path: Path to trained model weights
        image_path: Path to image file or directory
        config: Configuration dictionary
    """
    # Load model
    print(f"Loading model from: {model_path}")
    model = YOLO(model_path)
    
    # Prediction parameters
    conf = config['predict']['confidence']
    save = config['predict']['save_results']
    output_dir = config['predict']['output_dir']
    
    # Run prediction
    print(f"Predicting on: {image_path}")
    results = model.predict(
        source=image_path,
        conf=conf,
        save=save,
        project=output_dir,
        name='predictions'
    )
    
    # Display results
    for i, result in enumerate(results):
        print(f"\n--- Result {i+1} ---")
        if hasattr(result, 'path'):
            print(f"Image: {result.path}")
        
        # Get top prediction
        if hasattr(result, 'probs') and result.probs is not None:
            top1_idx = result.probs.top1
            top1_conf = result.probs.top1conf.item()
            
            # Get class names
            class_names = result.names
            predicted_class = class_names[top1_idx]
            
            print(f"Prediction: {predicted_class}")
            print(f"Confidence: {top1_conf:.4f} ({top1_conf*100:.2f}%)")
            
            # Show top 5 predictions
            if hasattr(result.probs, 'top5'):
                print("\nTop predictions:")
                for idx in result.probs.top5:
                    conf = result.probs.data[idx].item()
                    print(f"  {class_names[idx]}: {conf:.4f} ({conf*100:.2f}%)")
    
    print(f"\nResults saved to: {output_dir}/predictions")
    
    return results


def main():
    """Main prediction function"""
    parser = argparse.ArgumentParser(description='Predict pneumonia from X-ray images')
    parser.add_argument('--model', type=str, default='runs/classify/pneumonia_detector/weights/best.pt',
                        help='Path to trained model weights')
    parser.add_argument('--source', type=str, required=True,
                        help='Path to image file or directory')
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
    
    # Check if source exists
    if not os.path.exists(args.source):
        print(f"Error: Source '{args.source}' not found!")
        return
    
    # Run prediction
    predict_image(args.model, args.source, config)


if __name__ == '__main__':
    main()
