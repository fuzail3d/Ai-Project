"""
Prepare and organize dataset for YOLOv8 classification
This script helps organize X-ray images into the required directory structure
"""
import os
import shutil
import argparse
from pathlib import Path
from sklearn.model_selection import train_test_split


def prepare_dataset(source_dir, output_dir, val_split=0.2):
    """
    Organize dataset into train/val structure for YOLOv8 classification
    
    Expected source structure:
        source_dir/
            ├── NORMAL/
            │   ├── image1.jpg
            │   ├── image2.jpg
            │   └── ...
            └── PNEUMONIA/
                ├── image1.jpg
                ├── image2.jpg
                └── ...
    
    Output structure:
        output_dir/
            ├── train/
            │   ├── NORMAL/
            │   └── PNEUMONIA/
            └── val/
                ├── NORMAL/
                └── PNEUMONIA/
    
    Args:
        source_dir: Path to source dataset
        output_dir: Path to output directory
        val_split: Validation split ratio (default: 0.2)
    """
    source_path = Path(source_dir)
    output_path = Path(output_dir)
    
    # Check if source directory exists
    if not source_path.exists():
        print(f"Error: Source directory '{source_dir}' not found!")
        return
    
    # Create output directories
    train_dir = output_path / 'train'
    val_dir = output_path / 'val'
    
    # Get class directories
    class_dirs = [d for d in source_path.iterdir() if d.is_dir()]
    
    if not class_dirs:
        print(f"Error: No class directories found in '{source_dir}'")
        return
    
    print(f"Found {len(class_dirs)} classes:")
    for class_dir in class_dirs:
        print(f"  - {class_dir.name}")
    
    # Process each class
    for class_dir in class_dirs:
        class_name = class_dir.name
        print(f"\nProcessing class: {class_name}")
        
        # Get all images
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
            image_files.extend(list(class_dir.glob(ext)))
        
        print(f"  Found {len(image_files)} images")
        
        if len(image_files) == 0:
            print(f"  Warning: No images found in {class_dir}")
            continue
        
        # Split into train and val
        train_files, val_files = train_test_split(
            image_files, 
            test_size=val_split, 
            random_state=42
        )
        
        print(f"  Train: {len(train_files)} images")
        print(f"  Val: {len(val_files)} images")
        
        # Create class directories
        train_class_dir = train_dir / class_name
        val_class_dir = val_dir / class_name
        train_class_dir.mkdir(parents=True, exist_ok=True)
        val_class_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy files
        print(f"  Copying train images...")
        for img_file in train_files:
            dst = train_class_dir / img_file.name
            shutil.copy2(img_file, dst)
        
        print(f"  Copying val images...")
        for img_file in val_files:
            dst = val_class_dir / img_file.name
            shutil.copy2(img_file, dst)
    
    print(f"\nDataset preparation completed!")
    print(f"Output directory: {output_dir}")
    print("\nDirectory structure:")
    print(f"{output_dir}/")
    print(f"  ├── train/")
    for class_dir in class_dirs:
        print(f"  │   ├── {class_dir.name}/")
    print(f"  └── val/")
    for class_dir in class_dirs:
        print(f"      ├── {class_dir.name}/")


def main():
    """Main data preparation function"""
    parser = argparse.ArgumentParser(description='Prepare dataset for YOLOv8 classification')
    parser.add_argument('--source', type=str, required=True,
                        help='Path to source dataset with class subdirectories')
    parser.add_argument('--output', type=str, default='./data',
                        help='Path to output directory (default: ./data)')
    parser.add_argument('--val-split', type=float, default=0.2,
                        help='Validation split ratio (default: 0.2)')
    
    args = parser.parse_args()
    
    prepare_dataset(args.source, args.output, args.val_split)


if __name__ == '__main__':
    main()
