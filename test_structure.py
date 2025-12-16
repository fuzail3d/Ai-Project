"""
Test script to validate project structure and configuration
This script checks that all necessary files exist and are properly configured
"""
import os
import ast
import yaml


def test_file_exists(filepath, description):
    """Test if a file exists"""
    exists = os.path.exists(filepath)
    status = "✓" if exists else "✗"
    print(f"{status} {description}: {filepath}")
    return exists


def test_python_syntax(filepath):
    """Test if Python file has valid syntax"""
    try:
        with open(filepath, 'r') as f:
            ast.parse(f.read())
        print(f"  ✓ Valid Python syntax")
        return True
    except Exception as e:
        print(f"  ✗ Syntax error: {e}")
        return False


def test_yaml_syntax(filepath):
    """Test if YAML file is valid"""
    try:
        with open(filepath, 'r') as f:
            yaml.safe_load(f)
        print(f"  ✓ Valid YAML syntax")
        return True
    except Exception as e:
        print(f"  ✗ YAML error: {e}")
        return False


def test_requirements():
    """Test requirements.txt content"""
    required_packages = [
        'ultralytics',
        'opencv-python',
        'numpy',
        'Pillow',
        'matplotlib',
        'pandas',
        'PyYAML',
        'scikit-learn'
    ]
    
    with open('requirements.txt', 'r') as f:
        content = f.read()
    
    all_found = True
    for package in required_packages:
        if package in content:
            print(f"  ✓ {package} found")
        else:
            print(f"  ✗ {package} missing")
            all_found = False
    
    return all_found


def test_config_structure():
    """Test configuration file structure"""
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    required_sections = ['model', 'train', 'data', 'val', 'predict']
    all_found = True
    
    for section in required_sections:
        if section in config:
            print(f"  ✓ Section '{section}' found")
        else:
            print(f"  ✗ Section '{section}' missing")
            all_found = False
    
    return all_found


def test_gitignore():
    """Test .gitignore contains necessary patterns"""
    with open('.gitignore', 'r') as f:
        content = f.read()
    
    patterns = ['__pycache__', '*.pt', 'data/', 'runs/', 'results/']
    all_found = True
    
    for pattern in patterns:
        if pattern in content:
            print(f"  ✓ Pattern '{pattern}' found")
        else:
            print(f"  ✗ Pattern '{pattern}' missing")
            all_found = False
    
    return all_found


def main():
    """Run all tests"""
    print("="*60)
    print("YOLOv8 Pneumonia Classification - Project Structure Test")
    print("="*60)
    
    all_passed = True
    
    # Test core files
    print("\n1. Testing Core Files")
    print("-" * 60)
    all_passed &= test_file_exists('README.md', 'Documentation')
    all_passed &= test_file_exists('requirements.txt', 'Dependencies')
    all_passed &= test_file_exists('config.yaml', 'Configuration')
    all_passed &= test_file_exists('.gitignore', 'Git ignore')
    
    # Test Python scripts
    print("\n2. Testing Python Scripts")
    print("-" * 60)
    scripts = [
        ('train.py', 'Training script'),
        ('predict.py', 'Prediction script'),
        ('evaluate.py', 'Evaluation script'),
        ('prepare_data.py', 'Data preparation script'),
        ('example_workflow.py', 'Example workflow')
    ]
    
    for script, description in scripts:
        exists = test_file_exists(script, description)
        if exists:
            all_passed &= test_python_syntax(script)
    
    # Test configuration
    print("\n3. Testing Configuration")
    print("-" * 60)
    print("config.yaml structure:")
    all_passed &= test_yaml_syntax('config.yaml')
    all_passed &= test_config_structure()
    
    # Test requirements
    print("\n4. Testing Requirements")
    print("-" * 60)
    print("Required packages:")
    all_passed &= test_requirements()
    
    # Test gitignore
    print("\n5. Testing .gitignore")
    print("-" * 60)
    print("Required patterns:")
    all_passed &= test_gitignore()
    
    # Summary
    print("\n" + "="*60)
    if all_passed:
        print("✓ ALL TESTS PASSED!")
        print("The project structure is complete and ready to use.")
    else:
        print("✗ SOME TESTS FAILED")
        print("Please review the errors above.")
    print("="*60)
    
    return all_passed


if __name__ == '__main__':
    success = main()
    exit(0 if success else 1)
