#!/usr/bin/env python3
"""
Setup script for Monocular Depth Perception
"""

import subprocess
import sys
import os

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"Running: {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"Success: {description} completed")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error: {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False

def check_python_version():
    """Check if Python version is compatible"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("Error: Python 3.8+ is required")
        return False
    print(f"Python {version.major}.{version.minor}.{version.micro} detected")
    return True

def main():
    print("Setting up Monocular Depth Perception Project")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Create virtual environment
    if not os.path.exists("venv"):
        if not run_command("python -m venv venv", "Creating virtual environment"):
            return False
    else:
        print("Virtual environment already exists")
    
    # Determine activation command based on OS
    if sys.platform == "win32":
        activate_cmd = "venv\\Scripts\\activate"
        pip_cmd = "venv\\Scripts\\pip"
    else:
        activate_cmd = "source venv/bin/activate"
        pip_cmd = "venv/bin/pip"
    
    # Install dependencies
    print(f"\nInstalling dependencies...")
    
    # Upgrade pip first
    if not run_command(f"{pip_cmd} install --upgrade pip", "Upgrading pip"):
        return False
    
    # Install PyTorch (CPU version for compatibility)
    if not run_command(f"{pip_cmd} install torch torchvision --index-url https://download.pytorch.org/whl/cpu", "Installing PyTorch"):
        return False
    
    # Install other dependencies
    dependencies = [
        "opencv-python",
        "jupyter",
        "matplotlib",
        "numpy",
        "Pillow",
        "scikit-image",
        "timm",
        "transformers"
    ]
    
    for dep in dependencies:
        if not run_command(f"{pip_cmd} install {dep}", f"Installing {dep}"):
            return False
    
    # Create sample data placeholder
    if not os.path.exists("data/sample_placeholder.txt"):
        with open("data/sample_placeholder.txt", "w") as f:
            f.write("Add your sample images and videos here.\n")
            f.write("Supported formats: .jpg, .png, .mp4, .avi\n")
            f.write("You can download sample data from NYU Depth Dataset or record your own.\n")
    
    print("\nSetup Complete!")
    print("=" * 30)
    print("Virtual environment created")
    print("Dependencies installed")
    print("Project structure ready")
    
    print("\nNext Steps:")
    print("1. Activate virtual environment:")
    if sys.platform == "win32":
        print("   venv\\Scripts\\activate")
    else:
        print("   source venv/bin/activate")
    
    print("2. Add sample images/videos to data/ folder")
    print("3. Run depth estimation: python notebooks/depth_inference.py")
    
    print("\nReady to start depth estimation analysis!")
    return True

if __name__ == "__main__":
    success = main()
    if not success:
        sys.exit(1)
