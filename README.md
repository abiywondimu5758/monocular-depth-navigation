# Monocular Depth Perception

A monocular depth estimation system using deep learning for computer vision research and analysis.

## Overview

This project implements a pipeline for monocular depth estimation using state-of-the-art deep learning models (Intel DPT-Large) to predict depth from single images. It provides comprehensive visualization and analysis tools for depth perception research.

## Project Structure

```
RO/
├── code/           # Core implementation code
├── data/           # Datasets, sample images, videos
├── notebooks/      # Jupyter notebooks for experiments
├── reports/        # Documentation and analysis
├── demo/           # Demo videos and presentations
└── README.md       # This file
```

## Installation

### Prerequisites
- Python 3.8+
- PyTorch
- OpenCV
- Jupyter Notebook

### Setup
```bash
# Clone this repository
git clone <your-repo-url>
cd RO

# Run automated setup
python setup.py

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate
```

## Usage

### Quick Start
1. Add sample images/videos to the `data/` folder
2. Run depth estimation: `python notebooks/phase1_depth_inference.py`

### Core Components

**Depth Estimation (`code/depth_estimator.py`)**
- Uses Intel DPT-Large model for monocular depth prediction
- Supports both image and video processing
- Generates depth maps with color-coded visualizations

## Features

- State-of-the-art depth estimation using Intel DPT-Large
- Comprehensive visualization tools
- Modular architecture for easy extension
- Support for both image and video processing

## License

This project is for educational and research purposes.
