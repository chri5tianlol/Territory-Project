# YOLO Fire Detection Model Training Guide

This document outlines the steps to retrain or fine-tune the fire and smoke detection model used in this project. The system uses the [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) framework.

## Prerequisites

Ensure you have a Python environment with the required dependencies:

```bash
pip install ultralytics torch
```

*Note: For faster training, ensure you have a CUDA-compatible GPU and the appropriate PyTorch version installed.*

## 1. Dataset Preparation

YOLO requires data in a specific directory structure. Your dataset should be split into `train` and `val` sets, with corresponding images and label files.

### Directory Structure

```text
dataset/
├── images/
│   ├── train/
│   │   ├── image1.jpg
│   │   └── image2.jpg
│   └── val/
│       ├── image3.jpg
│       └── image4.jpg
└── labels/
    ├── train/
    │   ├── image1.txt
    │   └── image2.txt
    └── val/
        ├── image3.txt
        └── image4.txt
```

### Label Format
Each `.txt` label file must contain one row per object in the format:
```text
<class_id> <x_center> <y_center> <width> <height>
```
* Coordinates must be normalized between 0 and 1.
* Example classes: `0` for fire, `1` for smoke.

### Data Configuration File (`data.yaml`)
Create a `data.yaml` file to tell YOLO where your data is and what classes it contains:

```yaml
path: ./dataset  # Root directory of the dataset
train: images/train
val: images/val

# Classes
names:
  0: fire
  1: smoke
```

## 2. Training the Model

You can train the model using the Ultralytics CLI or via a Python script. It is recommended to start from a pre-trained YOLOv8 model (e.g., `yolov8n.pt` for Nano, `yolov8s.pt` for Small).

### Option A: Using Python Script

Create a script (e.g., `train.py`):

```python
from ultralytics import YOLO

# Load a pre-trained model (recommended for transfer learning)
model = YOLO('yolov8s.pt') 

# Train the model
results = model.train(
    data='data.yaml',      # Path to your data config file
    epochs=100,            # Number of training epochs
    imgsz=640,             # Image size
    batch=16,              # Batch size
    name='fire_detection'  # Name of the experiment folder
)
```

Run the script:
```bash
python train.py
```

### Option B: Using CLI

```bash
yolo task=detect mode=train data=data.yaml model=yolov8s.pt epochs=100 imgsz=640
```

## 3. Evaluating and Exporting

After training completes, the best weights will be saved in the `runs/detect/fire_detection/weights/` directory.

### Validate the Model
```python
# Validate the trained model
metrics = model.val()
print(metrics.box.map)  # Print Mean Average Precision
```

### Integration
Copy the `best.pt` file generated during training into the root directory of this project. The `FireDetector` class in `detector.py` is configured to automatically load `best.pt` if it is present in the root folder.

```bash
cp runs/detect/fire_detection/weights/best.pt ./best.pt
```

## Troubleshooting
- **GPU Not Used**: Check `torch.cuda.is_available()` in python. If False, reinstall PyTorch with CUDA support.
- **Overfitting**: If validation loss increases while training loss decreases, consider adding data augmentation, reducing epochs, or using a smaller model variant (`yolov8n.pt`).
