# YOLOv8 Cable & Tower Detection and Segmentation

This repository contains a deep learning model for the recognition and segmentation of cables and transmission towers based on a subset of the TTPLA dataset (Transmission Towers and Power Lines Dataset).

## Project Overview
The project's main objective is to provide a semi-automatic maintenance tool for network infrastructures by building an effective instance segmentation model. We evaluated several architectures (Detectron2 Mask R-CNN, MaskDINO, YOLOv8) and eventually leveraged **YOLOv8** (specifically `yolov8s-seg.pt`) due to its Anchor-Free architecture, C2f blocks, and high accuracy.

### Key Features
- **Dataset**: A TTPLA subset comprising 4 categories, 842 training images, and 400 test images (700x700 resolution).
- **Data Augmentation**: Preprocessing and augmentation were performed via the Roboflow GUI, expanding the dataset to 1242 images. Transformations include resizing, horizontal/vertical flips, rotations (±15°), brightness (±19°), and blur (up to 1.4px). Mosaic data augmentation was active during training.
- **Model**: YOLOv8 Segmentation (`yolov8s-seg`).
- **Data Parsing**: Automated conversion from COCO to YOLO formats for bounding boxes and segmentation, alongside a custom script for reverse evaluation.
- **Training**: The model was trained for 475 epochs. Hyperparameters included `close_mosaic=50`, `copy-paste=0.5` (handles occlusion/overfitting), and `batch=-1` (auto-batching).
- **Evaluation**: Predictions were converted into the standard COCO format and evaluated using `pycocotools`.

## Results & Metrics
Our model was evaluated against baselines and demonstrated significant improvements.

| Metric | Baseline 2 | YOLOv8 BBOX (cable-only) | YOLOv8 SEGM (cable-only) |
|---|---|---|---|
| **BBOX AP@50** | 0.819 | **0.727** | - |
| **SEGM AP@50** | 0.469 | - | **0.081** |

## Repository Structure
- `CV_Project_YOLOv8_Zicarelli_Le_Pera.ipynb`: The primary Jupyter Notebook containing the entire pipeline—from environment setup and model training to inference, custom COCO format conversion, and final evaluation.
- `CV Project Presentation - Zicarelli Le Pera.pptx`: The presentation detailing the project motivations, evaluated models, and visual considerations.
- `predictions.json`: The inference results generated on the test set.
- `ultimo475.pt`: The exported YOLOv8 model weights (dump file) after 475 epochs of training.

## Authors
- **Mattia Zicarelli**
- **Jacopo Alfonso Le Pera**
