# SteelDS

## A High-Resolution Video Dataset of E40 Steel Scrap for Object Detection and Instance Segmentation

SteelDS is a high-resolution industrial recycling dataset designed for computer vision research on shredded E40 steel scrap and copper separation.

The dataset supports multiple downstream tasks including:

- Instance Segmentation
- Object Detection
- Multi-Object Tracking
- Temporal Analysis
- Material Classification
- Self-Supervised Learning

The dataset was recorded under controlled industrial-style conveyor conditions at the Digital Waste Research Lab, Technical University of Leoben.

---

# Dataset Overview

**Domain**  
Industrial Metal Recycling / Computer Vision

**Primary Tasks**
- Instance Segmentation
- Object Detection
- Object Tracking
- Material Classification

**Material Focus**
- Shredded E40-grade steel scrap
- Copper scrap

**License**
- CC BY 4.0

---

# Dataset Subsets

SteelDS is partitioned into five complexity subsets.

## a1
- Labeled
- Intended for supervised training and evaluation

## a2
- Labeled
- Intended for supervised training and evaluation

## a3
- Labeled
- Intended for supervised training and evaluation

## a4
- Unlabeled
- Intended for self-supervised learning and tracking research

## a5
- Unlabeled
- Intended for self-supervised learning and tracking research

---

# Data Acquisition Setup

The recordings were acquired using an industrial-style conveyor-belt setup designed to replicate automated recycling inspection systems.

## Conveyor Configuration

- Conveyor belt width: 1.0 m
- Operating speed: 0.4–0.5 m/s
- Material flow: continuous transport
- Camera perspective: orthogonal nadir view

## Camera Configuration

- Camera model: GoPro Hero 11
- Mounting height: 0.5 m above belt center
- Recording resolution: 3680 × 2160
- Frame rate: 100 fps
- Shutter speed: 1/100 s
- In-camera sharpening enabled
- Motion blur reduction via fixed high-speed exposure

---

# Dataset Modalities

SteelDS consists of three synchronized data layers:

1. Raw video sequences
2. Extracted image frames
3. Instance segmentation annotations

---

## 1. Raw Video Sequences

- Format: `.mp4`
- Resolution: `3680 × 2160`
- Video standard: 4K Ultra HD
- Temporal resolution: `100 fps`
- Viewpoint: orthogonal nadir perspective


The raw videos preserve the original acquisition stream without spatial downscaling or secondary recompression.

---

## 2. Extracted Image Frames

- Format: `.jpg`
- Resolution: `3680 × 2160`
- Sampling rate: `20 fps`
- Extraction tool: `ffmpeg`

### Frame Extraction Procedure

Frames were extracted directly from the original 100 fps recordings and temporally downsampled to 20 fps to reduce redundant neighboring samples while preserving spatial fidelity.

The extraction process applied:

- no resizing
- no interpolation
- no recompression
- no denoising
- no color-space conversion

This preserves fine-grained surface textures and object-edge detail.

---

## 3. Instance Segmentation Annotations

### Annotation Format

Annotations are stored as plain-text `.txt` files following the PyTorch YOLO segmentation specification.

Each annotation file corresponds directly to one image frame using identical filenames.

Example:

```text
a1_train1_00000.png
a1_train1_00000.txt
```

---

### Polygon Syntax

Each line inside a label file represents one object instance.

```text
<class-index> <x1> <y1> <x2> <y2> ... <xn> <yn>
```

### Structure Description

- `<class-index>`  
  Integer class identifier

- `<xᵢ>, <yᵢ>`  
  Normalized polygon vertex coordinates

- `n`  
  Variable polygon length depending on object complexity

---

# Class Mapping

```text
0 → Background
1 → Steel
2 → Copper
```

---

# Coordinate Normalization

Polygon vertices are normalized into the interval:

```text
[0.0, 1.0]
```

Normalization is performed relative to image dimensions:

- `x` coordinates normalized by image width
- `y` coordinates normalized by image height

Bounding boxes can be reconstructed from polygon extrema:

```text
xmin = min(xᵢ)
ymin = min(yᵢ)
xmax = max(xᵢ)
ymax = max(yᵢ)
```

---

# Directory Structure

```text
SteelDS/
├── a1/
│   ├── train/
│   │   ├── images/
│   │   │   └── a1_train1_00000.png
│   │   ├── labels/
│   │   │   └── a1_train1_00000.txt
│   │   └── videos/
│   │       └── a1_train_1.mp4
│   │
│   ├── val/
│   │   ├── images/
│   │   ├── labels/
│   │   └── videos/
│   │
│   └── test/
│       ├── images/
│       ├── labels/
│       └── videos/
│
├── a2/
│   └── [...]
│
├── a3/
│   └── [...]
│
├── a4/
│   └── [...]
│
└── a5/
    └── [...]
```

---

# Recommended Applications

SteelDS is suitable for research in:

- Industrial object detection
- Instance segmentation
- Conveyor-belt tracking
- Multi-object tracking
- Temporal consistency learning
- Self-supervised learning
- Material classification
- Recycling automation systems
- Fine-grained texture analysis

---

# License

This dataset is released under the Creative Commons Attribution 4.0 International (CC BY 4.0) license.
