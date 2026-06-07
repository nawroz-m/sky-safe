

# Semantic Drone Dataset – Semantic Segmentation for Sky-Safe

## Dataset Overview

The project uses the **Semantic Drone Dataset**, which is designed for semantic understanding of urban environments to support safer autonomous drone navigation and landing.

The dataset contains:

* **400 aerial images**
* Resolution: **6000 × 4000 pixels (24 MP)**
* Captured from heights between **5 and 30 meters**
* Urban scenes containing roads, vegetation, buildings, vehicles, people, and other objects

The original dataset contains **23 classes**. During inspection, only **20 classes were consistently present and used for training**, while the following classes were excluded:

* bald-tree
* ar-marker
* obstacle

Final classes used:

* unlabeled
* paved-area
* dirt
* grass
* gravel
* water
* rocks
* pool
* vegetation
* roof
* wall
* window
* door
* fence
* fence-pole
* person
* dog
* car
* bicycle
* tree

---

# Dataset Split

The dataset was divided into:

| Dataset    | Images | Percentage |
| ---------- | ------ | ---------- |
| Training   | 280    | 70%        |
| Validation | 80     | 20%        |
| Testing    | 40     | 10%        |
| Total      | 400    | 100%       |

The testing set was kept completely unseen during training and validation to evaluate the model's generalization ability.

---

# Data Preprocessing

## Class Label Conversion

The ground-truth masks were originally stored as grayscale images where each pixel value represented a semantic class.

After analyzing all training masks, only **20 unique class values** were found.

To ensure compatibility with semantic segmentation loss functions such as Cross-Entropy Loss, all class labels were remapped into continuous class indices:

```text
0 → unlabeled
1 → paved-area
2 → dirt
...
19 → tree
```

This guarantees that every pixel belongs to one of the 20 valid classes.

---

## Image Resizing

The original images have a very high resolution of **6000×4000 pixels (24 MP)**.

To reduce computational requirements, all images and masks were resized to:

```text
224 × 224 pixels
```

Benefits:

* Lower GPU memory usage
* Lower RAM consumption
* Faster training and inference
* Larger batch sizes become possible

Trade-off:

* Some fine details are lost
* Small objects and edges become harder to segment accurately

---

## Data Augmentation

To improve generalization and reduce overfitting, several augmentation techniques were applied during training:

* Random Horizontal Flip
* Random Rotation

In addition:

* Images were converted to PyTorch tensors
* Pixel values were normalized to improve training stability and convergence

---

# Data Loading

A batch size of **16** was selected as a balance between:

* Available hardware resources
* Training stability
* Learning efficiency

The DataLoader was configured with:

```python
pin_memory=True
```

to accelerate data transfer between CPU and GPU.

Resulting batches:

| Dataset    | Batches |
| ---------- | ------- |
| Training   | 17      |
| Validation | 5       |
| Testing    | 3       |

---

# Model Architecture

The model is inspired by the **U-Net architecture** and consists of:

### Encoder

* 4 downsampling blocks
* Residual connections within each block to improve gradient flow and reduce vanishing gradient issues

### Bottleneck

* Input channels: 512
* Output channels: 1024

### Decoder

* 4 upsampling blocks
* Skip connections between encoder and decoder layers

### Output Layer

Final convolution layer producing:

```text
20 output channels
```

where each channel corresponds to one semantic class.

---

# Experiment 1

## Configuration

* Optimizer: Adam
* Learning Rate: 0.005
* Loss Function: Cross Entropy Loss
* Epochs: 30

## Results

| Metric              | Score  |
| ------------------- | ------ |
| Training Accuracy   | 63.01% |
| Validation Accuracy | 63.03% |
| Test Accuracy       | 65.19% |

The model achieved moderate segmentation performance and demonstrated reasonable generalization on unseen test data.

---

# Experiment 2

## Configuration

* Optimizer: AdamW
* Learning Rate: 0.001
* Loss Function: Dice Loss + Cross Entropy Loss
* Epochs: 80

## Results

| Metric              | Score |
| ------------------- | ----- |
| Training Accuracy   | 77%   |
| Validation Accuracy | 77%   |
| Test Accuracy       | 74%   |

---

# Performance Analysis

The second experiment significantly improved performance compared to the baseline model.

Key improvements came from:

* AdamW optimizer
* Lower learning rate
* Combination of Dice Loss and Cross-Entropy Loss
* Longer training duration

The Dice Loss component helped the model better learn object boundaries and class regions, while Cross-Entropy Loss improved pixel-level classification.

Overall, the final model achieved:

* **77% training accuracy**
* **77% validation accuracy**
* **74% test accuracy on unseen images**

Despite training on only **400 images** and resizing from **24 MP to 224×224**, the model was able to learn meaningful semantic representations and generalize reasonably well to unseen drone imagery.

 