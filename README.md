# Sky-Safe

Semantic segmentation system for identifying safe drone landing zones from aerial imagery.

Built with PyTorch using a U-Net-inspired architecture with residual encoder blocks and trained on the Semantic Drone Dataset.

## Dataset

* 400 aerial images (6000×4000 px)
* 20 semantic classes
* Train / Validation / Test split: 70% / 20% / 10%

## Preprocessing

* Class remapping to continuous labels (0–19)
* Image resizing: 6000×4000 → 224×224
* Data augmentation:

  * Random Horizontal Flip
  * Random Rotation
* Tensor conversion and normalization

## Model

* Architecture: U-Net with residual encoder blocks
* Input: RGB images (224×224)
* Output: 20-class segmentation mask
* Loss: Dice Loss + Cross-Entropy Loss
* Optimizer: AdamW

## Results

| Metric              | Score |
| ------------------- | ----- |
| Training Accuracy   | 77%   |
| Validation Accuracy | 77%   |
| Test Accuracy       | 74%   |

## Setup

```bash
pip install -r requirements.txt
```

## Training

See the notebooks directory for training experiments and model development.

## Inference

Run the Streamlit dashboard to upload aerial images and generate segmentation masks for landing-zone analysis.
