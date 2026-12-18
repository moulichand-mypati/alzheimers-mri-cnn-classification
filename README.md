# Alzheimer's MRI Classification — CNN Depth Study

Classifying Alzheimer's disease stage from MRI scans with Convolutional Neural
Networks, comparing architectures of increasing depth (3–11 layers) on 12,000 scans.

**Best result: 88.25% validation accuracy with the 7-layer CNN.**

![Validation accuracy by CNN depth](results.svg)

## Problem

Multi-class image classification: assign each brain MRI scan to one of four
dementia stages — NonDemented, VeryMildDemented, MildDemented, ModerateDemented —
to see how CNN depth affects classification performance.

## Data

[Augmented Alzheimer MRI Dataset](https://www.kaggle.com/datasets/uraninjo/augmented-alzheimer-mri-dataset)
on Kaggle, organised into the four stage classes above. The images were
pre-augmented by the dataset author (rotation, flipping, scaling and colour
changes), not augmented in the notebook.
3,000 images per class were sampled at random for a balanced 12,000-image dataset.

**Why not all ~40,000 images?** The full dataset is class-imbalanced (e.g.
NonDemented has far more images than ModerateDemented), so training on all of it
as-is would bias the CNN towards the majority classes and could look accurate
overall while performing poorly on rarer stages. Randomly sampling 3,000 images
per class gives a balanced dataset, avoids ordering bias in the original
folders, and makes the CNN-depth comparison fair — accuracy differences reflect
the architecture, not class imbalance. It also keeps training time manageable
across five CNN depths at 50 epochs each.
Images are resized to 75×75 pixels, normalised to [0, 1] and split
80% training / 20% testing.

## Approach

A series of CNN architectures of progressively increasing depth, from an initial
3-convolutional-block model to deeper variants. Each model combines:

- Convolutional layers for feature extraction
- MaxPooling for dimensionality reduction
- BatchNormalisation to stabilise training
- Dropout to reduce overfitting
- Fully connected layers for the 4-class output

Trained for 50 epochs with categorical cross-entropy loss and the Adam optimiser
(TensorFlow / Keras), with scikit-image for image handling and
matplotlib/seaborn for training-history plots.

## Results

| CNN depth | Validation accuracy |
|---|---:|
| 3 layers | 25.17% |
| 5 layers | 28.17% |
| **7 layers** | **88.25%** |
| 9 layers | 37.33% |
| 11 layers | 32.54% |

Depth helped up to a point: the 7-layer model was clearly best and predicted all
four classes, while shallower models underfit/overfit and deeper models became
unstable between epochs with sharply lower accuracy. Training/validation curves
for each architecture are plotted in `code.ipynb`. Full write-up: MSc Data Science
final project report, University of Hertfordshire (2025).

## How to run

Clone the repo, install the dependencies and run `code.ipynb`:

```bash
pip install tensorflow keras scikit-image matplotlib seaborn
```

Download the dataset from
[Kaggle](https://www.kaggle.com/datasets/uraninjo/augmented-alzheimer-mri-dataset)
and point the notebook at the extracted folder.
