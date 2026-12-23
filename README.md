# Deep Ensemble Approach to Detect Pneumonia with CNN and Vision Transformer with Calibration Enhancement

## Overview

This project classifies chest X-ray images as **Normal** or **Pneumonia** using transfer learning and ensemble learning. It combines three convolutional neural networks (CNNs) with a vision transformer through a trainable stacking layer. An optional calibration module adjusts the final prediction score based on disagreement between the models.

## Architecture

The system follows five stages:

1. **Input preparation:** Resize and normalize chest X-ray images.
2. **Base models:** Generate prediction scores using ResNet-50, DenseNet-121, EfficientNet-B3 and Swin V2 Tiny.
3. **Stacking ensemble:** Combine the four logits using a linear meta-learner.
4. **Optional calibration:** Predict a positive temperature from the variance of the base-model logits and rescale the ensemble logit.
5. **Classification:** Apply a sigmoid and a decision threshold to predict Normal or Pneumonia.

In the ensemble, Swin V2 Tiny receives **256 × 256** inputs, while the CNN inputs are resized to **224 × 224**.

## Models and Training

| Model | Architecture type |
| :--- | :--- |
| DenseNet-121 | Convolutional neural network |
| EfficientNet-B3 | Convolutional neural network |
| ResNet-50 | Convolutional neural network |
| Swin V2 Tiny | Vision transformer |

The individual models use ImageNet-pretrained weights and a two-stage training process: first train the classification head with frozen backbone parameters, then fine-tune selected backbone layers. The notebooks compare training with and without MixUp.

During stacking, base-model parameters are frozen and the linear meta-learner learns how to combine their outputs. The calibration branch is evaluated separately as an ablation experiment.

## Repository Contents

| File / Folder | Description |
| :--- | :--- |
| [Architecture/](Architecture/) | Architecture diagram and explanation PDF |
| [Presentation/](Presentation/) | Project presentation |
| [DenseNet121.ipynb](DenseNet121.ipynb) | DenseNet-121 training and evaluation |
| [EfficientNet-B3.ipynb](EfficientNet-B3.ipynb) | EfficientNet-B3 training and evaluation |
| [ResNet50.ipynb](ResNet50.ipynb) | ResNet-50 training and evaluation |
| [Swin_Transformer_Tiny.ipynb](Swin_Transformer_Tiny.ipynb) | Swin V2 Tiny training and evaluation |
| [EnsembledCalibratedModel.ipynb](EnsembledCalibratedModel.ipynb) | Stacking, calibration and comparison; run this notebook last |

## Dataset

The project uses the [Chest X-Ray Images (Pneumonia) dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia).

The saved notebook runs use **4,434 training images**, **798 validation images** and **624 test images**. The expected directory structure is:

```text
chest_xray/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

Download the dataset separately. Trained model checkpoints are not included in the supplied project files.

## Getting Started

**Tools:** Python, PyTorch, torchvision, NumPy, pandas, scikit-learn, Matplotlib, tqdm and Jupyter. The notebooks also use `tabulate` for printed tables.

1. Install the required libraries in a Python environment and open the notebooks in Jupyter.
2. Update the dataset and output paths to match your computer.
3. Run the four individual-model notebooks and save their trained checkpoints.
4. In `EnsembledCalibratedModel.ipynb`, update `RESNET_PATH`, `DENSENET_PATH`, `EFFNET_PATH` and `SWIN_PATH`.
5. Run the ensemble notebook from top to bottom to train the meta-learner, evaluate calibration and save the resulting models.

The recorded ensemble uses MixUp checkpoints for ResNet-50, DenseNet-121 and Swin V2 Tiny, and a no-MixUp checkpoint for EfficientNet-B3. A CUDA-capable GPU is recommended for training; the notebooks fall back to CPU when CUDA is unavailable.

## Recorded Results

| Configuration | Accuracy | ROC-AUC | Pneumonia F1 | Selected threshold |
| :--- | ---: | ---: | ---: | ---: |
| Stacking ensemble | 94.55% | 0.9796 | 0.9574 | 0.80 |
| Stacking ensemble with calibration | 94.55% | 0.9796 | 0.9574 | 0.81 |

These values come from the saved notebook outputs. Calibration did not change these metrics at the reported precision. The F1 column refers to the **Pneumonia class**.

**Evaluation note:** The current notebooks select thresholds using test labels and reuse validation data for stacking and calibration. The results are exploratory; a stricter evaluation should select thresholds on separate development data and preserve an untouched test set. Improved probability calibration has not been established by these classification metrics alone.

## Supporting Material

- [Architecture explanation](Architecture/Architecture%20Diagram%20Explanation.pdf)
- [Project presentation](Presentation/Pneumonia%20Classification%20Through%20Transfer-Learning%20And%20Ensemble%20Mechanisms.pptx)

---

This project is intended for research and educational use and is not a clinically validated diagnostic system.
