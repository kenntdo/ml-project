# CECS 456 Project 1: AI-Generated Image Detection

Project for CECS 456 comparing a custom 3-layer CNN (32x32) and a fine-tuned ResNet-18 (64x64) on the CIFAKE dataset. Both models are evaluated on clean test images as well as perturbed images (JPEG compression, Gaussian blur, and Gaussian noise).

## Team
- **Son Nguyen** – Custom 3-layer CNN (`models/model_cnn.py`), two-stage training loop (`main.py`), and plotting/comparison charts (`src/visualize.py`)
- **Kent Do** – ImageNet-pretrained ResNet-18 (`models/model_resnet.py`), data loading and splitting (`src/dataset.py`), image perturbations (`src/perturbations.py`), and evaluation metrics (`src/metrics.py`)

## Dataset
Download Link: [https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images)  

Download the **CIFAKE: Real and AI-Generated Synthetic Images** dataset from Kaggle above and extract the `train` and `test` folders into a `data/` folder in the root directory:

```text
ml-project/
└── data/
    ├── train/
    │   ├── REAL/
    │   └── FAKE/
    └── test/
        ├── REAL/
        └── FAKE/
```

Note: `data/` and `.pt` checkpoint files are ignored in `.gitignore` so they aren't pushed to GitHub.

## Setup
Create a virtual environment and install the dependencies:

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## How to Run
Train and evaluate either model (saves metrics to `results/<model>_metrics.json` and best weights to `results/<model>_best.pt`):

```bash
python main.py --model cnn
python main.py --model resnet
```

Generate the bar charts, confusion matrices, sample prediction grids, and CNN vs. ResNet comparison plots into `results/`:

```bash
python src/visualize.py
```
(You can also run `python -m src.visualize`.)
