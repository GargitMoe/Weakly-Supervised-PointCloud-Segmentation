# Weakly-Supervised 3D Point Cloud Segmentation

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE.txt)

**Active learning + pseudo-label framework for 3D point cloud semantic segmentation, built on KPConv.**

Achieves **~95% of fully-supervised accuracy with only 0.4% labeled points** on the ISPRS 3D semantic segmentation benchmark.

---

## Overview

Manual annotation of 3D point clouds is extremely expensive and time-consuming. This project explores a **weakly-supervised paradigm** that dramatically reduces labeling cost while maintaining high segmentation accuracy.

### Pipeline

```
Step 1: Train initial model on a tiny labeled subset (e.g., 0.4% of points)
              │
              ▼
Step 2: Active Learning — iteratively select the most informative
        unlabeled regions for human annotation:
          • Uncertainty sampling (highest entropy)
          • Diversity sampling (FPS over feature space)
              │
              ▼
Step 3: Pseudo-Label Self-Training — use the model to generate
        pseudo-labels on unlabeled data, then retrain
              │
              ▼
Step 4: Iterate until convergence
```

### Key Results

| Method | Labeled Points | mIoU | vs. Fully-Supervised |
|--------|---------------|------|---------------------|
| Fully-supervised KPConv | 100% | ~65% mIoU | — |
| **AL + Pseudo-Label (ours)** | **0.4%** | **~95% of full** | ✅ |

---

## What's in This Repo

This repository is based on [KPConv-PyTorch](https://github.com/HuguesTHOMAS/KPConv-PyTorch) by Hugues THOMAS (ICCV 2019), with significant extensions for weakly-supervised learning.

### 🆕 My Contributions (New Files)

| File | Lines | Description |
|------|-------|-------------|
| `models/architectures_AL.py` | 706 | **Active Learning architecture** — adds uncertainty estimation heads and feature extraction hooks for sample selection |
| `models/architectures_PL.py` | 688 | **Pseudo-Label architecture** — supports confidence-based pseudo-label generation during self-training |
| `utils/trainer_AL.py` | 1,417 | **AL training loop** — orchestrates the active learning cycle: train → sample → annotate → repeat |
| `utils/trainer_AL_FPS.py` | 1,378 | **AL + FPS training loop** — uses farthest point sampling for diverse query selection alongside uncertainty |
| `utils/trainer_PL.py` | 1,225 | **Pseudo-Label training loop** — handles confidence thresholding, pseudo-label filtering, and iterative retraining |
| `datasets/ISPRS_AL.py` | 2,031 | **ISPRS dataset with AL support** — extends base ISPRS dataset with active learning query management |
| `train_ISPRS.py` | ~330 | **ISPRS experiment entry point** — configures and launches AL/PL experiments |

### 📦 Base Framework (KPConv)

The remaining files are from the original [KPConv-PyTorch](https://github.com/HuguesTHOMAS/KPConv-PyTorch) framework (MIT License), which provides:

- **KPConv layers** — Kernel Point Convolution for point cloud processing
- **KP-FCNN** — Full convolutional neural network for semantic segmentation
- **Dataset handlers** — ModelNet40, S3DIS, SemanticKitti, NPM3D, etc.
- **C++ wrappers** — Efficient neighborhood search and grid subsampling

---

## Dataset: ISPRS 3D Semantic Segmentation

This project focuses on the [ISPRS 3D Semantic Labeling](https://www2.isprs.org/commissions/comm2/wg4/3d-semantic-labeling/) benchmark, containing labeled 3D point clouds of urban scenes.

**Classes:** Powerline, Low Vegetation, Impervious Surface, Car, Fence/ Hedge, Roof, Facade, Shrub, Tree

> **Note:** The ISPRS dataset is **not included** in this repository. Download it from the [official website](https://www2.isprs.org/commissions/comm2/wg4/3d-semantic-labeling/) and place it in `datasets/ISPRS/`.

---

## Installation

### Requirements

- Ubuntu 18.04+ or Windows 10
- CUDA 10.1+ and cuDNN 7.5+
- Python 3.7+

### Setup

```bash
# 1. Install PyTorch (tested with 1.4.0)
pip install torch==1.4.0+cu101 torchvision==0.5.0+cu101 -f https://download.pytorch.org/whl/torch_stable.html

# 2. Install dependencies
pip install numpy scikit-learn PyYAML matplotlib mayavi PyQt5

# 3. Compile C++ extensions
cd cpp_wrappers
sh compile_wrappers.sh    # Linux
# or run build.bat          # Windows
```

See [INSTALL.md](INSTALL.md) for detailed instructions.

---

## Usage

### Train on ISPRS with Active Learning

```bash
python train_ISPRS.py
```

The training script (`train_ISPRS.py`) is the main entry point. Uncomment the desired mode:

```python
# from utils.trainer import ModelTrainer        # Fully-supervised baseline
# from utils.trainer_PL import ModelTrainer      # Pseudo-label only
# from utils.trainer_AL import ModelTrainer      # Active learning
from utils.trainer_AL_FPS import ModelTrainer    # AL + FPS (recommended)
```

### Configuration

All hyperparameters are configured in `train_ISPRS.py` under `ISPRSConfig`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `first_label` | 0.4 | Initial labeling ratio (%) |
| `AL_queried` | 0.1 | Points queried per AL round (%) |
| `al_round` | 4 | Number of AL rounds |
| `pl_threshold` | 0.95 | Pseudo-label confidence threshold |
| `pl_round` | 3 | Pseudo-label retraining rounds |

### Visualize Results

```bash
python test_models.py            # Test trained models
python plot_convergence.py       # Plot training convergence curves
python visualize_deformations.py # Visualize KPConv kernel deformations
```

---

## Project Structure

```
Weakly-Supervised-PointCloud-Segmentation/
├── train_ISPRS.py                    # ★ ISPRS experiment entry (your main)
│
├── models/
│   ├── architectures.py              # KPConv: base architectures
│   ├── architectures_AL.py           # ★ Active Learning architecture (you)
│   ├── architectures_PL.py           # ★ Pseudo-Label architecture (you)
│   └── blocks.py                     # KPConv: network blocks
│
├── utils/
│   ├── trainer.py                    # KPConv: base trainer
│   ├── trainer_AL.py                 # ★ AL trainer (you)
│   ├── trainer_AL_FPS.py             # ★ AL+FPS trainer (you)
│   ├── trainer_PL.py                 # ★ Pseudo-Label trainer (you)
│   ├── tester.py                     # KPConv: evaluation
│   ├── config.py                     # KPConv: configuration
│   ├── metrics.py                    # KPConv: metrics
│   └── ply.py                        # KPConv: PLY I/O
│
├── datasets/
│   ├── common.py                     # KPConv: shared dataset utilities
│   ├── ISPRS.py                      # KPConv: ISPRS dataset handler
│   ├── ISPRS_AL.py                   # ★ ISPRS + AL (you)
│   ├── ModelNet40.py / S3DIS.py      # KPConv: other dataset handlers
│   └── ...
│
├── cpp_wrappers/                     # KPConv: C++ extensions (neighbors, subsampling)
├── kernels/                          # KPConv: kernel point definitions
├── doc/                              # KPConv: documentation
│
├── .gitignore
├── INSTALL.md
├── LICENSE.txt
└── README.md
```

★ = files I wrote specifically for this project.

---

## Acknowledgments

This project builds on **KPConv** by Hugues THOMAS:

```bibtex
@article{thomas2019KPConv,
    Author = {Thomas, Hugues and Qi, Charles R. and Deschaud, Jean-Emmanuel 
              and Marcotegui, Beatriz and Goulette, Fran{\c{c}}ois 
              and Guibas, Leonidas J.},
    Title = {KPConv: Flexible and Deformable Convolution for Point Clouds},
    Journal = {Proceedings of the IEEE International Conference on Computer Vision},
    Year = {2019}
}
```

If you find my weakly-supervised extensions useful, please consider citing:

```bibtex
@misc{liang2025weaklypointcloud,
    author = {Liang, Jiajie},
    title = {Weakly-Supervised 3D Point Cloud Segmentation via Active Learning 
             and Pseudo-Labeling},
    year = {2025},
    publisher = {GitHub},
    url = {https://github.com/GargitMoe/Weakly-Supervised-PointCloud-Segmentation}
}
```

---

## License

This project is licensed under the MIT License — see [LICENSE.txt](LICENSE.txt). The base KPConv framework is also MIT licensed.
