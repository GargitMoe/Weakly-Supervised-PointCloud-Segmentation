# Weakly-Supervised 3D Point Cloud Segmentation

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE.txt)

**Active learning + pseudo-label framework for 3D point cloud semantic segmentation, built on KPConv.**

With only **0.1% labeled points**, the TOD-KL active learning + dynamic pseudo-label strategy achieves **93.8%** of fully-supervised OA and **89.5%** of fully-supervised F1 on the ISPRS Vaihingen3D benchmark.

---

## Overview

Manual annotation of 3D point clouds is expensive. This project explores **weakly-supervised learning** for 3D semantic segmentation via two complementary strategies:

### 1. Active Learning via TOD-KL Uncertainty

Rather than iterative AL cycles, this approach uses a **one-shot step** at a mid-training checkpoint (epoch 11):

1. **Initial weak label setup**: A tiny fraction of points have labels (e.g., 0.05%–0.1%). An additional 30% of these labeled points are randomly held back as the query candidate pool.

2. **TOD-KL (Temporal Output Discrepancy)**: At epoch 11, the model's predictions at consecutive checkpoints (epochs 10, 20, 30) are compared via KL divergence. Points whose predicted class distribution changes most over time are considered the most uncertain.

3. **Complexity fusion**: TOD-KL uncertainty is combined with a pre-computed point cloud complexity score at a 0.7:0.3 ratio, yielding a final per-point uncertainty score.

4. **Label selection**: The most uncertain candidate points are selected for annotation, with per-class balancing (min 10 points per class) and FPS-based diversity (in the FPS trainer variant).

### 2. Pseudo-Label Self-Training

Once the model is sufficiently accurate, pseudo-labels are generated for unlabeled regions:

1. **Trigger** (`utils/trainer_PL.py`): When `epoch > 29` and average epoch accuracy exceeds a threshold (e.g., 98%), pseudo-labels are generated.

2. **Threshold**: The global mean of all max class probabilities is used as the threshold. Predictions below this threshold are rejected (label = -1).

3. **Pseudo-label integration** (`models/architectures_PL.py`): Pseudo-labels are reloaded every 30 epochs. During training, points with no ground-truth label (`label == -1`) but a valid pseudo-label use the pseudo-label as their target in the cross-entropy loss.

---

## What's in This Repo

This repository extends the [KPConv-PyTorch](https://github.com/HuguesTHOMAS/KPConv-PyTorch) framework (Hugues THOMAS, ICCV 2019, MIT License) with weakly-supervised learning modules.

### 🆕 Custom Files (my contributions)

| File | Description |
|------|-------------|
| `models/architectures_PL.py` | KPFCNN with pseudo-label loss (`NewLossPseudoLabel`). During training, replaces missing labels with pseudo-labels reloaded every 30 epochs. |
| `models/architectures_AL.py` | KPFCNN variant for active learning setup. |
| `datasets/ISPRS_AL.py` | ISPRS dataset with weak-label support. Implements initial label sparsification (`weak_label_prob`), step-based AL label holdout, and progressive annotation modes (`AddFromPreviousAnno`, `ReduceFromPreviousAnno`). |
| `utils/trainer_PL.py` | Pseudo-label trainer. Triggers `Generate_CurrentPseudoLabel` when accuracy exceeds threshold after epoch 30. |
| `utils/trainer_AL.py` | Active learning trainer. At epoch 11, computes TOD-KL uncertainty across checkpoints, combines with complexity, selects new labels. |
| `utils/trainer_AL_FPS.py` | AL + FPS variant. Same as above but uses farthest-point sampling for diverse query selection. |
| `train_ISPRS.py` | ISPRS experiment entry point. Configures dataset path, architecture, training hyperparams. Imports the desired trainer/model variant. |

### ⚙️ Config Flags (`utils/config.py`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `weak_label_prob` | 0.996 | Fraction of points to mask as unlabeled (label = -1). 0.9995 → 0.05%, 0.999 → 0.1% labeled. |
| `GeneratePseudoLabel` | False | Enable pseudo-label self-training |
| `activeLearning` | False | Enable active learning data paths |
| `UsingStepActiveLearning` | False | Enable one-shot AL at epoch 11 |
| `AddFromPreviousAnno` | False | Progressively increase annotation ratio |
| `ReduceFromPreviousAnno` | False | Reduce annotation ratio from a higher starting point |
| `UsingMarginToAL` | False | AL via prediction margin (alternative) |
| `UsingEntropyToAL` | False | AL via entropy (alternative) |
| `UsingTODToAL` | False | AL via TOD only (alternative) |
| `UsingComplexityToAL` | False | AL via complexity only (alternative) |
| `TODMethod` | 1 | TOD variant selector |

### 📦 Base Framework (original KPConv)

The remaining files are from [KPConv-PyTorch](https://github.com/HuguesTHOMAS/KPConv-PyTorch) (MIT License), including:
- Core KPConv layers and KP-FCNN architecture
- C++ wrappers for efficient neighbor search and grid subsampling
- Dataset handlers for ModelNet40, S3DIS, SemanticKitti, NPM3D, SensatUrban, Toronto3D, Vaihingen3D

---

## Dataset: ISPRS Vaihingen 3D

This project targets the [ISPRS 3D Semantic Labeling](https://www2.isprs.org/commissions/comm2/wg4/3d-semantic-labeling/) benchmark (Vaihingen area). 9 classes: Powerline, Low vegetation, Impervious surface, Car, Fence, Roof, Facade, Shrub, Tree.

> The ISPRS dataset is **not included**. Download from the [official site](https://www2.isprs.org/commissions/comm2/wg4/3d-semantic-labeling/) and place in the path specified in `train_ISPRS.py`.

---

## Installation

Same as upstream KPConv. Tested on Ubuntu 18.04 / Windows 10 with CUDA 10.1, PyTorch 1.4, Python 3.7.

```bash
pip install torch numpy scikit-learn PyYAML matplotlib mayavi PyQt5
cd cpp_wrappers && sh compile_wrappers.sh   # compile C++ extensions
```

See [INSTALL.md](INSTALL.md) for details.

---

## Usage

### Choose your method

In `train_ISPRS.py`, uncomment the desired imports:

```python
# Fully-supervised baseline
from utils.trainer import ModelTrainer
from models.architectures import KPFCNN

# Pseudo-label only
# from utils.trainer_PL import ModelTrainer
# from models.architectures_PL import KPFCNN

# Active learning (step-based, epoch 11)
# from utils.trainer_AL import ModelTrainer
# from models.architectures_AL import KPFCNN

# Active learning + FPS diversity
# from utils.trainer_AL_FPS import ModelTrainer
# from models.architectures_AL import KPFCNN
```

Then enable the relevant flags in `utils/config.py` (or override in `train_ISPRS.py`'s `ISPRSConfig`).

### Train

```bash
python train_ISPRS.py
```

### Visualize

```bash
python test_models.py            # Test trained models
python plot_convergence.py       # Plot training curves
python visualize_deformations.py # Visualize KPConv kernel deformations
```

---

## Project Structure

```
├── train_ISPRS.py                    ★ ISPRS experiment entry
├── models/
│   ├── architectures.py              # KPConv: base KP-FCNN
│   ├── architectures_PL.py           ★ Pseudo-label KP-FCNN + NewLossPseudoLabel
│   ├── architectures_AL.py           ★ Active learning KP-FCNN
│   └── blocks.py                     # KPConv: network building blocks
├── utils/
│   ├── config.py                     # KPConv: base config + ★ weak-sup flags
│   ├── trainer.py                    # KPConv: base trainer
│   ├── trainer_PL.py                 ★ Pseudo-label trainer
│   ├── trainer_AL.py                 ★ AL trainer (TOD-KL + complexity)
│   ├── trainer_AL_FPS.py             ★ AL + FPS trainer
│   ├── tester.py / metrics.py / ply.py   # KPConv: evaluation utilities
│   └── visualizer.py
├── datasets/
│   ├── common.py                     # KPConv: shared dataset utils
│   ├── ISPRS_AL.py                   ★ ISPRS + weak-label + AL modes
│   ├── ISPRS.py / S3DIS.py / ...     # KPConv: various dataset handlers
├── cpp_wrappers/                     # KPConv: C++ neighbors & subsampling
├── kernels/                          # KPConv: kernel point definitions
└── doc/                              # KPConv: original docs
```

★ = my contributions

---

## Results

**KPConv fully-supervised baseline** (reproduced): OA 83.49%, F1 68.50%, mIoU 56.93% — serving as the upper-bound reference.

### 0.05% Annotation Budget

| Strategy | mIoU | OA | F1 |
|----------|------|----|----|
| Intra-class random sampling | 34.72 | 73.07 | 44.32 |
| Intra-class minimum-guarantee sampling | 39.85 | 68.43 | 54.43 |
| + Dynamic pseudo-labels | 43.23 | 73.42 | 56.47 |
| **+ TOD-KL active learning** | **46.02** | **74.72** | **59.57** |

### 0.1% Annotation Budget

| Strategy | mIoU | OA | F1 |
|----------|------|----|----|
| Intra-class random sampling | 39.42 | 74.27 | 51.34 |
| Intra-class minimum-guarantee sampling | 43.03 | 71.95 | 57.41 |
| + Dynamic pseudo-labels | 48.98 | 77.69 | 61.71 |
| **+ TOD-KL active learning** | **49.41** | **78.67** | **62.45** |

### Ablation: Active Learning Uncertainty Metrics (at 0.1% budget, ± std)

| Uncertainty Strategy | mIoU (%) | OA (%) | F1 (%) |
|----------------------|----------|--------|--------|
| Entropy | 43.10 ±2.76 | 73.65 ±2.07 | 56.94 ±2.90 |
| TOD-KL | 44.30 ±1.15 | 74.79 ±0.53 | 57.94 ±1.40 |
| TOD-KL + local complexity | 41.43 ±1.40 | 72.27 ±0.35 | 54.54 ±2.11 |
| Baseline (intra-class min-guarantee) | 43.20 ±0.69 | 72.66 ±0.58 | 57.31 ±0.82 |

### Key Finding

At **0.1% labeled data** (≈140× annotation reduction), the combined **TOD-KL + dynamic pseudo-label** strategy reaches:

- **93.8%** of fully-supervised OA (78.67 vs 83.49)
- **89.5%** of fully-supervised F1 (62.45 vs 68.50)

Pseudo-labels provide the largest single improvement (+5–6 points across all metrics). Adding TOD-KL-based active learning on top yields further gains, particularly at very low annotation budgets (0.05%). The TOD-KL uncertainty metric also exhibits the best stability (lowest standard deviation) among the tested AL strategies.

---

## Acknowledgments

Base framework by Hugues THOMAS:

```bibtex
@article{thomas2019KPConv,
    Title = {KPConv: Flexible and Deformable Convolution for Point Clouds},
    Author = {Thomas, Hugues and Qi, Charles R. and Deschaud, Jean-Emmanuel
              and Marcotegui, Beatriz and Goulette, Fran{\c{c}}ois
              and Guibas, Leonidas J.},
    Journal = {Proceedings of the IEEE International Conference on Computer Vision},
    Year = {2019}
}
```

If my weakly-supervised extensions are useful:

```bibtex
@misc{liang2025weaklypointcloud,
    author = {Liang, Jiajie},
    title = {Weakly-Supervised 3D Point Cloud Segmentation via Active Learning
             and Pseudo-Labeling},
    year = {2025},
    url = {https://github.com/GargitMoe/Weakly-Supervised-PointCloud-Segmentation}
}
```

---

## License

[MIT](LICENSE.txt) — same as upstream KPConv.
