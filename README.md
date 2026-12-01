# Intel-Image-CLassifier-Using-Pytorch-
 Developed a ResNet50-based CNN using PyTorch and transfer learning to classify natural scene images into six categories.
![Best Accuracy](https://img.shields.io/badge/Best%20Accuracy-89.56%25-brightgreen)
![Architectures](https://img.shields.io/badge/Architectures-5-blue)
![Framework](https://img.shields.io/badge/Framework-PyTorch%20%7C%20Keras-orange)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![CUDA](https://img.shields.io/badge/CUDA-12.1-76b900)
![Experiments](https://img.shields.io/badge/Experiments-14%2B-purple)

A staged computer vision assignment that classifies 6 natural scene categories using transfer learning.  
The pipeline starts from a Keras baseline (89.5%) and evolves to a full PyTorch reimplementation reaching **94.43% test accuracy** with Vision Transformer (ViT-B/16).

---

## What This Project Does

- Classifies natural scene images into 6 categories: **buildings, forest, glacier, mountain, sea, street**
- Follows a 5-stage methodology: orientation → baseline → controlled experiments → architecture comparison → framework migration
- Demonstrates systematic ML engineering: one-variable-at-a-time experiments, reproducible runs, explicit GPU usage

---

## Main Deliverable

[`pytorch_solve.ipynb`](pytorch_solve.ipynb) — full PyTorch training and evaluation pipeline with all experiments logged.

Reference Keras baseline: [`notebooks/intel-image-classification-using-resnet50v2 (1).ipynb`](notebooks/intel-image-classification-using-resnet50v2%20(1).ipynb)

---

## What This Project Covers

- Dataset exploration and class balance analysis (14,034 train / 3,000 test images)
- Transfer learning with frozen and unfrozen pretrained backbones
- Keras pipeline (ResNet50V2) and full PyTorch reimplementation
- Controlled hyperparameter experiments: learning rate, batch size, augmentation, backbone freezing
- Architecture comparison: ResNet50, EfficientNetB0, MobileNetV2, DenseNet121, ViT-B/16
- Data augmentation strategies (none / basic / extreme)
- Weighted cross-entropy loss for class-balanced training
- Early stopping, learning rate scheduling, model checkpointing
- Evaluation: accuracy, loss, confusion matrix, classification report, ROC/PR curves

---

## Quick Results

### Keras Baseline (Stage 1)

| Metric | Value |
|--------|-------|
| Test accuracy | 89.50% |
| Test loss | 0.2998 |
| Backbone | ResNet50V2 (frozen) |

### PyTorch Controlled Experiments — Key Milestones (Stage 2)

| Experiment | Variable Changed | Test Acc | Delta |
|---|---|---:|---:|
| `resnet50_lr0.001_bs32` | anchor baseline | 91.23% | — |
| `resnet50_lr0.0001_bs32` | lower LR | 91.63% | +0.40% |
| `resnet50_lr0.001_bs_32_aug_extreme` | extreme augmentation | 92.03% | +0.80% |
| `resnet50_lr0.0001_bs_32_frozen_False` | unfreeze backbone | 93.30% | +2.07% |
| `resnet50_lr1e-05_bs_32_aug_extreme_frozen_False` | unfreeze + extreme aug | **93.97%** | **+2.74%** |

### Architecture Comparison — Fixed Training Config (Stage 4)

| Architecture | Test Acc | Test Loss | Train Time (min) | Params |
|---|---:|---:|---:|---:|
| ResNet50 | 89.69% | 0.1920 | 31.6 | 25.6M |
| EfficientNetB0 | 93.60% | 0.1866 | 28.8 | 5.3M |
| MobileNetV2 | 93.03% | 0.1997 | 20.8 | 3.4M |
| DenseNet121 | 94.07% | 0.1842 | 216.6 | 8.0M |
| **ViT-B/16** | **94.43%** | **0.1686** | 198.3 | 86.6M |

> Best cost/performance: **ResNet50 unfrozen + extreme augmentation** (93.97%, 31.6 min)

---

## Visual Results

| ViT-B/16 Training Curves (Best Run) | Architecture Comparison |
|---|---|
| ![Training Curves](assets/training_curves.png) | ![Model Comparison](assets/model_comparison.png) |

| Precision-Recall Curve | Confusion Matrix |
|---|---|
| ![PR Curve](assets/precision_recall_curve.png) | ![Confusion Matrix](assets/confusion_matrix.png) |

---

## What This Folder Contains

```
project_cv/
├── pytorch_solve.ipynb                          ← MAIN NOTEBOOK — start here
├── README.md
├── ENGINEERING_CONCEPTS.md                      ← engineering retrospective
├── requirements.txt
├── assets/
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   ├── precision_recall_curve.png
│   └── roc_curve.png
├── configs/config.yaml                          ← hyperparameter config
└── notebooks/
    ├── intel-image-classification-using-resnet50v2  ← Keras baseline (Stage 1)
    ├── record.ipynb                                 ← baseline metrics record
    ├── 01_exploratory_data_analysis.ipynb
    ├── 02_preprocessing_experiments.ipynb
    ├── 03_dataset_and_dataloader.ipynb
    ├── 04_results_tracking.ipynb
    ├── PROJECT_SUMMARY_VER_2.md                     ← full rubric-aligned summary
    └── models/                                      ← 14 experiment checkpoints + metadata
```

---

## Key Takeaways

- **Backbone unfreezing was the single biggest lever**: unlocking ResNet50 weights added +2.07% accuracy, more than all optimizer tuning combined.
- **Controlled experiments proved augmentation synergizes with unfreezing**: extreme augmentation alone gave +0.80% while frozen; combined with unfreezing it reached +2.74%.
- **ViT-B/16 outperformed all CNNs (94.43%)**, but required 6× more training time than ResNet50 — a classic accuracy/speed tradeoff not justified for most production use cases.
- **Batch size had minimal impact in tested range (16/32/64)** — not worth tuning early when other variables dominate.
- **Framework migration from Keras to PyTorch** forced explicit understanding of every pipeline step: custom data loaders, manual train/val loops, explicit CUDA device management.
- **Seeded, logged experiments with metadata JSON files** made the entire project reproducible and auditable without re-running everything.

---

## Technical Stack

| Component | Tool |
|---|---|
| Framework | PyTorch 2.x (main), Keras/TensorFlow (baseline) |
| Backbones | ResNet50, EfficientNetB0, MobileNetV2, DenseNet121, ViT-B/16 |
| Data pipeline | `torchvision.datasets.ImageFolder` + `DataLoader` |
| Augmentation | `torchvision.transforms` (random flip, crop, color jitter) |
| Evaluation | scikit-learn (classification report, confusion matrix) |
| Tracking | JSON metadata per run + `experiments_log.json` |
| Environment | Python 3.11, CUDA 12.1, GPU-accelerated local machine |

---

## Runtime Notes

- **Kernel**: Python 3.11 (`cv_env_py311`)
- **GPU**: CUDA 12.1, 1 device — verified via `torch.cuda.is_available()`
- **Expected run time**: ~30 min for ResNet50 experiments; ~200 min for ViT/DenseNet runs
- **Dataset paths**: `seg_train/seg_train/` and `seg_test/seg_test/` (local, not included in repo)
- **No API keys required**

---

## Suggested Reading Path

1. **Start here for context**: [`notebooks/PROJECT_SUMMARY_VER_2.md`](notebooks/PROJECT_SUMMARY_VER_2.md) — rubric-aligned breakdown of all 5 stages
2. **Main implementation**: [`pytorch_solve.ipynb`](pytorch_solve.ipynb) — full PyTorch pipeline with all experiments
3. **Reference baseline**: [`notebooks/intel-image-classification-using-resnet50v2 (1).ipynb`](notebooks/intel-image-classification-using-resnet50v2%20(1).ipynb) — Keras Stage 1 run

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run training (PyTorch, ResNet50, default config)
python main.py train --config configs/config.yaml

# Evaluate a saved checkpoint
python main.py evaluate --model notebooks/models/resnet50_lr1e-05_bs_32_aug_extreme_frozen_False.pt
```

---

## Scope Note

This is a polished course homework, not a production inference service or reusable ML library.  
The value here is in the systematic experimental discipline: controlled one-variable-at-a-time comparisons, full framework migration from Keras to PyTorch, and honest analysis of accuracy/speed tradeoffs across five architectures.
| Framework | PyTorch 2.x (main), Keras/TensorFlow (baseline) |
| Backbones | ResNet50, EfficientNetB0, MobileNetV2, DenseNet121, ViT-B/16 |
| Data pipeline | `torchvision.datasets.ImageFolder` + `DataLoader` |
| Augmentation | `torchvision.transforms` (random flip, crop, color jitter) |
| Evaluation | scikit-learn (classification report, confusion matrix) |
| Tracking | JSON metadata per run + `experiments_log.json` |
| Environment | Python 3.11, CUDA 12.1, GPU-accelerated local machine |

---

## Runtime Notes

- **Kernel**: Python 3.11 (`cv_env_py311`)
- **GPU**: CUDA 12.1, 1 device — verified via `torch.cuda.is_available()`
- **Expected run time**: ~30 min for ResNet50 experiments; ~200 min for ViT/DenseNet runs
- **Dataset paths**: `seg_train/seg_train/` and `seg_test/seg_test/` (local, not included in repo)
- **No API keys required**

---

## Suggested Reading Path

1. **Start here for context**: [`notebooks/PROJECT_SUMMARY_VER_2.md`](notebooks/PROJECT_SUMMARY_VER_2.md) — rubric-aligned breakdown of all 5 stages
2. **Main implementation**: [`pytorch_solve.ipynb`](pytorch_solve.ipynb) — full PyTorch pipeline with all experiments
3. **Reference baseline**: [`notebooks/intel-image-classification-using-resnet50v2 (1).ipynb`](notebooks/intel-image-classification-using-resnet50v2%20(1).ipynb) — Keras Stage 1 run

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run training (PyTorch, ResNet50, default config)
python main.py train --config configs/config.yaml

# Evaluate a saved checkpoint
python main.py evaluate --model notebooks/models/resnet50_lr1e-05_bs_32_aug_extreme_frozen_False.pt
```

---

## Scope Note

This is a polished course homework, not a production inference service or reusable ML library.  
The value here is in the systematic experimental discipline: controlled one-variable-at-a-time comparisons, full framework migration from Keras to PyTorch, and honest analysis of accuracy/speed tradeoffs across five architectures.
