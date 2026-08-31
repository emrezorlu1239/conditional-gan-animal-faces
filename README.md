# 🐾 Class-Conditional Animal Face Generation with Deep Convolutional GANs (cDCGAN)

[![PyTorch](https://img.shields.io/badge/PyTorch-2.7.0%2Bcu128-EE4C2C.svg?style=flat&logo=pytorch)](https://pytorch.org)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB.svg?style=flat&logo=python)](https://python.org)
[![Hardware](https://img.shields.io/badge/CUDA-12.8%20%7C%20RTX%205060-76B900.svg?style=flat&logo=nvidia)](https://developer.nvidia.com/cuda-zone)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

A class-conditional generative adversarial framework based on **Deep Convolutional Generative Adversarial Networks (DCGAN)** for high-fidelity synthetic animal face synthesis across distinct categories (**Cat**, **Dog**, and **Wildlife**).

---

## 📌 Table of Contents
- [Overview](#-overview)
- [Architecture & Theoretical Background](#-architecture--theoretical-background)
- [Dataset Information](#-dataset-information)
- [Installation & Environment Setup](#-installation--environment-setup)
- [Usage & Pipeline Execution](#-usage--pipeline-execution)
  - [1. Data Preparation](#1-data-preparation)
  - [2. Model Training](#2-model-training)
  - [3. Evaluation & FID Calculation](#3-evaluation--fid-calculation)
  - [4. Interactive Gradio Web Demo](#4-interactive-gradio-web-demo)
- [Experimental Results](#-experimental-results)
- [Repository Structure](#-repository-structure)
- [References & Citations](#-references--citations)
- [License](#-license)

---

## 📖 Overview
Generative Adversarial Networks (GANs) have revolutionized generative modeling by pitting a Generator network against an adversarial Discriminator. This project extends standard DCGANs with **class conditioning**, providing explicit control over the semantic category of synthesized animal faces.

### Key Highlights
- **Conditional Generation:** Targeted generation across 3 balanced animal classes (`Cat`, `Dog`, `Wildlife`).
- **Stable Adversarial Training:** Integrated with one-sided label smoothing, non-saturating loss heuristic, and DCGAN weight initialization.
- **Hardware Acceleration:** Native PyTorch 2.7.0 `cu128` acceleration optimized for NVIDIA Blackwell architecture (RTX 5060, Compute Capability 12.0).
- **Comprehensive Evaluation:** Quantitative Fréchet Inception Distance (FID) evaluation and qualitative sample progression across epochs.
- **Interactive Web Interface:** Real-time generation UI built with Gradio.

---

## 🏛️ Architecture & Theoretical Background

The network architecture combines principles from **Mirza & Osindero (2014)** (*Conditional Generative Adversarial Nets*) and **Radford et al. (2015)** (*DCGAN*).

```
========================================================================================
                                 cDCGAN ARCHITECTURE
========================================================================================

 [Latent Vector z ~ N(0, I)] (100-dim)  +  [Class Label y] -> nn.Embedding(3, 32)
                          \                    /
                           \                  /
                       [Concatenated Vector (132-dim)]
                                      │
                           ConvTranspose2d (4x4, 512-ch) + BN + ReLU
                                      │
                           ConvTranspose2d (8x8, 256-ch) + BN + ReLU
                                      │
                           ConvTranspose2d (16x16, 128-ch) + BN + ReLU
                                      │
                           ConvTranspose2d (32x32, 64-ch) + BN + ReLU
                                      │
                           ConvTranspose2d (64x64, 3-ch) + Tanh
                                      │
                         [Synthetic Image: 3 x 64 x 64]
                                      │
                                      ▼
                      ┌──────────────────────────────┐
                      │    DISCRIMINATOR NETWORK     │
                      └──────────────────────────────┘
                                      ▲
                                      │
 [Image x (3 x 64 x 64)]  +  [Class Label y] -> nn.Embedding(3, 4096) -> Spatial Map (1 x 64 x 64)
                          \                    /
                       [Concatenated Tensor (4 x 64 x 64)]
                                      │
                             Conv2d (32x32, 64-ch) + LeakyReLU(0.2)
                                      │
                             Conv2d (16x16, 128-ch) + BN + LeakyReLU(0.2)
                                      │
                             Conv2d (8x8, 256-ch) + BN + LeakyReLU(0.2)
                                      │
                             Conv2d (4x4, 512-ch) + BN + LeakyReLU(0.2)
                                      │
                             Conv2d (1x1, 1-ch) -> Scalar Real/Fake Logit
========================================================================================
```

### Parameter Count
- **Conditional Generator:** 3,838,944 parameters
- **Conditional Discriminator:** 2,778,880 parameters

---

## 📊 Dataset Information

The model is trained on the **Animal Faces-HQ (AFHQ)** dataset:
- **Total Images:** 16,130 balanced high-quality images
- **Class Breakdown:**
  - `Cat`: 5,653 images
  - `Dog`: 5,239 images
  - `Wildlife`: 5,238 images (lions, tigers, foxes, leopards, etc.)
- **Resolution:** Resized from original 512×512 to 64×64 using high-quality Lanczos resampling.
- **Normalization:** Scaled to range $[-1.0, 1.0]$ to match the Generator output activation (`Tanh`).
- **License:** Creative Commons Attribution-NonCommercial 4.0 International ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)).

---

## ⚙️ Installation & Environment Setup

### Prerequisites
- Windows 11 / Linux
- Python 3.10+ (tested on Python 3.11.9)
- NVIDIA GPU with CUDA 12.8 support (e.g., RTX 5060 Laptop GPU)

### Setup Virtual Environment
```powershell
# Create dedicated virtual environment
python -m venv C:\Dev\envs\cgan-animal-faces

# Activate environment
C:\Dev\envs\cgan-animal-faces\Scripts\Activate.ps1

# Install PyTorch with CUDA 12.8 support
pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128

# Install project dependencies
pip install -r requirements.txt
```

---

## 🚀 Usage & Pipeline Execution

### 1. Data Preparation
Extracts and resizes raw AFHQ parquet files to preprocessed `64x64` directories:
```powershell
$env:PYTHONPATH="."
python src/data/prepare_data.py
```

### 2. Model Training
Runs adversarial training with real-time checkpointing and sample logging:
```powershell
$env:PYTHONPATH="."
python src/train.py --epochs 35 --batch-size 128 --lr 0.0002
```

### 3. Evaluation & FID Calculation
Generates class-specific grids and computes the Fréchet Inception Distance (FID) score:
```powershell
$env:PYTHONPATH="."
python src/evaluate.py
```

### 4. Interactive Gradio Web Demo
Launches the real-time inference web application:
```powershell
$env:PYTHONPATH="."
python demo/app.py
```
Access the application at [http://127.0.0.1:7860](http://127.0.0.1:7860).

---

## 📈 Experimental Results

### Quantitative Metrics
- **Fréchet Inception Distance (FID):** **`171.11`** (evaluated on 1,000 real vs. 1,000 synthetic samples using Inception-V3 features).
- **Training Time:** **`10.77 minutes`** for 35 epochs on NVIDIA RTX 5060 Laptop GPU (~18.4s / epoch).
- **Final Adversarial Loss:** $Loss_D = 0.6881$, $Loss_G = 4.5024$.

### Generated Artifacts
- `results/metrics/training_loss_curves.png`: Training loss and discriminator confidence curves.
- `results/samples/conditional_generation_comparison.png`: Side-by-side comparison across Cat, Dog, and Wildlife classes.
- `results/samples/class_cat_grid.png`, `class_dog_grid.png`, `class_wild_grid.png`: $8 \times 8$ high-resolution class generation grids.

---

## 📁 Repository Structure
```text
conditional-gan-animal-faces/
├── data/
│   ├── processed/afhq_64x64/      # Resized 64x64 images (Cat, Dog, Wild)
│   └── raw/                       # Raw parquet archives (gitignored)
├── demo/
│   └── app.py                     # Gradio interactive web interface
├── models/
│   └── checkpoints/               # Saved weights (.pt checkpoints)
├── results/
│   ├── metrics/                   # Loss curves & evaluation JSONs
│   └── samples/                   # Generated sample grids per epoch
├── src/
│   ├── data/
│   │   ├── dataset.py             # PyTorch DataLoader pipeline
│   │   ├── download_dataset.py    # Download script for AFHQ
│   │   └── prepare_data.py        # Image resizing and preparation
│   ├── models/
│   │   ├── generator.py           # ConditionalGenerator architecture
│   │   ├── discriminator.py       # ConditionalDiscriminator architecture
│   │   └── test_models.py         # Forward-pass verification tests
│   ├── evaluate.py                # Evaluation & FID scoring script
│   └── train.py                   # Adversarial training script
├── .gitignore
├── README.md                      # Comprehensive documentation
└── requirements.txt               # Dependencies list
```

---

## 📚 References & Citations

1. **Radford, A., Metz, L., & Chintala, S. (2015).**  
   *Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks.*  
   [arXiv:1511.06434](https://arxiv.org/abs/1511.06434).

2. **Mirza, M., & Osindero, S. (2014).**  
   *Conditional Generative Adversarial Nets.*  
   [arXiv:1411.1784](https://arxiv.org/abs/1411.1784).

3. **Choi, Y., Uh, Y., Yoo, J., & Ha, J. W. (2020).**  
   *StarGAN v2: Diverse Image Synthesis for Multiple Domains (AFHQ Dataset).*  
   [arXiv:1912.01865](https://arxiv.org/abs/1912.01865).

---

## 📄 License
This repository is licensed under the [MIT License](LICENSE). The AFHQ dataset is governed by its original [CC BY-NC 4.0 License](https://creativecommons.org/licenses/by-nc/4.0/).
