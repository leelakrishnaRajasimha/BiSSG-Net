# BiSSG-Net: Bi-Directional Spectral-Spatial Gated Fusion Network for HSI & LiDAR Classification

An original dual-modal CNN architecture for joint Hyperspectral Image (HSI) and LiDAR land-cover classification, inspired by the problem formulation of *Attention-Guided Fusion and Classification for Hyperspectral and LiDAR Data* (Huang et al., *Remote Sensing*, 2024).

## Architecture Summary

BiSSG-Net differs from AFC-CNN in five core design choices:
1. **Factorized (2+1)D HSI Encoder + Multi-Scale Dilated Pyramid**: Replaces heavy `5x5x5` 3D convolutions with factorized spectral (`k_s x 1 x 1`) + spatial (`1 x 3 x 3`) convolutions followed by a parallel dilated spatial pyramid (`1x1`, `3x3 d=1`, `3x3 d=2`).
2. **ECA 1D-Conv Spectral Recalibration**: Replaces CBAM's dual-pooling reduction MLP with a parameter-free dimensionality-preserving 1D convolution across spectral channels.
3. **LiDAR Structural Residual Encoder**: Configurable for 1-channel (Houston2013, Trento) or 2-channel (MUUFL) LiDAR inputs.
4. **Symmetric FiLM & Spectral-Context Gating**: Bidirectional interaction where LiDAR predicts pixel-wise scale/shift (`gamma, beta`) to sharpen HSI spatial boundaries, while global HSI spectral context gates LiDAR channels.
5. **Gated Residual Bottleneck Fusion + Dual-Pooling Head**: Combines adaptive modality blending and element-wise product features through two compact inverted residual blocks, followed by `GAP + GMP` pooling (eliminating the large flatten-to-FC bottleneck).

## Dataset Download Instructions

Download the three public benchmarks into `./data/<DatasetName>/`:
- **Houston2013** (349x1905, 144 HSI bands, 1 LiDAR, 15 classes): https://hyperspectral.ee.uh.edu/?page_id=1075
- **MUUFL Gulfport** (325x220, 72 raw -> 64 clean HSI bands, 2 LiDAR, 11 classes): https://github.com/GatorSense/MUUFLGulfport/
- **Trento** (166x600, 63 HSI bands, 1 LiDAR, 6 classes): https://github.com/Ding-Kexin/IF_CALC

## Installation

```bash
pip install -r requirements.txt
```

## Verification (No GPU / Dataset Required)

```bash
python3 tests/verify_pipeline.py
```

## Training & Evaluation Commands

```bash
# Train and evaluate BiSSG-Net on Trento (10% train, 10% val, 80% test)
python3 main.py --dataset trento --data-dir ./data --mode train --epochs 100 --lr 0.005

# Run all baselines (HSI-only, LiDAR-only, SimpleConcat, FusAtNet, SVM)
python3 main.py --dataset houston2013 --data-dir ./data --mode baselines

# Run full ablation suite
python3 main.py --dataset muufl --data-dir ./data --mode ablation

# Resume interrupted training
python3 main.py --dataset houston2013 --data-dir ./data --mode train --resume ./outputs/Houston2013/bissg_net_full/last_model.pt
```
