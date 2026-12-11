# BiSSG-Net: Bi-Directional Spectral-Spatial Gated Fusion Network
- **Task:** Dual-Modal Hyperspectral Image (HSI) & LiDAR Land-Cover Classification
- **Author:** Leelakrishna Rajasimha Yadav Doddakula
- **Hardware Tested:** NVIDIA GeForce RTX 4050 Laptop GPU (PyTorch 2.6 + CUDA 12.4)
- **Inspired By:** *Attention-Guided Fusion and Classification for Hyperspectral and LiDAR Data* (AFC-CNN, Huang et al., *Remote Sens.* 2024)

---

## Project Overview
Single-sensor remote sensing has inherent blind spots: **Hyperspectral Imagery (HSI)** captures rich material spectra across dozens of bands but struggles with elevation and shadowed regions, while **LiDAR** captures crisp 3D structural elevation but lacks material/spectral discrimination.

**BiSSG-Net** solves this using a lightweight (~215K parameters), end-to-end dual-branch PyTorch architecture. Instead of naive feature concatenation or heavy 3D-CNN blocks, it pairs **factorized `(2+1)D` spectral-spatial convolutions** with **bidirectional FiLM cross-modal interaction** and a **gated residual bottleneck fusion** head.

---

## Architecture & Workflow

```mermaid
flowchart TD
    %% Styling
    classDef input fill:#e3f2fd,stroke:#1565c0,stroke-width:2px,color:#000
    classDef branch fill:#ede7f6,stroke:#4527a0,stroke-width:2px,color:#000
    classDef interact fill:#fff3e0,stroke:#ef6c00,stroke-width:2px,color:#000
    classDef fusion fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px,color:#000
    classDef head fill:#fce4ec,stroke:#c2185b,stroke-width:2px,color:#000

    HSI["HSI Patch (B, 1, Bands, 15, 15)"]:::input
    LIDAR["LiDAR Patch (B, C_lidar, 15, 15)"]:::input

    subgraph HSI_Branch["HSI Spectral-Spatial Branch"]
        F21D["Factorized (2+1)D Conv + AdaptiveAvgPool3d"]:::branch
        MS["Multi-Scale Dilated Spatial Pyramid (1x1, 3x3 d=1, 3x3 d=2)"]:::branch
        ECA["ECA 1D-Conv Spectral Recalibration (3 params)"]:::branch
        F21D --> MS --> ECA
    end

    subgraph LiDAR_Branch["LiDAR Structural Branch"]
        L2D["2D Convs + Residual Elevation Block"]:::branch
    end

    HSI --> F21D
    LIDAR --> L2D

    subgraph Cross_Modal["Bidirectional SymmetricFiLMInteraction"]
        L2H["LiDAR -> HSI: Pixel-wise gamma, beta Modulation"]:::interact
        H2L["HSI -> LiDAR: Global Spectral Channel Gating"]:::interact
    end

    ECA --> L2H
    L2D --> L2H
    ECA --> H2L
    L2D --> H2L

    FUSE["GatedResidualBottleneckFusion (Adaptive Blend + Product + 2x MBConv)"]:::fusion
    L2H --> FUSE
    H2L --> FUSE

    HEAD["GAP + GMP -> LayerNorm -> Linear(192,128) -> GELU -> Dropout(0.3) -> Linear(128,C)"]:::head
    OUT["Predicted Land-Cover Class"]:::head

    FUSE --> HEAD --> OUT
```

### How Each Component Works
1. **HSI Branch (`(2+1)D` + Multi-Scale + ECA):** Separates 3D convolutions into lightweight spectral (`k_s×1×1`) and spatial (`1×3×3`) steps, extracts multi-scale context via a dilated spatial pyramid, and recalibrates channels using Efficient Channel Attention (ECA) with only 3 parameters.
2. **LiDAR Branch (2D Residual):** Extracts elevation and structural edges from 1-channel (DSM) or 2-channel (elevation + intensity) LiDAR data.
3. **Bidirectional Cross-Modal Interaction (`SymmetricFiLMInteraction`):**
   - **LiDAR → HSI:** Predicts spatial `γ` (scale) and `β` (shift) maps to modulate HSI features with structural boundaries.
   - **HSI → LiDAR:** Uses global spectral context to gate LiDAR channels.
4. **Gated Residual Bottleneck Fusion & Head:** Combines an adaptive weighted sum, element-wise interaction product, and two MBConv inverted residual blocks, followed by dual pooling (`GAP + GMP`) and an MLP classifier.

---

## Repository Structure

| File | Purpose |
| :--- | :--- |
| `main.py` | CLI entry point for training, baselines, ablations, and evaluation |
| `config.py` | Dataset configurations, hyperparameters, and class names |
| `data_loader.py` | Unified loader for Trento (`.mat`), MUUFL (nested `.mat`), and Houston2013 (`.tif` / `.mat`) |
| `preprocessing.py` | Leak-free stratified train/val/test splitting and normalization |
| `patch_extraction.py` | `15×15` spatial patch extraction around labeled pixels |
| `model.py` | Full `BiSSGNet` architecture |
| `attention_modules.py` | ECA spectral attention and `SymmetricFiLMInteraction` |
| `fusion_modules.py` | `GatedResidualBottleneckFusion` and MBConv blocks |
| `baselines.py` | Baseline models (`HSI-Only`, `LiDAR-Only`, `SimpleConcat`, `FusAtNet`-style) |
| `ablation.py` | Ablation variants isolating each architectural module |
| `train.py` & `evaluate.py` | Training loop (AdamW, CosineAnnealing, early stopping) & OA/AA/Kappa metrics |
| `visualization.py` | Training curves, confusion matrices, and full-scene classification maps |
| `test_inference.py` | Quick inference sanity check on random noise and scene pixels |
| `tests/verify_pipeline.py` | Automated syntax and synthetic pipeline verification tests |

---

## Datasets & Experimental Results

### Benchmarks Used

| Dataset | Spatial Size | HSI Bands | LiDAR Channels | Classes | Resolution |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Trento** | `166 × 600` | 63 | 1 | 6 | 1.0 m |
| **MUUFL Gulfport** | `325 × 220` | 64 (72 raw) | 2 | 11 | 1.0 m |
| **Houston2013** | `349 × 1905` | 144 | 1 | 15 | 2.5 m |

### Measured Results (RTX 4050, 10% Train / 10% Val / 80% Test, `batch_size=256`)

| Dataset | Model | OA (%) | AA (%) | Kappa | Total Params |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Trento** | **BiSSG-Net (Full)** | **99.64** | **98.61** | **0.9952** | **215,101** |
| **Trento** | BiSSG-Net (Ablation Full) | 99.83 | 99.70 | 0.9978 | 215,101 |
| **Trento** | AFC-CNN *(Paper Ref, 10/90)* | 99.50 | 98.70 | 0.9940 | 478,976+ *(Fusion only)* |
| **MUUFL** | **BiSSG-Net (Full)** | **95.15** | **84.96** | **0.9358** | **215,962** |
| **MUUFL** | BiSSG-Net (Ablation Full) | 95.63 | 85.93 | 0.9422 | 215,962 |
| **MUUFL** | AFC-CNN *(Paper Ref, 10/90)* | 95.30 | 86.20 | 0.9380 | 478,976+ *(Fusion only)* |
| **Houston2013** | **BiSSG-Net (Full)** | **98.67** | **98.69** | **0.9856** | **216,262** |
| **Houston2013** | AFC-CNN *(Paper Ref, 10/90)* | 94.20 | 93.80 | 0.9380 | 478,976+ *(Fusion only)* |
| **Houston2013** | BiSSG-Net *(Official Disjoint Split)* | 75.44 | 78.68 | 0.7340 | 216,262 |

> **Efficiency Note:** The entire BiSSG-Net model (~215K–216K parameters, ~0.82 MB FP32) is less than half the size of AFC-CNN's fusion module alone (478,976 params).

---

## How to Run

### 1. Setup Environment
```bash
python -m venv venv_clean
# Windows PowerShell:
.\venv_clean\Scripts\activate

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### 2. Run Full Pipeline (Train + Baselines + Ablations + Evaluation)
```bash
python main.py --dataset trento --data-dir "path/to/HS-LiDAR data" --mode all --batch-size 256
python main.py --dataset muufl --data-dir "path/to/HS-LiDAR data" --mode all --batch-size 256
python main.py --dataset houston2013 --data-dir "path/to/HS-LiDAR data" --mode all --batch-size 256
```

### 3. Run Inference Check
```bash
python test_inference.py
```

---

## Future Improvements
- **Out-of-Distribution (OOD) / Uncertainty Rejection:** Add temperature scaling or energy-based thresholding so random noise or unseen classes aren't forced into high-confidence softmax predictions.
- **Disjoint Spatial Generalization:** Incorporate stronger spatial regularization and domain adaptation to boost performance on spatially disjoint splits (like the Houston2013 official split).
- **Semi-Supervised Learning:** Leverage the large pool of unlabeled scene pixels via pseudo-labeling or contrastive pretraining.
