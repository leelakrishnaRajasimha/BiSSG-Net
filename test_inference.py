import torch
import numpy as np
from pathlib import Path
from config import DATASET_CONFIGS
from data_loader import load_dataset
from preprocessing import preprocess_modalities
from patch_extraction import split_labeled_pixels
from model import BiSSGNet

DATASET = "trento"  # change to "muufl" or "houston2013"
DATA_DIR = Path(r"C:\leelakrishna\HS-LiDAR data")
CKPT_PATH = Path(f"./outputs/{DATASET_CONFIGS[DATASET].name}/bissg_net_full/best_model.pt")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cfg = DATASET_CONFIGS[DATASET]

# Load trained model
model = BiSSGNet(cfg.clean_hsi_bands, cfg.lidar_channels, cfg.num_classes).to(device)
ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

# 1. Test on pure random synthetic noise
rand_hsi = torch.randn(1, 1, cfg.clean_hsi_bands, 15, 15, device=device)
rand_lidar = torch.randn(1, cfg.lidar_channels, 15, 15, device=device)
with torch.no_grad():
    probs = torch.softmax(model(rand_hsi, rand_lidar), dim=1)[0]
pred_idx = int(probs.argmax())
print(f"[Random Noise] Predicted: {cfg.class_names[pred_idx]} ({probs[pred_idx]*100:.1f}% confidence)")

# 2. Test on 5 random real pixels from the dataset
hsi, lidar, gt, tr_m, ts_m, _ = load_dataset(DATASET, DATA_DIR)
tr_c, _, _, _, _, _ = split_labeled_pixels(gt, seed=42)
hsi_norm, lidar_norm, _ = preprocess_modalities(hsi, lidar, cfg.noisy_band_indices, tr_c)

pad = 7
hsi_pad = np.pad(hsi_norm, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
lidar_pad = np.pad(lidar_norm, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")

rng = np.random.default_rng()
for _ in range(5):
    r = int(rng.integers(0, hsi.shape[0]))
    c = int(rng.integers(0, hsi.shape[1]))
    hp = torch.from_numpy(hsi_pad[r:r+15, c:c+15].transpose(2, 0, 1)).unsqueeze(0).unsqueeze(0).to(device)
    lp = torch.from_numpy(lidar_pad[r:r+15, c:c+15].transpose(2, 0, 1)).unsqueeze(0).to(device)
    with torch.no_grad():
        p = torch.softmax(model(hp, lp), dim=1)[0]
    pi = int(p.argmax())
    gt_lbl = cfg.class_names[gt[r, c] - 1] if gt[r, c] > 0 else "Unlabeled"
    print(f"[Pixel ({r},{c})] True: {gt_lbl:15s} | Pred: {cfg.class_names[pi]:15s} ({p[pi]*100:.1f}%)")