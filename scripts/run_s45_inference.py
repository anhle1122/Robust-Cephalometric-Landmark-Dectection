"""Run clean inference with s45_best_frozen.pth → per-landmark predictions for Step 2.

Output: results/s45_per_image_predictions.csv
        (columns: image_path, landmark_id, landmark_name, error_mm, gt_x, gt_y, pred_x, pred_y)
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import csv
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from training.datasets import AarizDataset
from training.datasets.common import collate_landmark_batch
from training.models import LandmarkModel
from training.utils.heatmap_utils import decode_heatmaps
from training.utils.transforms import TransformConfig

CKPT = ROOT / "checkpoints" / "s45_best_frozen.pth"
CONFIG = ROOT / "training" / "config_weighted_critical.yaml"
OUT_CSV = ROOT / "results" / "s45_per_image_predictions.csv"

CRITICAL_IDS = {0, 1, 7, 21, 28}
LANDMARK_NAMES = {
    0: "A-point", 1: "Anterior Nasal Spine", 2: "B-point", 3: "Menton",
    4: "Nasion", 5: "Orbitale", 6: "Pogonion", 7: "Posterior Nasal Spine",
    8: "Pronasale", 9: "Ramus", 10: "Sella", 11: "Articulare",
    12: "Condylion", 13: "Gnathion", 14: "Gonion", 15: "Porion",
    16: "Lower 2nd PM Cusp Tip", 17: "Lower Incisor Tip", 18: "Lower Molar Cusp Tip",
    19: "Upper 2nd PM Cusp Tip", 20: "Upper Incisor Apex",
    21: "Upper Incisor Tip", 22: "Upper Molar Cusp Tip",
    23: "Lower Incisor Apex", 24: "Labrale inferius", 25: "Labrale superius",
    26: "Soft Tissue Nasion", 27: "Soft Tissue Pogonion", 28: "Subnasale",
}

def main():
    with CONFIG.open() as f:
        cfg = yaml.safe_load(f)
    input_size = int(cfg["data"]["input_size"])

    ckpt = torch.load(CKPT, map_location="cpu")
    num_lm = int(ckpt["num_landmarks"])
    model = LandmarkModel(num_landmarks=num_lm, use_cbam=True)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()

    tcfg = TransformConfig(out_size=input_size, train=False)
    ds = AarizDataset(root=ROOT, split="test", transform_cfg=tcfg, seed=45)
    loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0,
                        pin_memory=False, collate_fn=collate_landmark_batch)

    fieldnames = ["image_path", "landmark_id", "landmark_name", "is_cleft_relevant",
                  "pred_x", "pred_y", "gt_x", "gt_y", "error_mm"]
    rows = []

    with torch.no_grad():
        for images, landmarks, vis, metas in loader:
            gt_xy = landmarks.numpy()
            pred_hm = model(images)
            pred_xy = decode_heatmaps(pred_hm, input_size=input_size, method="argmax").cpu().numpy()
            vis_np = vis.numpy().astype(bool)

            bsz = pred_xy.shape[0]
            for b in range(bsz):
                mm_per_px = float(metas[b]["pixel_spacing_mm"])
                img_path = str(metas[b]["image_path"])
                for lm_id in range(num_lm):
                    if not vis_np[b, lm_id]:
                        continue
                    err_px = float(np.linalg.norm(pred_xy[b, lm_id] - gt_xy[b, lm_id]))
                    err_mm = err_px * mm_per_px
                    rows.append({
                        "image_path": img_path,
                        "landmark_id": lm_id,
                        "landmark_name": LANDMARK_NAMES.get(lm_id, f"LM{lm_id:02d}"),
                        "is_cleft_relevant": lm_id in CRITICAL_IDS,
                        "pred_x": round(float(pred_xy[b, lm_id, 0]), 3),
                        "pred_y": round(float(pred_xy[b, lm_id, 1]), 3),
                        "gt_x": round(float(gt_xy[b, lm_id, 0]), 3),
                        "gt_y": round(float(gt_xy[b, lm_id, 1]), 3),
                        "error_mm": round(err_mm, 6),
                    })

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    import pandas as pd
    df = pd.DataFrame(rows)
    print(f"✓ Saved {len(df)} predictions ({df['image_path'].nunique()} images × landmarks)")
    print(f"  → {OUT_CSV}")
    print()
    global_mre = df["error_mm"].mean()
    sdr2 = (df["error_mm"] < 2.0).mean() * 100
    crit = df[df["landmark_id"].isin(CRITICAL_IDS)]
    crit_sdr1 = (crit["error_mm"] < 1.0).mean() * 100
    print(f"Global MRE: {global_mre:.4f} mm  (expected ~1.07mm)")
    print(f"SDR@2mm:    {sdr2:.2f}%  (expected ~89.59%)")
    print(f"Critical SDR@1mm: {crit_sdr1:.2f}%  (expected ~79.07%)")

if __name__ == "__main__":
    main()
