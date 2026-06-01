"""
Evaluate perturbation robustness on Aariz test split.
CRITICAL: Perturbations are applied BEFORE image resize (in original image space).
This ensures patch sizes 10/20/30 px correspond to original image pixels,
matching the 0.9-4.3mm physical extent calibration in the paper.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from src.data.aariz_reader import load_aariz_ceph29
from training.datasets.common import collate_landmark_batch, load_grayscale_image, to_tensor_image
from training.models import LandmarkModel
from training.utils.heatmap_utils import decode_heatmaps
from training.utils.transforms import TransformConfig, _resize_image_and_landmarks


def _load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resolve_decode_method(cfg: dict) -> str:
    decode_cfg = cfg.get("decode", {}) if isinstance(cfg, dict) else {}
    method = str(decode_cfg.get("method", "argmax")).strip().lower()
    if method in {"", "argmax"}:
        return "argmax"
    if method in {"argmax_subpixel", "subpixel", "quarter_offset"}:
        return "argmax_subpixel"
    raise ValueError(f"Unsupported decode.method in config: {method}")


def _resolve_critical_indices(cfg: dict, num_landmarks: int) -> list[int]:
    ct_cfg = cfg.get("clinical_target", {}) if isinstance(cfg, dict) else {}
    raw = ct_cfg.get("critical_landmark_indices", [0, 1, 7, 21, 28])
    out = []
    for v in raw:
        try:
            i = int(v)
        except (TypeError, ValueError):
            continue
        if 0 <= i < num_landmarks:
            out.append(i)
    return sorted(set(out))


def _apply_perturb_original_space(
    image: np.ndarray,
    name: str,
    strength: float,
    seed: int,
    crit_xy: np.ndarray | None = None,
) -> np.ndarray:
    """Apply perturbation to a single image in ORIGINAL image space (before resize).
    
    Args:
        image: (H, W) uint8 numpy array (grayscale)
        name: perturbation name
        strength: perturbation strength (in original pixels)
        seed: random seed
        crit_xy: (K, 2) landmark coordinates in original image space
    
    Returns:
        (H, W) perturbed uint8 array in original space
    """
    H, W = image.shape
    x = image.astype(np.float32) / 255.0  # normalize to [0, 1]
    rng = np.random.default_rng(seed)

    # ── GLOBAL PERTURBATIONS ────────────────────────────────────────────────
    if name == "clean":
        return image
    if name == "brightness":
        x_out = np.clip(x + strength, 0.0, 1.0)
        return (x_out * 255.0).astype(np.uint8)
    if name == "contrast":
        img_mean = x.mean()
        x_out = np.clip((x - img_mean) * (1.0 + strength) + img_mean, 0.0, 1.0)
        return (x_out * 255.0).astype(np.uint8)
    if name == "gaussian_noise":
        n = rng.normal(0.0, strength, size=x.shape)
        x_out = np.clip(x + n, 0.0, 1.0)
        return (x_out * 255.0).astype(np.uint8)
    if name == "gaussian_blur":
        if strength <= 1:
            return image
        from scipy.ndimage import gaussian_filter
        x_out = gaussian_filter(x, sigma=strength * 0.3)
        x_out = np.clip(x_out, 0.0, 1.0)
        return (x_out * 255.0).astype(np.uint8)
    if name == "motion_blur_h":
        if strength <= 1:
            return image
        from scipy.ndimage import uniform_filter
        ksize = int(strength)
        x_out = uniform_filter(x, size=(1, ksize), mode="constant")
        return (x_out * 255.0).astype(np.uint8)

    # ── LOCALIZED PERTURBATIONS — centred on cleft-relevant landmarks ────────
    if crit_xy is not None:
        centroid = crit_xy.mean(axis=0)  # (2,): (x_col, y_row)
        cx = int(centroid[0])
        cy = int(centroid[1])
    else:
        cx = W // 2
        cy = H // 2

    if name == "local_occlusion":
        # Zero-out a square patch in ORIGINAL IMAGE SPACE
        # strength = half-side in original pixels (10 → 20×20, 20 → 40×40, 30 → 60×60)
        half = int(strength)
        out = image.copy()
        out[max(0, cy - half):min(H, cy + half),
            max(0, cx - half):min(W, cx + half)] = 0
        return out

    if name == "local_displacement":
        # Gaussian-weighted displacement in original image space
        sigma_falloff = 80.0  # in pixels at original scale
        out = x.copy()
        gy, gx = np.ogrid[:H, :W]
        dist2 = (gx - cx) ** 2 + (gy - cy) ** 2
        falloff = np.exp(-dist2 / (2.0 * sigma_falloff ** 2))
        ang = rng.uniform(0, 2 * np.pi)
        dx = np.cos(ang) * strength
        dy = np.sin(ang) * strength
        # Simple shift (approximation of TPS)
        shift_y = int(dy)
        shift_x = int(dx)
        if shift_y != 0 or shift_x != 0:
            shifted = np.roll(out, (shift_y, shift_x), axis=(0, 1))
            out = out * (1 - falloff) + shifted * falloff
        return (out * 255.0).astype(np.uint8)

    if name == "local_rotation":
        # Soft-masked rotation in original image space
        from scipy.ndimage import rotate as scipy_rotate
        theta_deg = strength
        out = x.copy()
        gy, gx = np.ogrid[:H, :W]
        sigma_mask = 50.0  # in pixels
        dist2 = (gx - cx) ** 2 + (gy - cy) ** 2
        mask = np.exp(-dist2 / (2.0 * sigma_mask ** 2))
        # scipy.ndimage.rotate in older SciPy versions has no `center` argument,
        # so rotate around image center and blend with a centroid-centered mask.
        rotated = scipy_rotate(out, theta_deg, order=1, reshape=False, mode="nearest")
        out = out * (1 - mask) + rotated * mask
        return (out * 255.0).astype(np.uint8)

    raise ValueError(f"Unsupported perturbation: {name}")


def _compute_metrics_preresize(
    model: LandmarkModel,
    test_samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, str, float]],
    # (image_raw, landmarks_raw, visibility, image_id, mm_per_px)
    device: torch.device,
    input_size: int,
    decode_method: str,
    critical_indices: list[int],
    perturb_name: str,
    perturb_strength: float,
    seed: int,
    eval_batch_size: int,
    debug_one_clean: bool = False,
) -> dict[str, float]:
    """Compute metrics with perturbations applied BEFORE resize."""
    model.eval()
    all_err_mm = []
    all_crit_err_mm = []
    total_samples = 0
    
    printed_debug = False
    with torch.no_grad():
        batch_images_01: list[np.ndarray] = []
        batch_landmarks_512: list[np.ndarray] = []
        batch_visibility: list[np.ndarray] = []
        batch_mm_per_px: list[float] = []
        batch_debug: list[tuple[str, tuple[int, int], np.ndarray] | None] = []

        def _flush_batch() -> None:
            nonlocal printed_debug, total_samples
            nonlocal all_err_mm, all_crit_err_mm
            if not batch_images_01:
                return

            images_np = np.stack(batch_images_01, axis=0).astype(np.float32)  # (B, H, W)
            images_tensor = torch.from_numpy(images_np).unsqueeze(1).to(device)  # (B, 1, H, W)
            pred_hm = model(images_tensor)
            pred_xy_batch = decode_heatmaps(
                pred_hm, input_size=input_size, method=decode_method
            ).cpu().numpy()  # (B, K, 2)

            for b in range(pred_xy_batch.shape[0]):
                pred_xy = pred_xy_batch[b]
                gt_512 = batch_landmarks_512[b]
                vis_np = batch_visibility[b].astype(bool)
                mm_per_px = batch_mm_per_px[b]

                if (
                    debug_one_clean
                    and not printed_debug
                    and perturb_name == "clean"
                    and float(perturb_strength) == 0.0
                    and batch_debug[b] is not None
                ):
                    dbg_image_id, dbg_orig_shape, dbg_gt_orig = batch_debug[b]
                    sx = float(input_size) / float(dbg_orig_shape[1])
                    sy = float(input_size) / float(dbg_orig_shape[0])
                    pred_orig = pred_xy.copy()
                    pred_orig[:, 0] /= sx
                    pred_orig[:, 1] /= sy

                    print("\n[DEBUG] clean sample coordinate dump")
                    print(f"[DEBUG] image_id={dbg_image_id} orig_shape=({dbg_orig_shape[0]}, {dbg_orig_shape[1]})")
                    print(f"[DEBUG] resize_scale sx={sx:.6f}, sy={sy:.6f}")
                    print("[DEBUG] First 5 landmarks: pred_512(x,y) | gt_512(x,y) | pred_orig(x,y) | gt_orig(x,y)")
                    for i in range(5):
                        print(
                            "[DEBUG] "
                            f"L{i:02d}: "
                            f"({pred_xy[i,0]:7.2f},{pred_xy[i,1]:7.2f}) | "
                            f"({gt_512[i,0]:7.2f},{gt_512[i,1]:7.2f}) | "
                            f"({pred_orig[i,0]:8.2f},{pred_orig[i,1]:8.2f}) | "
                            f"({dbg_gt_orig[i,0]:8.2f},{dbg_gt_orig[i,1]:8.2f})"
                        )
                    print("[DEBUG] mask is applied before resize: YES (image_perturbed -> _resize_image_and_landmarks)")
                    printed_debug = True

                err_px = np.linalg.norm(pred_xy - gt_512, axis=1)
                err_mm = err_px * mm_per_px
                if vis_np.any():
                    all_err_mm.extend(err_mm[vis_np].tolist())

                if critical_indices:
                    ci = np.asarray(critical_indices, dtype=np.int64)
                    cv = vis_np[ci]
                    if cv.any():
                        all_crit_err_mm.extend(err_mm[ci][cv].tolist())

                total_samples += 1

            batch_images_01.clear()
            batch_landmarks_512.clear()
            batch_visibility.clear()
            batch_mm_per_px.clear()
            batch_debug.clear()

        for image_raw, landmarks_raw, visibility, image_id, mm_per_px in test_samples:
            if image_raw.shape[0] == 0 or image_raw.shape[1] == 0:
                continue
            
            # Get critical landmark centroid in original space
            crit_xy_orig = None
            if critical_indices:
                crit_xy_orig = landmarks_raw[critical_indices]  # (len(crit), 2)
            
            # Apply perturbation in ORIGINAL image space (BEFORE resize)
            image_perturbed = _apply_perturb_original_space(
                image_raw,
                perturb_name,
                perturb_strength,
                seed,
                crit_xy=crit_xy_orig,
            )
            
            # NOW resize image and landmarks together
            image_resized, landmarks_resized = _resize_image_and_landmarks(
                image=image_perturbed,
                landmarks=landmarks_raw.copy(),
                width=input_size,
                height=input_size,
            )
            
            # IMPORTANT: model expects [0, 1] input; _resize_image_and_landmarks returns [0, 255].
            image_resized_01 = image_resized.astype(np.float32) / 255.0

            batch_images_01.append(image_resized_01)
            batch_landmarks_512.append(landmarks_resized.astype(np.float32))
            batch_visibility.append(visibility.astype(bool))
            batch_mm_per_px.append(float(mm_per_px))
            if (
                debug_one_clean
                and not printed_debug
                and perturb_name == "clean"
                and float(perturb_strength) == 0.0
            ):
                batch_debug.append((image_id, image_raw.shape, landmarks_raw.copy()))
            else:
                batch_debug.append(None)

            if len(batch_images_01) >= max(1, int(eval_batch_size)):
                _flush_batch()

        _flush_batch()
    
    vals = np.asarray(all_err_mm, dtype=np.float32)
    crit = np.asarray(all_crit_err_mm, dtype=np.float32)
    
    if vals.size == 0 or crit.size == 0:
        raise RuntimeError("No valid evaluated points found")
    
    return {
        "num_samples": float(total_samples),
        "mre_mm": float(vals.mean()),
        "sdr1_mm": float(100.0 * np.mean(vals <= 1.0)),
        "sdr2_mm": float(100.0 * np.mean(vals <= 2.0)),
        "critical_mre_mm": float(crit.mean()),
        "critical_sdr1_mm": float(100.0 * np.mean(crit <= 1.0)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Evaluate perturbation robustness on Aariz test split (PRERESIZE perturbations)"
    )
    ap.add_argument("--config", required=True)
    ap.add_argument("--aariz-ckpt", required=True)
    ap.add_argument("--out-csv", default="reports/perturbation_robustness_aariz_s45_preresize.csv")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seeds", default="101,202,303")
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--debug-one-clean", action="store_true")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = _load_config(root / args.config)
    
    # Resolve input size
    if "input_size" in cfg.get("data", {}):
        input_size = int(cfg["data"]["input_size"])
    elif "image_size" in cfg.get("data", {}):
        img_size = cfg["data"]["image_size"]
        input_size = int(img_size[0]) if isinstance(img_size, list) else int(img_size)
    elif "out_size" in cfg.get("preprocess", {}):
        out_size = cfg["preprocess"]["out_size"]
        input_size = int(out_size[0]) if isinstance(out_size, list) else int(out_size)
    else:
        input_size = 512
    
    decode_method = _resolve_decode_method(cfg)

    # Load and cache test images/landmarks once (avoid repeated disk IO per perturbation)
    manifest = pd.read_csv(root / "data" / "manifest_aariz.csv")
    test_rows = manifest[manifest["split"].str.lower() == "test"].reset_index(drop=True)
    
    map_csv = root / "data" / "Aariz-7-devices" / "Aariz" / "Aariz" / "cephalogram_machine_mappings.csv"
    mdf = pd.read_csv(map_csv)
    pixel_size_by_id = {
        str(row["cephalogram_id"]): float(row["pixel_size"])
        for _, row in mdf.iterrows()
        if pd.notna(row["cephalogram_id"]) and pd.notna(row["pixel_size"])
    }
    
    test_samples = []
    for _, row in test_rows.iterrows():
        img_path = root / str(row["image_path"])
        ann_path = root / str(row["ann_path"])
        image_id = img_path.stem
        mm_per_px = pixel_size_by_id.get(image_id, 0.1)
        image_raw = load_grayscale_image(img_path)  # (H, W) uint8
        landmarks_raw, visibility = load_aariz_ceph29(ann_path)  # (K, 2), (K,)
        test_samples.append((image_raw, landmarks_raw, visibility, image_id, mm_per_px))

    # Load model
    ckpt_path = root / args.aariz_ckpt
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = LandmarkModel(
        num_landmarks=int(ckpt["num_landmarks"]),
        use_cbam=bool(ckpt.get("use_cbam", True))
    )
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.to(torch.device(args.device))

    critical_indices = _resolve_critical_indices(cfg, int(ckpt["num_landmarks"]))
    seeds = [int(x.strip()) for x in str(args.seeds).split(",") if x.strip()]

    # Define perturbation suite
    _LOCAL_PERTURBS = {"local_occlusion", "local_displacement", "local_rotation"}
    suite = [
        ("clean", [0.0]),
        ("brightness", [-0.08, -0.04, 0.04, 0.08]),
        ("contrast", [-0.15, -0.08, 0.08, 0.15]),
        ("gaussian_noise", [0.01, 0.02, 0.03]),
        ("gaussian_blur", [3, 5, 7]),
        ("motion_blur_h", [5, 9, 13]),
        # Local perturbations in ORIGINAL image space: 10/20/30 px = 20/40/60 px patches
        ("local_occlusion", [10, 20, 30]),
        ("local_displacement", [8.0, 16.0, 32.0]),
        ("local_rotation", [3.0, 6.0, 10.0]),
    ]

    rows = []
    for pname, levels in suite:
        for lv in levels:
            per_seed = []
            for s in seeds:
                print(f"Evaluating {pname:22s} str={lv:6.1f} seed={s}...", end="", flush=True)
                metrics = _compute_metrics_preresize(
                    model=model,
                    test_samples=test_samples,
                    device=torch.device(args.device),
                    input_size=input_size,
                    decode_method=decode_method,
                    critical_indices=critical_indices,
                    perturb_name=pname,
                    perturb_strength=float(lv),
                    seed=s,
                    eval_batch_size=int(args.eval_batch_size),
                    debug_one_clean=bool(args.debug_one_clean),
                )
                per_seed.append(metrics)
                print(f"  MRE={metrics['mre_mm']:.4f}mm  crit_MRE={metrics['critical_mre_mm']:.4f}mm")
            
            # Aggregate across seeds
            def _mean(k: str) -> float:
                return float(np.mean([m[k] for m in per_seed]))
            
            cat = "local_anatomical" if pname in _LOCAL_PERTURBS else "global"
            rows.append({
                "perturbation": pname,
                "perturb_category": cat,
                "strength": float(lv),
                "seed_count": len(per_seed),
                "num_samples": int(round(_mean("num_samples"))),
                "mre_mm": _mean("mre_mm"),
                "sdr1_mm": _mean("sdr1_mm"),
                "sdr2_mm": _mean("sdr2_mm"),
                "critical_mre_mm": _mean("critical_mre_mm"),
                "critical_sdr1_mm": _mean("critical_sdr1_mm"),
                "delta_mre_mm": 0.0,
                "delta_sdr2_mm": 0.0,
                "delta_critical_mre_mm": 0.0,
                "delta_critical_sdr1_mm": 0.0,
            })

    # Compute deltas vs clean baseline
    clean_row = next(r for r in rows if r["perturbation"] == "clean")
    for r in rows:
        r["delta_mre_mm"] = r["mre_mm"] - clean_row["mre_mm"]
        r["delta_sdr2_mm"] = r["sdr2_mm"] - clean_row["sdr2_mm"]
        r["delta_critical_mre_mm"] = r["critical_mre_mm"] - clean_row["critical_mre_mm"]
        r["delta_critical_sdr1_mm"] = r["critical_sdr1_mm"] - clean_row["critical_sdr1_mm"]

    # Write output CSV
    out_csv = root / args.out_csv
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "perturbation", "perturb_category", "strength", "seed_count", "num_samples",
                "mre_mm", "sdr1_mm", "sdr2_mm", "critical_mre_mm", "critical_sdr1_mm",
                "delta_mre_mm", "delta_sdr2_mm", "delta_critical_mre_mm", "delta_critical_sdr1_mm",
            ],
        )
        w.writeheader()
        w.writerows(rows)
    
    print(f"\n✓ Results saved to {out_csv}")


if __name__ == "__main__":
    main()
