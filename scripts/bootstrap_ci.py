"""Bootstrap 95% CI for s45 and s46 on the Aariz test set.

Runs inference once per checkpoint to collect per-image errors, then resamples
images (not landmarks) to compute percentile-based confidence intervals.

Usage:
    python -m scripts.bootstrap_ci \
        --config training/config_weighted_critical.yaml \
        --s45-ckpt checkpoints/aariz/critical1mm_weighted_s45/best_checkpoint.pth \
        --s46-ckpt checkpoints/aariz/critical1mm_weighted_subpixel_s46/best_checkpoint.pth \
        --out-csv reports/bootstrap_ci_s45_s46.csv \
        --n-boot 10000 --seed 0 --batch-size 8 --num-workers 0
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from training.datasets import AarizDataset
from training.datasets.common import collate_landmark_batch
from training.models import LandmarkModel
from training.utils.heatmap_utils import decode_heatmaps
from training.utils.transforms import TransformConfig

FIELDNAMES = [
    "model",
    "metric",
    "point_estimate",
    "ci_lo",
    "ci_hi",
    "n_boot",
    "n_samples",
]


def _load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resolve_critical_indices(cfg: dict, num_landmarks: int) -> list[int]:
    ct_cfg = cfg.get("clinical_target", {})
    raw = ct_cfg.get("critical_landmark_indices", [0, 1, 7, 21, 28])
    return [int(i) for i in raw if int(i) < num_landmarks]


def _resolve_decode_method(cfg: dict) -> str:
    decode_cfg = cfg.get("decode", {}) if isinstance(cfg, dict) else {}
    method = str(decode_cfg.get("method", "argmax")).strip().lower()
    if method in {"", "argmax"}:
        return "argmax"
    if method in {"argmax_subpixel", "subpixel", "quarter_offset"}:
        return "argmax_subpixel"
    raise ValueError(f"Unsupported decode.method: {method}")


def _run_inference(
    model: LandmarkModel,
    loader: DataLoader,
    input_size: int,
    decode_method: str,
    device: torch.device,
    critical_indices: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Returns arrays of shape (N_images, N_landmarks) for all errors and critical errors."""
    model.eval()
    all_errs: list[np.ndarray] = []   # per-image: shape (n_lm,)
    all_crit: list[np.ndarray] = []   # per-image: shape (n_crit,)
    ci = np.asarray(critical_indices, dtype=np.int64)

    with torch.no_grad():
        for images, gt_lm, vis, metas in loader:
            images = images.to(device)
            pred_hm = model(images)
            pred_xy = decode_heatmaps(pred_hm, input_size=input_size, method=decode_method).cpu().numpy()
            gt_xy = gt_lm.numpy()
            vis_np = vis.numpy().astype(bool)

            for b in range(pred_xy.shape[0]):
                mm_per_px = float(metas[b]["pixel_spacing_mm"])
                n_lm = pred_xy.shape[1]
                errs = np.full(n_lm, np.nan)
                for i in range(n_lm):
                    if vis_np[b, i]:
                        errs[i] = np.linalg.norm(pred_xy[b, i] - gt_xy[b, i]) * mm_per_px
                all_errs.append(errs)
                if len(ci):
                    all_crit.append(errs[ci])

    # Stack: shape (N_images, N_landmarks)
    errs_arr = np.stack(all_errs, axis=0)          # (N, 29)
    crit_arr = np.stack(all_crit, axis=0) if len(ci) else np.empty((len(all_errs), 0))  # (N, 5)
    return errs_arr, crit_arr


def _bootstrap(
    errs_arr: np.ndarray,
    crit_arr: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
) -> dict[str, dict]:
    """Bootstrap CIs. Returns {metric: {point, lo, hi}}."""
    N = errs_arr.shape[0]

    def point_metrics(e_all: np.ndarray, e_crit: np.ndarray) -> dict[str, float]:
        valid_all = e_all[~np.isnan(e_all)]
        mre = float(np.mean(valid_all))
        sdr1 = float(100.0 * np.mean(valid_all <= 1.0))
        sdr2 = float(100.0 * np.mean(valid_all <= 2.0))
        if e_crit.size > 0:
            valid_crit = e_crit[~np.isnan(e_crit)]
            c_mre = float(np.mean(valid_crit))
            c_sdr1 = float(100.0 * np.mean(valid_crit <= 1.0))
        else:
            c_mre = c_sdr1 = float("nan")
        return {"mre_mm": mre, "sdr1_mm": sdr1, "sdr2_mm": sdr2, "critical_mre_mm": c_mre, "critical_sdr1_mm": c_sdr1}

    # Point estimates on all data
    point = point_metrics(errs_arr.ravel(), crit_arr.ravel())

    # Bootstrap
    boot: dict[str, list[float]] = {k: [] for k in point}
    for _ in range(n_boot):
        idx = rng.integers(0, N, size=N)
        e_b = errs_arr[idx].ravel()
        c_b = crit_arr[idx].ravel() if crit_arr.size > 0 else np.empty(0)
        m = point_metrics(e_b, c_b)
        for k, v in m.items():
            boot[k].append(v)

    result: dict[str, dict] = {}
    for k in point:
        b = np.asarray(boot[k])
        result[k] = {
            "point": point[k],
            "lo": float(np.percentile(b, 2.5)),
            "hi": float(np.percentile(b, 97.5)),
        }
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Bootstrap 95% CI for landmark models")
    ap.add_argument("--config", default="training/config_weighted_critical.yaml")
    ap.add_argument("--s45-ckpt", default="checkpoints/aariz/critical1mm_weighted_s45/best_checkpoint.pth")
    ap.add_argument("--s46-ckpt", default="checkpoints/aariz/critical1mm_weighted_subpixel_s46/best_checkpoint.pth")
    ap.add_argument("--out-csv", default="reports/bootstrap_ci_s45_s46.csv")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = _load_config(root / args.config)
    input_size = int(cfg["data"]["input_size"])
    decode_method = _resolve_decode_method(cfg)
    device = torch.device(args.device)
    rng = np.random.default_rng(args.seed)

    tcfg_eval = TransformConfig(out_size=input_size, train=False)
    ds = AarizDataset(root=root, split="test", transform_cfg=tcfg_eval, seed=cfg["seed"])
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=False,
        collate_fn=collate_landmark_batch,
    )
    n_samples = len(ds)
    print(f"[INFO] Aariz test split: {n_samples} samples, decode={decode_method}")

    checkpoints = {"s45": root / args.s45_ckpt, "s46": root / args.s46_ckpt}
    all_rows: list[dict] = []

    for model_name, ckpt_path in checkpoints.items():
        if not ckpt_path.exists():
            print(f"[SKIP] {model_name}: checkpoint not found at {ckpt_path}")
            continue

        print(f"\n[{model_name.upper()}] Loading checkpoint: {ckpt_path.name}")
        ckpt = torch.load(ckpt_path, map_location="cpu")
        n_lm = int(ckpt["num_landmarks"])
        critical_indices = _resolve_critical_indices(cfg, n_lm)
        print(f"  num_landmarks={n_lm}, critical_indices={critical_indices}")

        model = LandmarkModel(num_landmarks=n_lm)
        model.load_state_dict(ckpt["model_state"], strict=True)
        model.to(device)

        print(f"  Running inference on {n_samples} samples...")
        errs_arr, crit_arr = _run_inference(model, loader, input_size, decode_method, device, critical_indices)

        print(f"  Bootstrapping (n_boot={args.n_boot})...")
        ci = _bootstrap(errs_arr, crit_arr, args.n_boot, rng)

        for metric, vals in ci.items():
            print(f"  {metric:30s}: {vals['point']:.4f}  95% CI [{vals['lo']:.4f}, {vals['hi']:.4f}]")
            all_rows.append({
                "model": model_name,
                "metric": metric,
                "point_estimate": round(vals["point"], 6),
                "ci_lo": round(vals["lo"], 6),
                "ci_hi": round(vals["hi"], 6),
                "n_boot": args.n_boot,
                "n_samples": n_samples,
            })

    out_path = root / args.out_csv
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writeheader()
        w.writerows(all_rows)
    print(f"\n[OK] wrote {out_path}")


if __name__ == "__main__":
    main()
