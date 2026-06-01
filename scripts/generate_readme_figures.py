"""Generate README-specific visualizations for GitHub (not paper figures)."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from matplotlib.lines import Line2D
from PIL import Image as PILImage

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.datasets import AarizDataset
from training.models import LandmarkModel
from training.utils.heatmap_utils import decode_heatmaps
from training.utils.transforms import TransformConfig

OUT_DIR = ROOT / "docs" / "figures"
PERTURBATION_CSV = ROOT / "results" / "perturbation_robustness_aariz_s45_preresize_full.csv"
FALLBACK_PERTURBATION_CSV = ROOT / "reports" / "perturbation_robustness_aariz_s45_preresize_full.csv"

DATASETS = ["Aariz", "ISBI 2015", "PKU"]
MRE = [1.066, 1.207, 0.910]
SDR2 = [89.6, 85.3, 94.1]
COLORS = ["#4477AA", "#EE6677", "#228833"]

CRITICAL_LABELS = {
    0: "A-point",
    1: "ANS",
    7: "PNS",
    21: "U1",
    28: "Sn",
}

# Fixed (dx, dy) offsets in pixel space — tuned to keep nearby labels apart.
CRITICAL_LABEL_OFFSETS = {
    0: (-34, 30),   # A-point: down-left
    1: (22, -30),   # ANS: up-right (away from A-point)
    7: (-32, -28),  # PNS: up-left
    21: (24, 28),   # U1: down-right
    28: (36, -22),  # Sn: up-right
}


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
    raise ValueError(f"Unsupported decode.method: {method}")


def _load_s45_model(root: Path) -> tuple[LandmarkModel, int, str]:
    cfg = _load_config(root / "training" / "config_weighted_critical.yaml")
    input_size = int(cfg["data"]["input_size"])
    decode_method = _resolve_decode_method(cfg)

    ckpt_path = root / "checkpoints" / "aariz" / "critical1mm_weighted_s45" / "best_checkpoint.pth"
    if not ckpt_path.exists():
        ckpt_path = root / "checkpoints" / "s45_best_frozen.pth"

    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = LandmarkModel(num_landmarks=int(ckpt["num_landmarks"]), use_cbam=bool(ckpt.get("use_cbam", True)))
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()
    return model, input_size, decode_method


def plot_results_chart(out_path: Path) -> None:
    fig, (ax_mre, ax_sdr) = plt.subplots(1, 2, figsize=(10, 5), facecolor="#FAFAFA")
    x = np.arange(len(DATASETS))
    bar_width = 0.55

    bars_mre = ax_mre.bar(x, MRE, width=bar_width, color=COLORS, edgecolor="#333333", linewidth=0.6)
    ax_mre.axhline(2.0, color="#CC3311", linestyle="--", linewidth=1.4, label="2mm clinical threshold")
    ax_mre.set_xticks(x, DATASETS, fontsize=10)
    ax_mre.set_ylabel("MRE (mm)", fontsize=11)
    ax_mre.set_title("Mean Radial Error", fontsize=12, fontweight="bold")
    ax_mre.set_ylim(0, 2.4)
    ax_mre.grid(axis="y", alpha=0.25)
    ax_mre.legend(loc="upper right", fontsize=9)

    for bar, val in zip(bars_mre, MRE):
        ax_mre.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.03,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    bars_sdr = ax_sdr.bar(x, SDR2, width=bar_width, color=COLORS, edgecolor="#333333", linewidth=0.6)
    ax_sdr.set_xticks(x, DATASETS, fontsize=10)
    ax_sdr.set_ylabel("SDR@2mm (%)", fontsize=11)
    ax_sdr.set_title("Success Detection Rate @ 2mm", fontsize=12, fontweight="bold")
    ax_sdr.set_ylim(0, 100)
    ax_sdr.grid(axis="y", alpha=0.25)

    for bar, val in zip(bars_sdr, SDR2):
        ax_sdr.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.2,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    fig.suptitle("Cross-Dataset Performance (Zero-Shot Protocol)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def _perturbation_label(row: pd.Series) -> str:
    strength = row["strength"]
    if float(strength) == 0.0:
        return str(row["perturbation"])
    if float(strength).is_integer():
        strength_txt = str(int(strength))
    else:
        strength_txt = f"{float(strength):g}"
    return f"{row['perturbation']} ({strength_txt})"


def plot_perturbation_chart(csv_path: Path, out_path: Path) -> None:
    df = pd.read_csv(csv_path)
    df = df[df["perturbation"] != "clean"].copy()
    df["label"] = df.apply(_perturbation_label, axis=1)
    df["abs_delta"] = df["delta_mre_mm"].abs()
    df = df.sort_values("abs_delta", ascending=True)

    is_global = df["perturb_category"].astype(str).str.lower() == "global"
    colors = np.where(is_global, "#4477AA", "#EE6677")

    fig, ax = plt.subplots(figsize=(10, 8), facecolor="#FAFAFA")
    y = np.arange(len(df))
    ax.barh(y, df["delta_mre_mm"], color=colors, edgecolor="#333333", linewidth=0.4, height=0.72)
    ax.axvline(0.0, color="#333333", linestyle="-", linewidth=1.2)
    ax.set_yticks(y, df["label"], fontsize=8)
    ax.set_xlabel("Delta MRE vs clean baseline (mm)", fontsize=11)
    ax.set_title("Perturbation Robustness — Delta MRE vs Clean Baseline", fontsize=13, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)

    legend_handles = [
        Line2D([0], [0], color="#4477AA", lw=8, label="Global perturbations"),
        Line2D([0], [0], color="#EE6677", lw=8, label="Local perturbations"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=9)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_overlay(root: Path, out_path: Path) -> None:
    model, input_size, decode_method = _load_s45_model(root)

    pred_csv = pd.read_csv(root / "results" / "s45_per_image_predictions.csv")
    per_image = pred_csv.groupby("image_path", as_index=False)["error_mm"].mean().sort_values("error_mm")
    best_path = str(per_image.iloc[0]["image_path"])
    best_mre = float(per_image.iloc[0]["error_mm"])

    rows = pred_csv[pred_csv["image_path"] == best_path].sort_values("landmark_id")
    pred_xy = rows[["pred_x", "pred_y"]].to_numpy(dtype=np.float32)
    gt_xy = rows[["gt_x", "gt_y"]].to_numpy(dtype=np.float32)

    cfg = TransformConfig(out_size=input_size, train=False)
    ds = AarizDataset(root=root, split="test", transform_cfg=cfg)
    idx = None
    for i, row in ds.rows.iterrows():
        p = str((root / str(row["image_path"])).resolve())
        if p.lower() == str(Path(best_path).resolve()).lower():
            idx = int(i)
            break
    if idx is None:
        raise RuntimeError("Could not locate Aariz test image in dataset rows")

    image_t, _, _ = ds[idx]
    img = image_t.numpy().squeeze()

    fig, ax = plt.subplots(figsize=(9, 10), facecolor="#111111")
    ax.imshow(img, cmap="gray")
    ax.scatter(gt_xy[:, 0], gt_xy[:, 1], c="#00FF66", s=28, marker="+", linewidths=1.2, label="Ground truth")
    ax.scatter(pred_xy[:, 0], pred_xy[:, 1], c="#FF4444", s=28, marker="x", linewidths=1.0, label="Predicted (s45)")

    for lm_id, label in CRITICAL_LABELS.items():
        x, y = pred_xy[lm_id]
        dx, dy = CRITICAL_LABEL_OFFSETS[lm_id]
        ax.annotate(
            label,
            xy=(x, y),
            xytext=(x + dx, y + dy),
            textcoords="data",
            fontsize=10,
            fontweight="bold",
            color="#FFD700",
            ha="center",
            va="center",
            arrowprops=dict(arrowstyle="->", color="#FFD700", lw=0.8, alpha=0.85),
        )

    ax.set_title(
        "Aariz Test Sample — 29 Landmarks",
        fontsize=12,
        fontweight="bold",
        color="white",
    )
    ax.axis("off")
    leg = ax.legend(loc="lower right", fontsize=9, framealpha=0.65)
    if leg is not None:
        leg.get_frame().set_facecolor("#222222")
        for text in leg.get_texts():
            text.set_color("white")

    caption = (
        f"Representative Aariz test case — MRE = {best_mre:.3f}mm. "
        "X-ray from Aariz dataset (Khalid et al. 2025, CC BY 4.0)"
    )
    fig.text(0.5, 0.02, caption, ha="center", va="bottom", fontsize=9, color="#CCCCCC")

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    out_dir = OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    results_path = out_dir / "readme_results.png"
    perturbation_path = out_dir / "readme_perturbation.png"
    overlay_path = out_dir / "readme_overlay.png"

    plot_results_chart(results_path)

    csv_path = PERTURBATION_CSV if PERTURBATION_CSV.exists() else FALLBACK_PERTURBATION_CSV
    if not csv_path.exists():
        raise FileNotFoundError(f"Perturbation CSV not found: {PERTURBATION_CSV}")
    plot_perturbation_chart(csv_path, perturbation_path)

    plot_overlay(ROOT, overlay_path)

    print("Generated README figures:")
    print(f"  {results_path}")
    print(f"  {perturbation_path}")
    print(f"  {overlay_path}")


if __name__ == "__main__":
    main()
