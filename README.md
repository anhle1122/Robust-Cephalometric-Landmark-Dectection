# 🦷 Cephalometric Landmark Detection — Robustness Evaluation

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)
![Status](https://img.shields.io/badge/Paper-In%20Preparation-yellow)
![License](https://img.shields.io/badge/License-MIT-green)

> **A model with 94% accuracy can still make a 15mm error. This project finds out where AI fails for cleft lip and palate patients — and why.**

---

## 🌱 Why I Built This

Growing up in rural Vietnam, I witnessed firsthand how healthcare
disparities shape lives — where specialized care was hours away and
follow-up treatment was rare. When my son was born with cleft lip and
palate, the distance between families and the care they need became
personal.

Pre-surgical planning for CLP patients depends on accurately locating
specific landmarks on dental X-rays. AI can automate this — but how
reliable is it for patients like my son? And where does it fail?

This project is my attempt to answer that carefully and honestly.

---

## 🔬 What This Project Does

A single AI model was evaluated across **three independent datasets**
under **27 stress-test conditions** designed around CLP clinical
scenarios — without any retraining between datasets.

The goal was not to build the best model. It was to understand when
and how it breaks.

![Representative prediction](docs/figures/readme_overlay.png)

*Representative prediction on Aariz test set (MRE=0.609mm). Green = ground truth, Red = predicted. X-ray from Aariz dataset, Khalid et al. 2025, CC BY 4.0*

---

| Technique | What I Did | Where Else It's Used |
|-----------|------------|----------------------|
| **Heatmap regression** | Predicted 29 spatial probability maps from X-ray images | Human pose estimation, autonomous driving, sports analytics |
| **Landmark detection** | Localized anatomical keypoints at sub-mm precision | Face recognition, satellite imagery, manufacturing inspection |
| **Attention mechanisms** | Added CBAM (channel + spatial attention) to HRNet-W32 | Image classification, object detection, segmentation |
| **Robustness evaluation** | 27-condition perturbation stress-test under distribution shift | Production ML testing, AI safety, model deployment QA |
| **Statistical analysis** | Bootstrap CIs (10,000 resamples), McNemar's test, SHA256 verification | Any ML evaluation requiring rigorous uncertainty quantification |
| **Failure mode auditing** | Per-landmark gross-error analysis revealing what aggregate metrics hide | Any safety-critical ML system |

**Stack:** PyTorch · NumPy · OpenCV · Matplotlib · pandas · SciPy

---
## 📊 Results

| Dataset | Role | MRE (mm) | SDR@2mm |
|---------|------|----------|---------|
| Aariz | In-distribution | 1.066 | 89.6% |
| ISBI 2015 | Zero-shot transfer | 1.207 | 85.3% |
| PKU | Out-of-domain | 0.910 | 94.1% |

All three datasets satisfied the accepted **2mm clinical threshold**
under a zero-shot protocol — no retraining on external data.

![Results](docs/figures/readme_results.png)

![Perturbation Robustness](docs/figures/readme_perturbation.png)

---

## 💡 What I Learned

- CBAM was architecturally necessary — training without it completely collapsed to ~30mm error regardless of random seed
- Out-of-domain data can outperform in-distribution data — and that result needs auditing before you trust it
- Aggregate accuracy metrics hide the failure modes that matter most clinically

---

## ⚠️ The Finding That Surprised Me

> A model with SDR@2mm = 94.1% still produced a **15.39mm error**
> at a single landmark — nearly 8× the clinical threshold.

Per-landmark auditing revealed what aggregate metrics completely hid.

---

## 🏗️ Project Structure

```
CLP-Landmarks-Project/
├── src/
│   ├── data/
│   │   ├── aariz_reader.py
│   │   ├── isbi_reader.py
│   │   ├── pku_reader.py
│   │   └── landmark_mapping.py
│   ├── decode.py
│   ├── heatmaps.py
│   ├── metrics.py
│   ├── pipeline.py
│   └── preprocess.py
├── training/
│   ├── models/
│   │   ├── hrnet_w32.py
│   │   ├── cbam.py
│   │   └── landmark_model.py
│   ├── datasets/
│   │   ├── aariz_dataset.py
│   │   ├── isbi_dataset.py
│   │   └── pku_dataset.py
│   ├── utils/
│   ├── train.py
│   ├── evaluate.py
│   └── config_weighted_critical.yaml
├── scripts/
│   ├── generate_readme_figures.py
│   ├── generate_overlay_figures_v3.py
│   ├── eval_perturbation_suite_preresize.py
│   ├── eval_pku_crossdataset.py
│   ├── eval_isbi_crossdataset.py
│   ├── run_s45_inference.py
│   └── bootstrap_ci.py
├── results/
│   ├── perturbation_robustness_aariz_s45_preresize_full.csv
│   └── s45_per_image_predictions.csv
├── docs/
│   └── figures/
│       ├── readme_results.png
│       ├── readme_perturbation.png
│       └── readme_overlay.png
├── reports/
├── manuscript/
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

```bash
# Clone
git clone https://github.com/anhle1122/Robust-Cephalometric-Landmark-Dectection.git
cd Robust-Cephalometric-Landmark-Dectection

# Install
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Generate README figures
python scripts/generate_readme_figures.py

# Run inference on Aariz test set
python scripts/run_s45_inference.py
```

**Datasets:**
- [Aariz](https://doi.org/10.6084/m9.figshare.27986417) — CC BY 4.0
- [ISBI 2015](https://figshare.com/s/37ec464af8e81ae6ebbf) — CC BY-SA 4.0
- [PKU](https://doi.org/10.6084/m9.figshare.13265471.v6) — CC BY-NC-SA

---

## 📄 Paper

**Robustness Evaluation of HRNet-W32 + CBAM for Cephalometric Landmark
Detection: A Multi-Dataset Study with Anatomically Motivated Perturbation
Analysis**

Anh Le, Ju Cheol Moon
*Manuscript in preparation — Computer Methods and Programs in Biomedicine (Elsevier, Q1)*

```bibtex
@article{le2026cephalometric,
  title={Robustness Evaluation of HRNet-W32 + CBAM for Cephalometric
         Landmark Detection},
  author={Le, Anh and Moon, Ju Cheol},
  journal={Computer Methods and Programs in Biomedicine},
  year={2026},
  note={Manuscript in preparation}
}
```

---

## 🙏 Acknowledgments

- **Dr. Ju Cheol Moon** (CSULB) — thesis advisor
- **Dr. Mohamed Omar** (Cedars-Sinai) — clinical review
- Aariz, ISBI 2015, and PKU dataset authors

---

*Want the full story? Medium article coming soon.*
