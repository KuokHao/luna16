# 3D Lung Nodule Segmentation & Detection Benchmark on LUNA16

An end-to-end 3D medical imaging benchmark comparing four modern deep learning architectures—**MedNeXt-B**, **VISTA-3D**, **V-Net**, and **Swin UNETR**—for automated pulmonary nodule segmentation and detection on thoracic CT scans from the [LUNA16](https://luna16.grand-challenge.org/) dataset.

Built with **PyTorch** and **MONAI** and trained on **NVIDIA A100 GPUs**, this project evaluates both from-scratch 3D models and a fine-tuned 218M-parameter medical foundation model under a unified preprocessing, sliding-window inference, and FROC evaluation pipeline.

![Qualitative Comparison Across All Four Models](results/figures/qualitative_comparison.png)
*Figure 1: Axial 64 × 64 mm lung-window CT crops comparing all four models on six representative held-out test cases (green contour = ground-truth nodule, red overlay = model prediction at `p ≥ 0.5`).*

---

## Executive Summary

Detecting pulmonary nodules in 3D chest CT scans is a clinically critical task for early lung cancer screening and a challenging computer vision problem: target nodules can be as small as **3 mm in diameter** and occupy **less than 0.01% of a full CT volume**, while closely resembling blood vessels and pleural structures.

### Key Findings

- **Best Overall Detection & Efficiency — MedNeXt-B (`10.5M` params):** Achieved the highest **approximate CPM of `0.732`**, highest **lesion-level F1 of `0.602`**, and lowest **false-positive rate (`0.92` FPs/scan)** at `p ≥ 0.5`, reaching **90.5% sensitivity at 2.0 FPs/scan** with **21× fewer parameters** than VISTA-3D.
- **Best Voxel-Level Overlap — Fine-Tuned VISTA-3D (`218.0M` params):** Achieved the highest positive-scan **Mean Dice (`0.580`)** and **Mean IoU (`0.485`)**, closely matching MedNeXt-B on detection (**CPM `0.716`**) and outperforming all other models on low-FP operating points (`0.125` and `0.25` FPs/scan).
- **Fastest & Lightest Runtime — Optimized V-Net (`45.7M` params):** Delivered solid baseline performance (**CPM `0.635`**, **Dice `0.496`**) with the fastest inference (**`4.21 s/scan`**) and lowest GPU memory footprint (**`3.51 GB` VRAM**).
- **Architectural Takeaway — Inductive Bias Matters in 3D Medical Imaging:** Training a 62.2M-parameter 3D Vision Transformer (**Swin UNETR**) from scratch on 712 scans produced high raw sensitivity (**81.0%**) but severe false-positive inflation (**19.61 FPs/scan**, **CPM `0.479`**), underscoring the advantage of convolutional inductive bias (MedNeXt-B, V-Net) or large-scale CT pretraining (VISTA-3D) in limited-data 3D regimes.

---

## Benchmark Results

All four models were evaluated on the exact same held-out test split (**LUNA16 Subset 9**: **88 CT scans**, **105 ground-truth nodules**) using identical 1 mm isotropic preprocessing and full-volume sliding-window inference (`96 × 96 × 96` patches, `0.5` overlap).

### Overall Comparison (Held-Out Test Set: Subset 9)

| Model | Training Paradigm | Params (Total) | Peak VRAM | Inference / Scan | Mean Dice (Pos) | Mean IoU (Pos) | Sensitivity @ 0.5 | Precision @ 0.5 | Lesion F1 @ 0.5 | FPs / Scan @ 0.5 | Approx. CPM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MedNeXt-B (`k=3`)** | From scratch (150 ep) | **10.5M** | 4.45 GB | 7.72 s | 0.575 | 0.471 | 76.2% (80/105) | **49.7%** | **0.602** | **0.92** | **0.732** |
| **VISTA-3D** | Fine-tuned foundation (60 ep) | 218.0M | 4.86 GB | 7.92 s | **0.580** | **0.485** | 73.3% (77/105) | 43.8% | 0.548 | 1.13 | 0.716 |
| **V-Net (Optimized)** | From scratch (150 ep) | 45.7M | **3.51 GB** | **4.21 s** | 0.496 | 0.399 | 70.5% (74/105) | 33.8% | 0.457 | 1.65 | 0.635 |
| **Swin UNETR** | From scratch (50 ep) | 62.2M | 6.38 GB | 8.42 s | 0.222 | 0.147 | **81.0%** (85/105) | 4.7% | 0.089 | 19.61 | 0.479 |

### FROC Sensitivity Across Standard LUNA16 Operating Points

The **Competition Performance Metric (CPM)** is the mean sensitivity across seven standard average false-positive rates per scan (`0.125`, `0.25`, `0.5`, `1`, `2`, `4`, `8` FPs/scan).

| Model | 0.125 FP/scan | 0.25 FP/scan | 0.5 FP/scan | 1.0 FP/scan | 2.0 FP/scan | 4.0 FP/scan | 8.0 FP/scan | **Approx. CPM** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MedNeXt-B** | 0.467 | 0.514 | **0.657** | **0.771** | **0.905** | **0.905** | **0.905** | **0.732** |
| **VISTA-3D** | **0.486** | **0.571** | 0.629 | 0.705 | 0.867 | 0.876 | 0.876 | 0.716 |
| **V-Net** | 0.419 | 0.467 | 0.552 | 0.629 | 0.752 | 0.800 | 0.829 | 0.635 |
| **Swin UNETR** | 0.190 | 0.314 | 0.410 | 0.476 | 0.571 | 0.657 | 0.733 | 0.479 |

> *Note on CPM methodology:* Candidates are extracted directly from each model's 3D probability map via connected components (`p ≥ 0.1`, minimum 5 voxels) and matched against mask-derived ground-truth nodules. Because LUNA16's "irrelevant findings" exclusion list is not applied, these approximate CPM scores represent a strict, conservative benchmark across all four models.

<details>
<summary><strong>View Individual FROC Curves (Click to Expand)</strong></summary>

| MedNeXt-B (CPM = 0.732) | VISTA-3D (CPM = 0.716) |
| :---: | :---: |
| ![MedNeXt-B FROC Curve](results/mednext/mednext_froc_curve.png) | ![VISTA-3D FROC Curve](results/vista3d/vista3d_froc_curve.png) |

| V-Net (CPM = 0.635) | Swin UNETR (CPM = 0.479) |
| :---: | :---: |
| ![V-Net FROC Curve](results/vnet/vnet_froc_curve.png) | ![Swin UNETR FROC Curve](results/swinunetr/swinunetr_froc_curve.png) |

</details>

---

## Qualitative Analysis (3D Multi-Planar Inspection)

Beyond aggregate metrics, `select_cases.py` and `visualize_predictions.py` automatically mine test-set predictions to surface clinically informative failure modes and inter-model disagreements, including:

- **Small-nodule recovery:** 6.7 mm nodules missed by V-Net and Swin UNETR that are cleanly recovered by MedNeXt-B and VISTA-3D.
- **Foundation-model advantage:** Edge-case pleural/boundary nodules where VISTA-3D's large-scale CT pretraining enables detection despite subtle contrast.
- **3D anatomical mimics:** High-confidence false positives shared across all models, inspected across **Axial, Coronal, and Sagittal** planes to understand how compact vessel cross-sections or calcified structures mimic true nodules.

![Orthogonal Views of Key Cases](results/figures/orthogonal_views.png)
*Figure 2: Multi-planar (Axial, Coronal, Sagittal) 64 × 64 mm views showing a subtle 6.7 mm nodule recovered only by MedNeXt-B and VISTA-3D (top three rows) alongside a challenging anatomical mimic flagged by all models (bottom three rows).*

---

## Engineering Highlights

A major focus of this project was diagnosing and solving real-world 3D deep learning failure modes rather than relying on off-the-shelf defaults:

1. **Eliminating BatchNorm Distribution Shift in 3D V-Net (`vnet.py`):**
   - Standard `BatchNorm3d` accumulates statistics over class-balanced `96³` training patches (~50% positive) that break down during full-volume CT inference (>99.99% background), causing massive false-positive spikes.
   - Replaced hidden `BatchNorm3d` layers with `InstanceNorm3d` while replacing MONAI's final `OutputTransition` with a 32-channel `5×5×5` block and an unconstrained `1×1×1` logit projection initialized to a ~1% foreground prior (`bias = -4.60`)—avoiding the pitfall of normalizing a single-channel empty lung patch into false positives.

2. **Stabilizing 218M-Parameter Foundation Model Fine-Tuning (`vista3d.py`):**
   - Naive fine-tuning of pretrained VISTA-3D (class 23: *lung tumor*, originally trained on large 30–80 mm tumors at 1.5 mm spacing) collapsed to all-zero predictions due to severe sigmoid saturation (`z ≤ -15`) and hit `float16` overflow (`NaN` loss) mid-training.
   - Built a streamlined `VistaAuto` wrapper that removes MONAI's per-batch `torch.cuda.empty_cache()` GPU stalls, freezes the unused 21.6M-parameter interactive point branch, remaps Hounsfield Units dynamically to match VISTA-3D's pretraining window, and introduces learnable `logit_scale` and `logit_bias`.
   - Applied **two-stage discriminative fine-tuning** (2-epoch encoder freeze to adapt the decoder/head first, followed by `2e-5` encoder LR vs. `1e-4` decoder/head LR) with native **`bfloat16` AMP** on A100 GPUs.

3. **Designing a Small-Lesion Loss & Multi-Scale Supervision (`mednext.py`, `vnet.py`, `vista3d.py`):**
   - Pooled **Batch Soft-Dice** across the full mini-batch (`batch=True`, following nnU-Net) so false positives in negative patches directly penalize the Dice denominator.
   - Paired Batch Soft-Dice with **Focal BCE + Top-K Hard-Example Mining** so millions of easy air voxels do not dilute gradients on 3–5 mm nodules and hard vessel mimics.
   - For **MedNeXt-B**, added **multi-scale deep supervision** across 1 mm, 2 mm, 4 mm, and 8 mm decoder resolutions using **3D max-pooling** on ground-truth masks so tiny nodules never disappear when downsampled.

4. **Leak-Free, Reproducible 3D Data Pipeline (`mask_annotations.py`, `dataset.py`):**
   - Patient-disjoint split across LUNA16's 10 official subsets: **Subsets 0–7 (712 scans) train**, **Subset 8 (88 scans) validation**, **Subset 9 (88 scans) held-out test**.
   - Converts world-coordinate nodule annotations `(coordX, coordY, coordZ, diameter_mm)` into physically accurate 3D spherical masks (`_mask.nii.gz`) respecting each scanner's anisotropic voxel spacing.
   - Standardizes all scans to **RAS orientation**, **1.0 mm³ isotropic spacing**, and **lung HU window `[-1000, 400]` → `[0, 1]`**, using MONAI `PersistentDataset` disk caching to accelerate multi-model experimentation.

---

## Repository Structure

```text
luna16/
├── config.py                   # Automatic local/HPC dataset path resolution
├── mask_annotations.py         # Generates 3D spherical ground-truth masks (.nii.gz) from annotations.csv
├── dataset.py                  # Shared MONAI preprocessing, PersistentDataset cache, and DataLoaders
├── vnet.py                     # Optimized 3D V-Net training script (InstanceNorm + hard-example loss)
├── mednext.py                  # 3D MedNeXt-B (k=3) training script (multi-scale deep supervision)
├── swinunetr.py                # 3D Swin UNETR training script
├── vista3d.py                  # VISTA-3D foundation model fine-tuning & zero-shot evaluation
├── evaluation.py               # Unified sliding-window evaluation (Dice, IoU, HD95, FROC, CPM, VRAM)
├── select_cases.py             # Automated selection of representative hit/miss/FP cases across models
├── visualize_predictions.py    # Generates publication-ready axial & orthogonal 3-plane CT figures
├── *.sbatch                    # Slurm HPC job scripts for preprocessing, training, eval, and visualization
├── requirements.txt            # Python dependencies
├── bundles/vista3d/            # MONAI VISTA-3D bundle configs & ontology metadata
├── evaluationScript/           # Official LUNA16 evaluation reference scripts and annotations
├── models/                     # Saved training histories (*_history.csv); model weights (.pth) gitignored
└── results/
    ├── figures/                # Publication-ready qualitative comparison & orthogonal view figures
    ├── selected_cases.json     # Metadata for automatically selected qualitative cases
    ├── mednext/                # Per-scan metrics, nodule hits, FPs, FROC CSV/PNG, summary.json
    ├── vista3d/
    ├── vnet/
    └── swinunetr/
```

---

## Getting Started

### 1. Environment Setup

```bash
git clone https://github.com/KuokHao/luna16.git
cd luna16
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Prepare the LUNA16 Dataset

Download the [LUNA16 dataset](https://luna16.grand-challenge.org/Download/) (`subset0`–`subset9` and `annotations.csv`). Place the dataset in `sample_data/` (for local runs) or in the parent directory of the repository—`config.py` resolves the path automatically.

Generate 3D binary nodule masks and warm up the preprocessed `PersistentDataset` cache:

```bash
python mask_annotations.py
python dataset.py
```

### 3. Train a Model

Run any of the four training scripts directly (or submit via Slurm using the corresponding `.sbatch` file):

```bash
python mednext.py                # Best overall (MedNeXt-B, 150 epochs)
python vista3d.py finetune       # Fine-tune pretrained VISTA-3D (60 epochs)
python vnet.py                   # Optimized 3D V-Net (150 epochs)
python swinunetr.py              # 3D Swin UNETR (50 epochs)
```

### 4. Evaluate & Generate Figures

Evaluate a trained checkpoint on the held-out test set (Subset 9):

```bash
python evaluation.py --model mednext
python evaluation.py --model vista3d
python evaluation.py --model vnet
python evaluation.py --model swinunetr
```

Automatically select representative clinical cases and render the multi-model comparison figures:

```bash
python select_cases.py
python visualize_predictions.py
```

---

## Tech Stack

- **Deep Learning & Medical Imaging:** PyTorch, MONAI, SimpleITK, ITK, NiBabel
- **Scientific Computing & Visualization:** NumPy, SciPy, Pandas, Matplotlib
- **Compute Infrastructure:** Slurm HPC Cluster (NVIDIA A100 GPUs, `bfloat16` / `float16` Automatic Mixed Precision)

---

## References

- **LUNA16:** Setio et al., *"Validation, comparison, and combination of algorithms for automatic detection of pulmonary nodules in computed tomography images: The LUNA16 challenge,"* Medical Image Analysis (2017).
- **MedNeXt:** Roy et al., *"MedNeXt: Transformer-driven Scaling of ConvNets for Medical Image Segmentation,"* MICCAI (2023).
- **VISTA-3D:** He et al., *"VISTA3D: Versatile Imaging Segmentation and Annotation Model for 3D Computed Tomography,"* NVIDIA / MONAI (2024).
- **V-Net:** Milletari et al., *"V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation,"* 3DV (2016).
- **Swin UNETR:** Hatamizadeh et al., *"Swin UNETR: Swin Transformers for Semantic Segmentation of Brain Tumors in MRI Images,"* BrainLes / MICCAI (2022).
