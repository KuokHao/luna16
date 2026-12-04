"""
Educational & Optimized 3D MedNeXt-B (kernel_size=3) Training Script for LUNA16.

================================================================================
WHY MEDNEXT-B INSTEAD OF SWINUNETR FOR LUNG NODULES? (A Student Guide)
================================================================================
1. Architectural Fit for Tiny 3D Lesions:
   - Vanilla SwinUNETR (feature_size=48) has ~62.2M parameters and ~395 GFLOPs
     per 96x96x96 patch. Most of that compute goes into 3D Shifted-Window
     Self-Attention to model long-range global relationships across organs.
   - Lung nodules in LUNA16 are tiny (3 mm to 30 mm spheres). Detecting them
     depends primarily on sharp local 3D geometry: distinguishing a compact 3D
     sphere (nodule) from an elongated 3D tube (blood vessel) or sheet (pleura).
   - Without pretraining on thousands of CT scans, 62M-parameter 3D Vision
     Transformers struggle to learn crisp local filters from 712 training scans.

2. How MedNeXt-B Combines the Best of Transformers & CNNs (Roy et al., MICCAI 2023):
   - MedNeXt (from DKFZ, the creators of nnU-Net) modernizes the 3D U-Net using
     ConvNeXt / Vision Transformer block design, but implemented purely with
     fast convolutions:
       (a) 3x3x3 Depthwise Convolution (`groups = C`): spatial mixing per channel
           with ~32x-512x fewer parameters than standard dense 3D convolutions.
       (b) GroupNorm (`num_groups = C`): per-channel, per-sample normalization.
           Unlike BatchNorm, it does NOT rely on batch running statistics, so it
           never suffers distribution shift when moving from 50%-positive
           training patches to 99.995%-background full CT scans!
       (c) Inverted Bottleneck 1x1x1 MLP (`C -> R*C -> C` with GELU, where the
           expansion ratio R grows across stages `(2, 3, 4, 4)` in MedNeXt-B):
           replicates the Transformer's high-capacity feed-forward MLP block.
       (d) Residual connections everywhere (including strided conv downsampling
           and transposed-conv upsampling) for smooth gradient flow.
   - Result: MedNeXt-B (`kernel_size=3`) has only ~10.5M parameters (~6x smaller
     than SwinUNETR and ~4.3x smaller than V-Net) while achieving top-tier 3D
     medical segmentation accuracy (see "nnU-Net Revisited", MICCAI 2024).
   - Why `kernel_size=3`? PyTorch/cuDNN has highly optimized native A100 Tensor
     Core kernels for 3x3x3 depthwise 3D convolutions, whereas larger 5x5x5 or
     7x7x7 3D depthwise kernels are much slower in standard PyTorch.

3. Training & Loss Innovations in This Script:
   - Multi-Scale Deep Supervision (`MultiScaleLUNA16Loss`): supervises decoder
     predictions at 1 mm (96^3), 2 mm (48^3), 4 mm (24^3), and 8 mm (12^3) using
     3D Max-Pooling on masks so 3 mm nodules never vanish during downsampling!
   - Batch Soft-Dice + Focal BCE + Top-0.5% Hard-Example Mining: handles the
     extreme class imbalance (~99.9% background lung/air, ~66% empty patches).
   - RetinaNet Prior Bias (-4.60 -> ~1% initial foreground prob): prevents early
     training from predicting 50% nodule probability on millions of air voxels.
   - Native BFloat16 Mixed Precision on A100 GPUs: prevents float16 overflow
     inside inverted-bottleneck `4*C` expansion layers and matches `evaluation.py`.

Usage:
    python mednext.py
    python mednext.py --epochs 150 --lr 1e-3
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.inferers.utils import sliding_window_inference
from monai.metrics.meandice import DiceMetric
from monai.networks.nets.mednext import MedNeXt, create_mednext

# -----------------------------------------------------------------------------
# File Paths & Default Hyperparameters
# -----------------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent
# `evaluation.py --model mednext` automatically looks for `models/mednext_best.pth`.
BEST_MODEL_PATH = ROOT_DIR / "models" / "mednext_best.pth"
HISTORY_CSV_PATH = ROOT_DIR / "models" / "mednext_history.csv"

# Hyperparameters following the official MedNeXt paper (Roy et al., MICCAI 2023):
# - MedNeXt-B (k=3) uses AdamW with initial LR = 1e-3 and weight decay = 3e-5.
# - 150 epochs matches `vnet.py` for a fair from-scratch comparison.
DEFAULT_EPOCHS = 150
WARMUP_EPOCHS = 5
LEARNING_RATE = 1e-3
MIN_LR = 1e-6
WEIGHT_DECAY = 3e-5
GRAD_CLIP_NORM = 1.0

# Validation sliding-window settings (kept identical to `evaluation.py` so
# validation scores accurately predict held-out test set performance).
SW_BATCH_SIZE = 4
SW_OVERLAP = 0.5

# Initial foreground probability for output bias initialization (~1% instead of 50%).
PRIOR_FOREGROUND_PROB = 0.01


# -----------------------------------------------------------------------------
# 1. Architecture Builder (Shared with `evaluation.py`)
# -----------------------------------------------------------------------------

def build_mednext() -> MedNeXt:
    """
    Construct 3D MedNeXt-B (`kernel_size=3`) with Deep Supervision and LUNA16
    output head initialization.

    How MedNeXt-B processes a (B, 1, 96, 96, 96) CT patch:
    - Stem (1x1x1 conv):      (B,   1, 96, 96, 96) -> (B,  32, 96, 96, 96)
    - Encoder Stage 0 (R=2):  2 blocks @ 96^3, then downsample -> (B,  64, 48, 48, 48)
    - Encoder Stage 1 (R=3):  2 blocks @ 48^3, then downsample -> (B, 128, 24, 24, 24)
    - Encoder Stage 2 (R=4):  2 blocks @ 24^3, then downsample -> (B, 256, 12, 12, 12)
    - Encoder Stage 3 (R=4):  2 blocks @ 12^3, then downsample -> (B, 512,  6,  6,  6)
    - Bottleneck      (R=4):  2 blocks @  6^3                  -> (B, 512,  6,  6,  6)
    - Decoder Stages 0..3:    upsample + additive skip connection + 2 MedNeXtBlocks
                              back up through 12^3 -> 24^3 -> 48^3 -> 96^3.
    - Final Head (`out_0`):   1x1x1 projection (32 -> 1 raw logit channel).

    Behavior of `deep_supervision=True` in MONAI's MedNeXt:
    - During `model.train()`: returns a 5-tuple of logits ordered finest -> coarsest:
          (out_96, out_48, out_24, out_12, out_6)
      so intermediate decoder layers receive direct gradient supervision.
    - During `model.eval()`:  automatically returns ONLY `out_96` as a single tensor
      of shape (B, 1, 96, 96, 96), so `sliding_window_inference` in both
      `validate()` and `evaluation.py` works seamlessly without any wrapper!
    """
    model = create_mednext(
        variant="B",
        spatial_dims=3,
        in_channels=1,
        out_channels=1,
        kernel_size=3,
        deep_supervision=True,
    )

    # --- RetinaNet-Style Foreground Prior Initialization ---
    # By default, output biases start near 0 (`sigmoid(0) = 0.50`), and summing
    # residual blocks across encoder/decoder stages gives feature variance > 1,
    # causing random untrained hotspots up to p ~ 0.7 on empty air voxels.
    # Scaling final 1x1x1 head weights gently (`std=0.01`, non-zero so Step 1
    # gradients still flow cleanly into the decoder!) and setting bias to
    # `-log((1 - p) / p) = -4.60` anchors initial predictions tightly near p = 0.01.
    prior_bias = -math.log((1.0 - PRIOR_FOREGROUND_PROB) / PRIOR_FOREGROUND_PROB)
    nn.init.normal_(model.out_0.conv_out.weight, mean=0.0, std=0.01)
    if model.out_0.conv_out.bias is not None:
        nn.init.constant_(model.out_0.conv_out.bias, prior_bias)

    if hasattr(model, "out_blocks"):
        for ds_head in model.out_blocks:
            nn.init.normal_(ds_head.conv_out.weight, mean=0.0, std=0.01)
            if ds_head.conv_out.bias is not None:
                nn.init.constant_(ds_head.conv_out.bias, prior_bias)

        # `model.out_blocks[0]` sits directly on the 6x6x6 bottleneck where
        # 1 voxel = 16x16x16 mm. Because LUNA16 nodules can be as small as 3 mm,
        # supervising at 16 mm resolution is too coarse (nnU-Net also assigns
        # weight 0 to the lowest bottleneck scale). We freeze those 513 unused
        # head parameters so every trainable parameter receives active gradients.
        for param in model.out_blocks[0].parameters():
            param.requires_grad = False

    return model


# -----------------------------------------------------------------------------
# 2. Loss Function: Multi-Scale Batch Soft-Dice + Focal / Top-K Hard-Example BCE
# -----------------------------------------------------------------------------

class LUNA16SingleScaleLoss(nn.Module):
    """
    Single-scale loss tailored for extreme 3D foreground/background imbalance.

    Why standard `DiceCELoss(batch=False)` fails on LUNA16 (as seen in SwinUNETR):
    1. Empty-Patch Trap:
       ~32% of LUNA16 scans have zero nodules, and `RandCropByPosNegLabeld` samples
       50% negative patches even on positive scans — so ~66% of training patches
       contain ZERO nodule voxels. Computing Dice per-patch (`batch=False`) produces
       meaningless 0/0 -> 1.0 loss jumps on empty patches and weak false-positive
       penalties, causing SwinUNETR's 1,193 false positives on the test set!
       -> Fix: **Batch Soft-Dice** pools intersection and denominator across ALL 8
          patches in the mini-batch (`batch=True`, as in nnU-Net). False positives
          on negative patches directly inflate `pred_sum_sq` in the shared
          denominator and are strongly penalized.
    2. Background Dilution:
       A 4 mm nodule occupies ~33 voxels inside a 96x96x96 = 884,736-voxel patch
       (0.0037% of voxels!). Standard mean Cross-Entropy averages over 99.996%
       easy air voxels, washing out gradients on tiny nodules and vessel mimics.
       -> Fix: Combine **Focal BCE** (down-weights easy air voxels by `(1 - p_t)^2`)
          with **Top-K Online Hard Example Mining** (averages BCE over only the
          hardest 0.5% of voxels in the batch — i.e., missed nodules + hard vessels).
    """

    def __init__(
        self,
        gamma: float = 2.0,
        topk_ratio: float = 0.005,
        base_empty_ref_voxels: float = 100.0,
        smooth: float = 1e-5,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.topk_ratio = topk_ratio
        self.base_empty_ref_voxels = base_empty_ref_voxels
        self.smooth = smooth

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        downsample_stride: int = 1,
    ) -> torch.Tensor:
        # Always cast to float32 outside AMP autocast so `sum()` over millions of
        # voxels and `sigmoid` / `log` never overflow or underflow in reduced precision.
        logits_f32 = logits.float()
        targets_f32 = targets.float()
        probs = torch.sigmoid(logits_f32)

        # --- Part A: Batch Soft-Dice (Squared-Pred formulation) ---
        target_sum_sq = (targets_f32 * targets_f32).sum()
        pred_sum_sq = (probs * probs).sum()

        if target_sum_sq > 0:
            intersection = (probs * targets_f32).sum()
            batch_dice = (2.0 * intersection + self.smooth) / (
                pred_sum_sq + target_sum_sq + self.smooth
            )
            dice_loss = 1.0 - batch_dice
        else:
            # Rare case (~10% of batches) where both sampled scans had 0 nodules:
            # smoothly penalize any predicted foreground mass (0.0 loss if clean,
            # approaching 1.0 if false positives appear). Scale reference volume
            # by `1 / stride^3` so coarser deep-supervision maps stay calibrated.
            scaled_ref = max(1.0, self.base_empty_ref_voxels / (downsample_stride ** 3))
            dice_loss = pred_sum_sq / (pred_sum_sq + scaled_ref)

        # --- Part B: Focal BCE + Top-0.5% Hard-Example BCE ---
        bce = F.binary_cross_entropy_with_logits(logits_f32, targets_f32, reduction="none")
        p_t = probs * targets_f32 + (1.0 - probs) * (1.0 - targets_f32)
        focal_bce = ((1.0 - p_t) ** self.gamma) * bce

        flat_bce = bce.reshape(-1)
        k = max(1, int(self.topk_ratio * flat_bce.numel()))
        topk_bce, _ = torch.topk(flat_bce, k=k, sorted=False)

        voxel_loss = 0.5 * focal_bce.mean() + 0.5 * topk_bce.mean()
        return dice_loss + voxel_loss


class MultiScaleLUNA16Loss(nn.Module):
    """
    Deep Supervision wrapper across MedNeXt's multi-resolution decoder outputs.

    How Deep Supervision works (and a critical trick for small lung nodules):
    - In `train()` mode, MedNeXt outputs predictions at 5 decoder scales:
          Scale 0: 96x96x96 (stride 1,  1 mm voxels) -> weight = 1.0   (8/15 = 53.3%)
          Scale 1: 48x48x48 (stride 2,  2 mm voxels) -> weight = 0.5   (4/15 = 26.7%)
          Scale 2: 24x24x24 (stride 4,  4 mm voxels) -> weight = 0.25  (2/15 = 13.3%)
          Scale 3: 12x12x12 (stride 8,  8 mm voxels) -> weight = 0.125 (1/15 =  6.7%)
          Scale 4:  6x6x6   (stride 16, 16 mm voxels) -> skipped (weight = 0.0)
    - CRITICAL NODULE DETAIL: Why we downsample `targets` with `F.max_pool3d`
      instead of `F.interpolate(..., mode="nearest")`:
      Nearest-neighbor interpolation subsamples every 4th or 8th voxel index.
      A tiny 3 mm nodule (3x3x3 voxels) sitting between grid lines gets completely
      skipped and becomes ALL ZEROS at 24^3 and 12^3, teaching deeper layers to
      ignore small nodules! `F.max_pool3d` guarantees that if ANY voxel inside an
      s x s x s block is part of a nodule, that coarse cell stays positive (1.0).
      Meanwhile, at test time only Scale 0 (96^3, un-pooled 1 mm GT) is used, so
      final predicted boundaries remain sharp to the exact 1 mm voxel!
    """

    def __init__(self) -> None:
        super().__init__()
        self.base_loss = LUNA16SingleScaleLoss()
        # Relative weights [1, 1/2, 1/4, 1/8] normalized to sum to 1.0:
        raw_weights = (1.0, 0.5, 0.25, 0.125)
        weight_sum = sum(raw_weights)
        self.ds_weights = tuple(w / weight_sum for w in raw_weights)

    def forward(
        self,
        outputs: torch.Tensor | Sequence[torch.Tensor],
        targets: torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(outputs, torch.Tensor):
            return self.base_loss(outputs, targets, downsample_stride=1)

        targets_f32 = targets.float()
        total_loss = torch.zeros((), device=targets.device, dtype=torch.float32)

        for scale_idx, weight in enumerate(self.ds_weights):
            pred_scale = outputs[scale_idx]
            stride = 2 ** scale_idx  # 1, 2, 4, 8

            if stride == 1:
                target_scale = targets_f32
            else:
                # 3D Max-Pooling preserves tiny 3-5 mm nodules at coarser scales.
                target_scale = F.max_pool3d(targets_f32, kernel_size=stride, stride=stride)

            scale_loss = self.base_loss(
                pred_scale, target_scale, downsample_stride=stride
            )
            total_loss = total_loss + weight * scale_loss

        return total_loss


# -----------------------------------------------------------------------------
# 3. Fast On-the-Fly GPU 3D Augmentations
# -----------------------------------------------------------------------------

def augment_batch_gpu(
    inputs: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Apply fast 3D augmentations directly on the GPU tensor `(B, 1, 96, 96, 96)`.

    Why do these on GPU instead of inside `dataset.py`?
    - `dataset.py` caches deterministic preprocessing in `monai_cache` and is
      shared across all models. Adding GPU transforms here leaves the disk cache
      100% intact and runs in < 1 ms on an A100 GPU!
    - `dataset.py` only flips axes 0 and 1 and rotates within the axial XY plane.
      Adding Z-axis flips and 90-degree coronal/sagittal rotations makes our 1 mm
      isotropic patches truly 3D rotation-invariant, helping MedNeXt distinguish
      spherical nodules from vessels running at any 3D angle.
    - Mild intensity scaling/shifting + Gaussian noise simulates scanner-to-scanner
      Hounsfield Unit calibration differences without leaving the [0, 1] range.
    """
    # 1. Random flip along Z axis (dim=4; dataset.py already flips dims 2 and 3).
    if torch.rand(1).item() < 0.5:
        inputs = torch.flip(inputs, dims=[4])
        labels = torch.flip(labels, dims=[4])

    # 2. Random 90-degree 3D rotations across the XZ and YZ planes.
    if torch.rand(1).item() < 0.5:
        k = int(torch.randint(1, 4, (1,)).item())
        inputs = torch.rot90(inputs, k=k, dims=(2, 4))
        labels = torch.rot90(labels, k=k, dims=(2, 4))

    if torch.rand(1).item() < 0.5:
        k = int(torch.randint(1, 4, (1,)).item())
        inputs = torch.rot90(inputs, k=k, dims=(3, 4))
        labels = torch.rot90(labels, k=k, dims=(3, 4))

    # 3. Mild per-patch CT intensity jitter + slight Gaussian sensor noise.
    if torch.rand(1).item() < 0.5:
        batch_size = inputs.shape[0]
        scale = torch.empty((batch_size, 1, 1, 1, 1), device=inputs.device).uniform_(0.92, 1.08)
        shift = torch.empty((batch_size, 1, 1, 1, 1), device=inputs.device).uniform_(-0.04, 0.04)
        noise = torch.randn_like(inputs) * 0.01
        inputs = torch.clamp(inputs * scale + shift + noise, 0.0, 1.0)

    return inputs, labels


# -----------------------------------------------------------------------------
# 4. Optimizer (AdamW) & Learning Rate Schedule (Warmup + Cosine Decay)
# -----------------------------------------------------------------------------

def build_optimizer_and_scheduler(
    model: nn.Module,
    max_epochs: int,
    lr: float = LEARNING_RATE,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    """
    Configure AdamW + Linear Warmup -> Cosine Annealing LR schedule.

    Two important best practices for ConvNeXt / MedNeXt architectures:
    1. Decoupled Weight Decay Exclusions:
       Only apply L2 weight decay to multi-dimensional convolution weights
       (`p.ndim >= 2`). Never decay 1D GroupNorm scale/shift parameters or biases
       (`p.ndim < 2`), because shrinking normalization scales hurts feature variance.
    2. Linear Warmup + Cosine Decay:
       Warming up LR from `0.1 * lr` -> `lr` over the first 5 epochs lets AdamW's
       second-moment variance estimates (`v_t`) stabilize before taking full `1e-3`
       steps. Cosine decay then smoothly lowers LR to `1e-6` so segmentation
       boundaries settle cleanly in late epochs instead of oscillating.
    """
    decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": WEIGHT_DECAY},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )

    warmup_epochs = min(WARMUP_EPOCHS, max(1, max_epochs // 5))
    cosine_epochs = max(1, max_epochs - warmup_epochs)

    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cosine_epochs, eta_min=MIN_LR
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
    )
    return optimizer, scheduler


# -----------------------------------------------------------------------------
# 5. Full-Volume Validation (Aligned with `evaluation.py`)
# -----------------------------------------------------------------------------

def validate(
    model: nn.Module,
    val_loader: torch.utils.data.DataLoader,
    patch_size: tuple[int, int, int],
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> dict[str, float]:
    """
    Run sliding-window inference across all 88 full validation CT scans (Subset 8).

    Why we match `evaluation.py` here:
    - Uses `overlap=0.5` and `mode="gaussian"` (center voxels of each 96^3 window
      are weighted higher than border voxels, eliminating boxy patch seams).
    - Casts logits to `float32` outside `autocast` before `sigmoid`.
    - Tracks BOTH:
        1. `pos_dice`: Mean per-scan Dice on scans that actually have nodules
           (matches `mean_dice_pos_scans` in `evaluation.py`).
        2. `global_dice` & `neg_fp_voxels`: Volumetric Dice across ALL 88 scans
           (including empty scans). A model that predicts lots of false positives
           on healthy scans gets penalized in `global_dice`, so our checkpoint
           `selection_score = 0.7 * pos_dice + 0.3 * global_dice` picks the model
           with high sensitivity AND low false-positive rate (high CPM / F1).
    """
    model.eval()
    dice_metric = DiceMetric(include_background=True, reduction="none")

    pos_scan_dices: list[float] = []
    neg_scan_fp_voxels: list[float] = []
    total_intersection = 0.0
    total_pred_voxels = 0.0
    total_gt_voxels = 0.0

    with torch.no_grad():
        for val_data in val_loader:
            val_inputs = val_data["image"].to(device, non_blocking=True)
            val_labels = val_data["label"].to(device, non_blocking=True)

            # Because `model.eval()` is active, MedNeXt automatically disables deep
            # supervision and returns a single full-resolution logit tensor.
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                val_logits = sliding_window_inference(
                    inputs=val_inputs,
                    roi_size=patch_size,
                    sw_batch_size=SW_BATCH_SIZE,
                    predictor=model,
                    overlap=SW_OVERLAP,
                    mode="gaussian",
                )

            if not isinstance(val_logits, torch.Tensor):
                raise TypeError("MedNeXt sliding-window inference must return a tensor")

            val_probs = torch.sigmoid(val_logits.float())
            val_preds = (val_probs >= 0.5).float()

            gt_voxels = float(val_labels.sum().item())
            pred_voxels = float(val_preds.sum().item())
            inter_voxels = float((val_preds * val_labels).sum().item())

            total_intersection += inter_voxels
            total_pred_voxels += pred_voxels
            total_gt_voxels += gt_voxels

            if gt_voxels > 0:
                scan_dice = float(
                    cast(torch.Tensor, dice_metric(y_pred=val_preds, y=val_labels)).item()
                )
                pos_scan_dices.append(scan_dice)
            else:
                neg_scan_fp_voxels.append(pred_voxels)

    pos_dice = float(np.mean(pos_scan_dices)) if pos_scan_dices else 0.0
    denom = total_pred_voxels + total_gt_voxels
    global_dice = (2.0 * total_intersection / denom) if denom > 0 else 0.0
    neg_fp_voxels = float(np.mean(neg_scan_fp_voxels)) if neg_scan_fp_voxels else 0.0
    selection_score = 0.7 * pos_dice + 0.3 * global_dice

    return {
        "pos_dice": pos_dice,
        "global_dice": global_dice,
        "neg_fp_voxels": neg_fp_voxels,
        "selection_score": selection_score,
    }


def should_validate(epoch_idx: int, max_epochs: int) -> bool:
    """
    Smart validation schedule to save GPU cluster hours:
    - Validate at Epoch 2 as an early sanity check that everything works end-to-end.
    - Validate every 4 epochs during the first 40% of training (while the model is
      still warming up and far from its final peak).
    - Validate every 2 epochs in the remaining 60% of training (plus the final epoch)
      so we don't miss the best checkpoint.
    """
    epoch_num = epoch_idx + 1
    if epoch_num == 2 or epoch_num == max_epochs:
        return True
    early_cutoff = int(0.4 * max_epochs)
    interval = 4 if epoch_num <= early_cutoff else 2
    return (epoch_num % interval) == 0


# -----------------------------------------------------------------------------
# 6. Main Training Loop
# -----------------------------------------------------------------------------

def train(max_epochs: int = DEFAULT_EPOCHS, lr: float = LEARNING_RATE) -> None:
    # Lazy-import `dataset.py` inside `train()` so that when `evaluation.py` runs
    # `from mednext import build_mednext`, it does NOT spin up training DataLoader
    # worker processes unnecessarily.
    from dataset import PATCH_SIZE, train_loader, val_loader

    if len(train_loader) == 0 or len(val_loader) == 0:
        raise RuntimeError(
            "train_loader or val_loader is empty. Generate masks for subsets 0-8 before training."
        )

    # Fix random seeds for reproducible training runs.
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    # Prefer `bfloat16` on A100 GPUs:
    # - `float16` overflows to `inf`/`NaN` above 65,504, which easily happens inside
    #   4x-expanded inverted bottleneck channels.
    # - `bfloat16` has the same huge dynamic range as `float32` (~3.4e38), needs no
    #   GradScaler, and matches `evaluation.py`'s exact inference precision!
    use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    if use_amp:
        # Since every training batch has a fixed (8, 1, 96, 96, 96) shape,
        # `cudnn.benchmark = True` profiles and selects the fastest 3D depthwise
        # convolution algorithm on your GPU once at Step 1.
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    model = build_mednext().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"MedNeXt-B (k=3) initialized on {device} | "
        f"Params: {total_params / 1e6:.2f}M total ({trainable_params / 1e6:.2f}M trainable) | "
        f"AMP: {amp_dtype if use_amp else 'disabled'}"
    )

    loss_function = MultiScaleLUNA16Loss()
    optimizer, scheduler = build_optimizer_and_scheduler(model, max_epochs=max_epochs, lr=lr)
    # GradScaler is only needed for `float16` (on older GPUs without `bfloat16`).
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))

    BEST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    history_rows: list[dict] = []
    best_score = -1.0
    best_pos_dice = 0.0
    train_start = time.perf_counter()

    for epoch in range(max_epochs):
        model.train()
        epoch_loss = 0.0
        valid_steps = 0
        epoch_start = time.perf_counter()

        for batch_data in train_loader:
            # `train_loader` yields 2 scans * 4 patches = (8, 1, 96, 96, 96) per step.
            inputs = batch_data["image"].to(device, non_blocking=True)
            labels = batch_data["label"].to(device, non_blocking=True)

            inputs, labels = augment_batch_gpu(inputs, labels)
            # `set_to_none=True` avoids writing zeros to gradient buffers (faster & less VRAM).
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                # Returns 5-tuple of multi-scale logits: (96^3, 48^3, 24^3, 12^3, 6^3).
                outputs = model(inputs)

            # Compute multi-scale loss in float32 outside autocast for numerical safety.
            loss = loss_function(outputs, labels)
            if not torch.isfinite(loss):
                print(f"  [Warning] Skipping non-finite loss at epoch {epoch + 1}")
                optimizer.zero_grad(set_to_none=True)
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            # Gradient clipping prevents sudden gradient spikes from rare outlier scans.
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_NORM)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += float(loss.item())
            valid_steps += 1

        scheduler.step()
        avg_loss = epoch_loss / max(1, valid_steps)
        current_lr = scheduler.get_last_lr()[0]
        epoch_sec = time.perf_counter() - epoch_start

        print(
            f"Epoch [{epoch + 1:3d}/{max_epochs}] | "
            f"Loss: {avg_loss:.4f} | LR: {current_lr:.6f} | Time: {epoch_sec:.1f}s"
        )

        row: dict[str, float | int | str] = {
            "epoch": epoch + 1,
            "train_loss": round(avg_loss, 6),
            "lr": round(current_lr, 8),
            "val_pos_dice": "",
            "val_global_dice": "",
            "val_neg_fp_voxels": "",
            "val_selection_score": "",
        }

        if should_validate(epoch, max_epochs):
            val_start = time.perf_counter()
            val_metrics = validate(
                model, val_loader, PATCH_SIZE, device, use_amp, amp_dtype
            )
            val_sec = time.perf_counter() - val_start

            pos_dice = val_metrics["pos_dice"]
            global_dice = val_metrics["global_dice"]
            neg_fp = val_metrics["neg_fp_voxels"]
            score = val_metrics["selection_score"]

            print(
                f"  -> Val Pos-Scan Dice: {pos_dice:.4f} | "
                f"Global Dice: {global_dice:.4f} | "
                f"Neg-Scan FP Voxels: {neg_fp:.1f} | "
                f"Score: {score:.4f} ({val_sec:.1f}s)"
            )

            row.update({
                "val_pos_dice": round(pos_dice, 6),
                "val_global_dice": round(global_dice, 6),
                "val_neg_fp_voxels": round(neg_fp, 2),
                "val_selection_score": round(score, 6),
            })

            if score > best_score:
                best_score = score
                best_pos_dice = pos_dice
                # Save raw `state_dict` so `evaluation.py` loads it cleanly with `weights_only=True`.
                torch.save(model.state_dict(), BEST_MODEL_PATH)
                print(
                    f"  [*] Saved new best MedNeXt-B to {BEST_MODEL_PATH} "
                    f"(Score: {best_score:.4f}, Pos-Scan Dice: {best_pos_dice:.4f})"
                )

        # Save training history CSV after every epoch so you can plot learning curves
        # even while the SLURM job is still running.
        history_rows.append(row)
        with open(HISTORY_CSV_PATH, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerows(history_rows)

    total_hours = (time.perf_counter() - train_start) / 3600.0
    print(
        f"Training complete in {total_hours:.2f} h | "
        f"Best Score: {best_score:.4f} | Best Val Pos-Scan Dice: {best_pos_dice:.4f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train 3D MedNeXt-B (kernel_size=3) on LUNA16 lung nodules."
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    args = parser.parse_args()

    train(max_epochs=args.epochs, lr=args.lr)
