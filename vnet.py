"""
Optimized 3D V-Net training script for LUNA16 lung nodule segmentation.

Key design choices tailored for LUNA16 (and why naive V-Net setups struggle):
1. InstanceNorm3d + Clean 32-Channel Output Head (`build_vnet`):
   - Standard V-Net uses BatchNorm3d, whose running statistics shift heavily
     between 50%-positive training patches (96^3) and 99.995%-background full
     CT scans (~350^3), triggering thousands of false positives at test time.
   - Naive replacement of ALL BatchNorm3d layers in MONAI's VNet has a hidden
     trap: MONAI's `OutputTransition` squeezes 32 -> 1 channel *before* norm
     and ELU. Putting InstanceNorm3d(1) on a 1-channel map forces every empty
     lung patch to zero mean / unit variance, guaranteeing false positives!
   - We replace hidden BatchNorm3d layers with InstanceNorm3d and replace
     `out_tr` with a 32-channel 5x5x5 conv block + unconstrained 1x1x1 logit
     projection initialized to a ~1% foreground prior (bias = -4.60).

2. Batch Soft-Dice + Hard-Example (Top-K / Focal) Loss (`LUNA16NoduleLoss`):
   - In LUNA16, ~66% of sampled patches contain zero nodule voxels. Per-patch
     Dice (`batch=False`) produces bogus ~1.0 loss on empty patches and weak
     false-positive gradients.
   - Pooling Soft-Dice across the entire 8-patch mini-batch (`batch=True`, as
     in nnU-Net) forces false positives in negative patches to compete directly
     against true nodule volume in the denominator.
   - Combining Batch Soft-Dice with Top-K Hard-Example BCE + Focal modulation
     prevents 99.9% easy air voxels from diluting gradients on tiny 3-5 mm
     nodules and hard vessel mimics.

3. 3D Isotropic GPU Augmentations + Linear Warmup & Cosine Decay:
   - Adds Z-axis flips, full 3D 90-degree plane rotations, and light CT HU
     jitter directly on GPU without invalidating `dataset.py`'s disk cache.
   - Validation matches `evaluation.py` (Gaussian overlap=0.5, float32 sigmoid
     outside autocast) and tracks both positive-scan Dice and negative-scan FPs.

Usage:
    python vnet.py
"""

import argparse
import csv
import math
import time
from pathlib import Path
from typing import cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.inferers.utils import sliding_window_inference
from monai.metrics.meandice import DiceMetric
from monai.networks.nets.vnet import VNet

# Paths saved/used by evaluation.py
ROOT_DIR = Path(__file__).resolve().parent
BEST_MODEL_PATH = ROOT_DIR / "models" / "vnet_best.pth"
HISTORY_CSV_PATH = ROOT_DIR / "models" / "vnet_history.csv"

# Default training hyperparameters
DEFAULT_EPOCHS = 150
WARMUP_EPOCHS = 5
LEARNING_RATE = 3e-4
MIN_LR = 1e-6
WEIGHT_DECAY = 1e-4
GRAD_CLIP_NORM = 1.0
SW_BATCH_SIZE = 4
SW_OVERLAP = 0.5
PRIOR_FOREGROUND_PROB = 0.01


# -----------------------------------------------------------------------------
# Architecture Builder (Shared with evaluation.py)
# -----------------------------------------------------------------------------

def replace_bn_with_in(module: nn.Module) -> None:
    """
    Recursively swap multi-channel BatchNorm3d -> InstanceNorm3d(affine=True).

    InstanceNorm normalizes each 3D feature map per-sample rather than relying
    on batch running statistics, eliminating distribution shift when moving from
    class-balanced 96^3 training crops to full-volume sliding-window inference.
    """
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm3d):
            if child.num_features > 1:
                setattr(module, name, nn.InstanceNorm3d(child.num_features, affine=True))
            else:
                # Never apply spatial InstanceNorm to a 1-channel logit map!
                setattr(module, name, nn.Identity())
        else:
            replace_bn_with_in(child)


def build_vnet() -> nn.Module:
    """
    Construct the LUNA16-optimized 3D V-Net architecture.

    Important: `evaluation.py` imports and calls this exact function so that
    training and evaluation architectures are guaranteed to stay in sync.
    """
    model = VNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=1,
        act=("elu", {"inplace": True}),
        dropout_prob_down=0.1,
        dropout_prob_up=(0.1, 0.1),
        bias=False,
    )

    # 1. Swap encoder/decoder BatchNorm3d layers to InstanceNorm3d.
    replace_bn_with_in(model)

    # 2. Replace MONAI's OutputTransition (`model.out_tr`).
    # MONAI's default OutputTransition projects 32 -> 1 channel *before* norm
    # and ELU. Keeping 32 channels through the 5x5x5 refinement block and
    # projecting to 1 raw unconstrained logit at the very end allows empty
    # background patches to output clean negative logits (e.g. -10) everywhere.
    first_out_conv = next(m for m in model.out_tr.modules() if isinstance(m, nn.Conv3d))
    head_channels = first_out_conv.in_channels  # 32 in standard VNet

    final_conv = nn.Conv3d(head_channels, 1, kernel_size=1, bias=True)
    # RetinaNet-style prior bias initialization: start initial foreground
    # probability near ~0.01 instead of 0.50 so early steps don't flood
    # millions of background lung voxels with false positives.
    prior_bias = -math.log((1.0 - PRIOR_FOREGROUND_PROB) / PRIOR_FOREGROUND_PROB)
    nn.init.constant_(final_conv.bias, prior_bias)

    model.out_tr = nn.Sequential(
        nn.Conv3d(head_channels, head_channels, kernel_size=5, padding=2, bias=False),
        nn.InstanceNorm3d(head_channels, affine=True),
        nn.ELU(inplace=True),
        final_conv,
    )

    return model


# -----------------------------------------------------------------------------
# Loss Function: Batch Soft-Dice + Hard-Example (Top-K & Focal) BCE
# -----------------------------------------------------------------------------

class LUNA16NoduleLoss(nn.Module):
    """
    Composite loss designed for extreme 3D class imbalance in LUNA16 CT scans.

    Combines two complementary terms (computed in float32 for AMP stability):
    1. Batch Soft-Dice (`squared_pred=True`):
       Sums intersection and denominator across ALL patches in the mini-batch
       (like nnU-Net) so false positives on negative patches are penalized
       directly against true nodule voxels. If an entire batch has 0 GT nodule
       voxels, smoothly penalizes false-positive probability mass instead of
       returning a noisy `1.0` empty-patch Dice loss.
    2. Top-K Hard-Example BCE + Focal BCE:
       99.9% of CT voxels are easy air/parenchyma, which dilutes standard mean
       BCE by ~1000x. Mining the hardest `topk_ratio` (0.5%) voxels focuses
       voxelwise gradients directly on small 3-5 mm nodules and pulmonary
       vessels (the #1 false-positive source in LUNA16).
    """

    def __init__(
        self,
        gamma: float = 2.0,
        topk_ratio: float = 0.005,
        empty_ref_voxels: float = 100.0,
        smooth: float = 1e-5,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.topk_ratio = topk_ratio
        self.empty_ref_voxels = empty_ref_voxels
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Always compute loss in float32 outside float16 overflow/saturation limits.
        logits_f32 = logits.float()
        targets_f32 = targets.float()
        probs = torch.sigmoid(logits_f32)

        # --- Term 1: Batch Soft-Dice (pooled across all patches in batch) ---
        target_sum_sq = (targets_f32 * targets_f32).sum()
        pred_sum_sq = (probs * probs).sum()

        if target_sum_sq > 0:
            intersection = (probs * targets_f32).sum()
            batch_dice = (2.0 * intersection + self.smooth) / (
                pred_sum_sq + target_sum_sq + self.smooth
            )
            dice_loss = 1.0 - batch_dice
        else:
            # All-negative batch (~10% of steps when 2 nodule-free scans pair up):
            # equals 0.0 when clean and approaches 1.0 smoothly if FPs appear.
            dice_loss = pred_sum_sq / (pred_sum_sq + self.empty_ref_voxels)

        # --- Term 2: Focal BCE + Online Hard Example Mining (Top-K BCE) ---
        bce = F.binary_cross_entropy_with_logits(logits_f32, targets_f32, reduction="none")
        p_t = probs * targets_f32 + (1.0 - probs) * (1.0 - targets_f32)
        focal_bce = ((1.0 - p_t) ** self.gamma) * bce

        # Mine the hardest 0.5% of voxels across the batch (missed small nodules + vessels).
        flat_bce = bce.reshape(-1)
        k = max(1, int(self.topk_ratio * flat_bce.numel()))
        topk_bce, _ = torch.topk(flat_bce, k=k, sorted=False)

        voxel_loss = 0.5 * focal_bce.mean() + 0.5 * topk_bce.mean()
        return dice_loss + voxel_loss


# -----------------------------------------------------------------------------
# On-the-Fly GPU Augmentations & Optimizer Setup
# -----------------------------------------------------------------------------

def augment_batch_gpu(
    inputs: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fast 3D isotropic augmentations on GPU that complement `dataset.py` without
    invalidating the PersistentDataset disk cache (`monai_cache`).

    - Adds Z-axis flips and 3D plane rotations (coronal/sagittal 90-deg turns)
      so tubular vessels in any 3D orientation are distinguished from spheres.
    - Applies mild CT intensity scaling/shifting + Gaussian noise (clamped to
      [0, 1] to match `ScaleIntensityRanged` in `val_transforms`).
    """
    # 1. Random flip along the remaining spatial axis (dim=4; dataset.py flips 2 & 3).
    if torch.rand(1).item() < 0.5:
        inputs = torch.flip(inputs, dims=[4])
        labels = torch.flip(labels, dims=[4])

    # 2. Random 90-degree rotations involving the Z plane so all 3 axes are isotropic.
    if torch.rand(1).item() < 0.5:
        k = int(torch.randint(1, 4, (1,)).item())
        inputs = torch.rot90(inputs, k=k, dims=(2, 4))
        labels = torch.rot90(labels, k=k, dims=(2, 4))

    if torch.rand(1).item() < 0.5:
        k = int(torch.randint(1, 4, (1,)).item())
        inputs = torch.rot90(inputs, k=k, dims=(3, 4))
        labels = torch.rot90(labels, k=k, dims=(3, 4))

    # 3. Mild per-patch CT intensity jitter (applied only to non-zero foreground/lung).
    if torch.rand(1).item() < 0.5:
        B = inputs.shape[0]
        scale = torch.empty((B, 1, 1, 1, 1), device=inputs.device).uniform_(0.92, 1.08)
        shift = torch.empty((B, 1, 1, 1, 1), device=inputs.device).uniform_(-0.04, 0.04)
        noise = torch.randn_like(inputs) * 0.01
        inputs = torch.clamp(inputs * scale + shift + noise, 0.0, 1.0)

    return inputs, labels


def build_optimizer_and_scheduler(
    model: nn.Module,
    max_epochs: int,
    lr: float = LEARNING_RATE,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    """
    Create AdamW (skipping weight decay on 1D norm/bias tensors) + Linear Warmup
    followed by Cosine Annealing decay.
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
# Validation Loop (Matches evaluation.py Inference Pipeline)
# -----------------------------------------------------------------------------

def validate(
    model: nn.Module,
    val_loader: torch.utils.data.DataLoader,
    patch_size: tuple[int, int, int],
    device: torch.device,
    use_amp: bool,
) -> dict[str, float]:
    """
    Evaluate on full validation CT scans using the exact same inference settings
    as `evaluation.py` (Gaussian sliding window, float32 sigmoid outside autocast).

    Returns:
        - `pos_dice`: Mean per-scan Dice over positive scans (matches evaluation.py).
        - `global_dice`: Volumetric Dice pooled across ALL validation scans
          (including false-positive voxels on nodule-free scans).
        - `neg_fp_voxels`: Average false-positive voxels per nodule-free scan.
        - `selection_score`: 0.7 * pos_dice + 0.3 * global_dice (prioritizes
          per-scan small-nodule segmentation while penalizing FPs on empty scans).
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

            with torch.amp.autocast("cuda", enabled=use_amp):
                val_logits = sliding_window_inference(
                    inputs=val_inputs,
                    roi_size=patch_size,
                    sw_batch_size=SW_BATCH_SIZE,
                    predictor=model,
                    overlap=SW_OVERLAP,
                    mode="gaussian",
                )

            if not isinstance(val_logits, torch.Tensor):
                raise TypeError("VNet sliding-window inference must return a tensor")

            # Exit autocast and cast to float32 BEFORE sigmoid (matches evaluation.py).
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


# -----------------------------------------------------------------------------
# Main Training Pipeline
# -----------------------------------------------------------------------------

def should_validate(epoch_idx: int, max_epochs: int) -> bool:
    """
    Validate at Epoch 2 (sanity check), every 4 epochs in the first 40% of
    training to save cluster hours, and every 2 epochs afterward when peak
    checkpoints occur (plus always on the final epoch).
    """
    epoch_num = epoch_idx + 1
    if epoch_num == 2 or epoch_num == max_epochs:
        return True
    early_cutoff = int(0.4 * max_epochs)
    interval = 4 if epoch_num <= early_cutoff else 2
    return (epoch_num % interval) == 0


def train(max_epochs: int = DEFAULT_EPOCHS, lr: float = LEARNING_RATE) -> None:
    # Import data loaders inside train() so `from vnet import build_vnet` in
    # evaluation.py stays lightweight and side-effect-free.
    from dataset import PATCH_SIZE, train_loader, val_loader

    if len(train_loader) == 0 or len(val_loader) == 0:
        raise RuntimeError(
            "train_loader or val_loader is empty. Generate masks for subsets 0-8 before training."
        )

    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if use_amp:
        # Fixed 96x96x96 patch sizes make cuDNN benchmark significantly faster
        # for V-Net's 5x5x5 3D convolutions on A100 GPUs.
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    model = build_vnet().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"V-Net initialized on {device} | Parameters: {total_params / 1e6:.2f}M")

    loss_function = LUNA16NoduleLoss()
    optimizer, scheduler = build_optimizer_and_scheduler(model, max_epochs=max_epochs, lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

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
            inputs = batch_data["image"].to(device, non_blocking=True)
            labels = batch_data["label"].to(device, non_blocking=True)

            inputs, labels = augment_batch_gpu(inputs, labels)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(inputs)

            # Compute composite loss in float32 outside autocast for numerical stability.
            loss = loss_function(outputs, labels)
            if not torch.isfinite(loss):
                print(f"  [Warning] Skipping non-finite loss at epoch {epoch + 1}")
                optimizer.zero_grad(set_to_none=True)
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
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
            val_metrics = validate(model, val_loader, PATCH_SIZE, device, use_amp)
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
                # Save plain state_dict so `evaluation.py` loads it with weights_only=True.
                torch.save(model.state_dict(), BEST_MODEL_PATH)
                print(
                    f"  [*] Saved new best V-Net to {BEST_MODEL_PATH} "
                    f"(Score: {best_score:.4f}, Pos-Scan Dice: {best_pos_dice:.4f})"
                )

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
    parser = argparse.ArgumentParser(description="Train optimized 3D V-Net on LUNA16.")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    args = parser.parse_args()

    train(max_epochs=args.epochs, lr=args.lr)
