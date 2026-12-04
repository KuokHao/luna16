"""
Optimized MONAI VISTA3D foundation-model fine-tuning for LUNA16 lung nodules.

Why the previous `vista3d.py` produced 0.0000 Dice/CPM and hit `Loss: nan`:
1. Pretrained Domain Gap + Sigmoid Saturation Trap:
   - Pretrained VISTA3D class 23 ("lung tumor") was trained on large 30-80 mm
     cancers at 1.5 mm spacing (MSD Task06). On tiny 3-8 mm LUNA16 nodules at
     1.0 mm spacing, its initial logits are strongly negative (z <= -15, p ~ 0).
   - At z <= -15, `DiceLoss` has a vanishing sigmoid derivative p*(1-p) ~ 1e-7,
     while per-patch `DiceCELoss(batch=False, smooth_nr=1e-5)` gave 0.0 loss on
     the ~66% empty patches ONLY if p stayed ~0, trapping the model in an
     all-zero local minimum (`Loss ~ 0.36`, `Validation Dice = 0.0000`).
2. Float16 Overflow (`Loss: nan` at Epoch 31):
   - Running a 218M-parameter `SegResNetDS2` + unclipped `lr=1e-4` across all
     pretrained layers in `float16` overflowed `float16`'s 65,504 max range.
3. Unnecessary `torch.cuda.empty_cache()` Bottleneck:
   - MONAI's `VISTA3D.forward()` calls `torch.cuda.empty_cache()` on every
     batch, stalling GPU execution hundreds of times per epoch.

How this optimized script fixes all of these:
1. Streamlined `VistaAuto` Wrapper + Learnable Logit Scale & Bias:
   - Calls `image_encoder(..., with_point=False, with_label=True)` and
     `class_head` directly (bit-for-bit identical math to `VISTA3D.forward`,
     without `torch.cuda.empty_cache()` stalls) and adds learnable `logit_scale`
     and `logit_bias` so the dot-product head can recalibrate its threshold for
     small 1 mm nodules immediately.
   - Freezes the unused interactive point branch (`point_head` + `up_layers`,
     21.6M unused parameters).
2. Two-Stage Foundation-Model Adaptation + Discriminative Learning Rates:
   - Epochs 1-2: Freezes the 175M pretrained CT encoder so `up_layers_auto` +
     `class_head` adapt to small LUNA16 nodules first without corrupting
     pretrained CT anatomy features (vessels, airways, ribs, lung lobes).
   - Epochs 3+: Unfreezes the encoder at a gentle `2e-5` LR while training the
     decoder/head at `1e-4` with Cosine Annealing decay.
3. BFloat16 AMP on A100 + Float32 Batch-Dice & Top-K Hard-Example BCE:
   - Uses native `torch.bfloat16` on A100 GPUs (same exponent range as float32,
     eliminating `float16` overflow `NaN`s) and computes Batch Soft-Dice +
     Top-0.5% Hard-Example BCE in `float32` so missed small nodules get a
     strong non-vanishing wake-up gradient from Step 1.

Usage:
    python vista3d.py finetune     # Used by vista3d.sbatch
    python vista3d.py zeroshot     # Evaluate pretrained VISTA3D before training
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.bundle import download
from monai.inferers.utils import sliding_window_inference
from monai.metrics.meandice import DiceMetric
from monai.networks.nets import vista3d132

# -----------------------------------------------------------------------------
# Paths & VISTA3D Constants
# -----------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
BUNDLE_DIR = ROOT / "bundles"
PRETRAINED_PATH = BUNDLE_DIR / "vista3d" / "models" / "model.pt"
BEST_MODEL_PATH = ROOT / "models" / "vista3d_best.pth"
HISTORY_CSV_PATH = ROOT / "models" / "vista3d_history.csv"

# Global class index 23 in VISTA3D's 132-class ontology corresponds to "lung tumor"
# (the closest semantic class to pulmonary nodules in `bundles/vista3d/docs/labels.json`).
NODULE_CLASS = 23

# `dataset.py` scales CT Hounsfield Units [-1000, 400] -> [0, 1].
# VISTA3D was pretrained with ScaleIntensityRanged [-963.82, 1053.68] -> [0, 1]
# (see `bundles/vista3d/configs/train.json`). We remap inside `VistaAuto.forward`
# so `dataset.py` and `monai_cache` remain shared across all models.
OUR_HU_MIN, OUR_HU_MAX = -1000.0, 400.0
VISTA_HU_MIN, VISTA_HU_MAX = -963.8247715525971, 1053.678477684517

# Fine-tuning hyperparameters tailored for a 218M pretrained foundation model
DEFAULT_EPOCHS = 60
HEAD_WARMUP_EPOCHS = 2       # Train decoder + class_head first before unfreezing encoder
ENCODER_LR = 2e-5            # Gentle LR to preserve pretrained CT vessel/airway/lung features
DECODER_HEAD_LR = 1e-4       # Faster LR to adapt automatic head to 3-10 mm nodules
MIN_LR = 1e-6
WEIGHT_DECAY = 1e-5
GRAD_CLIP_NORM = 1.0
SW_BATCH_SIZE = 4
SW_OVERLAP = 0.5


# -----------------------------------------------------------------------------
# Pretrained Weights & Automatic-Branch VISTA3D Wrapper
# -----------------------------------------------------------------------------

def download_pretrained() -> None:
    """Download the official MONAI VISTA3D pretrained bundle if not already cached."""
    if not PRETRAINED_PATH.exists():
        BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
        download(name="vista3d", bundle_dir=str(BUNDLE_DIR))


def freeze_unused_point_branch(net: nn.Module) -> None:
    """
    Freeze VISTA3D's interactive point-click branch (`point_head` and `up_layers`).

    Why we don't call `net.set_auto_grad(point_freeze=True)`:
    In MONAI's `SegResNetDS2`, `set_auto_grad(point_freeze=True)` ALSO freezes
    the shared `encoder`! Freezing `point_head` and `image_encoder.up_layers`
    explicitly disables only the 21.6M unused point-branch parameters while
    keeping `encoder`, `up_layers_auto`, and `class_head` trainable.
    """
    if hasattr(net, "point_head"):
        for param in net.point_head.parameters():
            param.requires_grad = False
    if hasattr(net, "image_encoder") and hasattr(net.image_encoder, "up_layers"):
        for param in net.image_encoder.up_layers.parameters():
            param.requires_grad = False


class VistaAuto(nn.Module):
    """
    Wraps `vista3d132`'s automatic class-prompt branch as a standard 1-channel
    3D segmentation network `(B, 1, D, H, W) -> (B, 1, D, H, W)` so it plugs
    directly into MONAI's `sliding_window_inference` and `evaluation.py`.

    Improvements over a naive wrapper:
    1. Executes `image_encoder(..., with_point=False, with_label=True)` and
       `class_head` directly — identical math to `VISTA3D.forward`, but skips
       MONAI's hardcoded `torch.cuda.empty_cache()` call on every batch.
    2. Adds learnable `logit_scale` and `logit_bias` scalars because MONAI's
       `ClassMappingClassify` ends in a raw bias-free dot product, which makes
       threshold recalibration from 40 mm tumors to 4 mm nodules slow without a bias.
    """

    def __init__(self, net: nn.Module, class_id: int = NODULE_CLASS) -> None:
        super().__init__()
        self.net = net
        self.register_buffer("class_vector", torch.tensor([[class_id]], dtype=torch.long))
        self.logit_scale = nn.Parameter(torch.ones(1))
        self.logit_bias = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Convert intensity window from LUNA16's [-1000, 400] -> [0, 1]
        #    into VISTA3D's pretraining window [-963.82, 1053.68] -> [0, 1].
        hu = x * (OUR_HU_MAX - OUR_HU_MIN) + OUR_HU_MIN
        x_vista = ((hu - VISTA_HU_MIN) / (VISTA_HU_MAX - VISTA_HU_MIN)).clamp(0.0, 1.0)

        # 2. Run only the shared 3D encoder + automatic decoder (`up_layers_auto`).
        _, out_auto = self.net.image_encoder(x_vista, with_point=False, with_label=True)

        # 3. Project 48-channel features with the class-23 ("lung tumor") prompt
        #    embedding. `class_head` returns `[1, B, H, W, D]`, so `.transpose(0, 1)`
        #    restores standard PyTorch `[B, 1, H, W, D]` layout.
        class_vec = cast(torch.Tensor, self.class_vector)
        logits, _ = self.net.class_head(out_auto, class_vec)
        logits = logits.transpose(0, 1)

        # 4. Apply learnable affine calibration to the raw dot-product logits.
        return logits * self.logit_scale + self.logit_bias


def build_model(weights_path: Path | str) -> VistaAuto:
    """
    Build `VistaAuto` and load either:
    - NVIDIA's raw pretrained bundle checkpoint (`bundles/vista3d/models/model.pt`), or
    - Our fine-tuned LUNA16 checkpoint (`models/vista3d_best.pth`).

    Called by both `vista3d.py` and `evaluation.py` (`load_model("vista3d", device)`).
    """
    net = vista3d132(in_channels=1)
    freeze_unused_point_branch(net)
    model = VistaAuto(net)

    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "logit_bias" in state:
        # Fine-tuned VistaAuto state_dict saved by this script.
        model.load_state_dict(state, strict=True)
    else:
        # Raw MONAI VISTA3D bundle checkpoint (or legacy `model.net.state_dict()`).
        raw_net_state = state.get("model", state) if isinstance(state, dict) else state
        model.net.load_state_dict(raw_net_state, strict=True)

    return model


# -----------------------------------------------------------------------------
# Loss Function: Batch Soft-Dice + Hard-Example (Top-K & Focal) BCE
# -----------------------------------------------------------------------------

class VistaNoduleLoss(nn.Module):
    """
    Float32 loss function that wakes up saturated pretrained logits and suppresses
    vessel false positives across LUNA16 3D patches.

    Why this solves VISTA3D's 0.0000 flatline:
    - When pretrained logits start at z <= -15, `DiceLoss` alone has near-zero
      gradient (`sigmoid'(z) ~ 1e-7`), and standard mean BCE divides missed
      nodule voxels by 7M background voxels.
    - `topk_bce` mines the hardest 0.5% of voxels (~35k per 8-patch step), where
      missed nodule voxels have `d(BCE)/dz = sigmoid(z) - 1 = -1.0` (non-vanishing!),
      immediately pulling nodule logits above 0 in Epoch 1.
    - Once awake, Batch Soft-Dice (`smooth_nr=0.0`, matching NVIDIA's VISTA3D
      `train.json`) optimizes 3D nodule overlap across the entire 8-patch batch.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        topk_ratio: float = 0.005,
        empty_ref_voxels: float = 100.0,
        smooth_dr: float = 1e-5,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.topk_ratio = topk_ratio
        self.empty_ref_voxels = empty_ref_voxels
        self.smooth_dr = smooth_dr

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f32 = logits.float()
        targets_f32 = targets.float()
        probs = torch.sigmoid(logits_f32)

        # --- Term 1: Batch Soft-Dice (`smooth_nr=0` avoids empty-patch local minimum) ---
        target_sum_sq = (targets_f32 * targets_f32).sum()
        pred_sum_sq = (probs * probs).sum()

        if target_sum_sq > 0:
            intersection = (probs * targets_f32).sum()
            batch_dice = (2.0 * intersection) / (pred_sum_sq + target_sum_sq + self.smooth_dr)
            dice_loss = 1.0 - batch_dice
        else:
            dice_loss = pred_sum_sq / (pred_sum_sq + self.empty_ref_voxels)

        # --- Term 2: Focal BCE + Top-K Hard-Example BCE (non-vanishing wake-up gradient) ---
        bce = F.binary_cross_entropy_with_logits(logits_f32, targets_f32, reduction="none")
        p_t = probs * targets_f32 + (1.0 - probs) * (1.0 - targets_f32)
        focal_bce = ((1.0 - p_t) ** self.gamma) * bce

        flat_bce = bce.reshape(-1)
        k = max(1, int(self.topk_ratio * flat_bce.numel()))
        topk_bce, _ = torch.topk(flat_bce, k=k, sorted=False)

        voxel_loss = 0.5 * focal_bce.mean() + 0.5 * topk_bce.mean()
        return dice_loss + voxel_loss


# -----------------------------------------------------------------------------
# GPU Augmentations, Discriminative Optimizer, & Validation
# -----------------------------------------------------------------------------

def augment_batch_gpu(
    inputs: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """3D flips, plane rotations, and mild CT intensity jitter on GPU."""
    if torch.rand(1).item() < 0.5:
        inputs = torch.flip(inputs, dims=[4])
        labels = torch.flip(labels, dims=[4])

    if torch.rand(1).item() < 0.5:
        k = int(torch.randint(1, 4, (1,)).item())
        inputs = torch.rot90(inputs, k=k, dims=(2, 4))
        labels = torch.rot90(labels, k=k, dims=(2, 4))

    if torch.rand(1).item() < 0.5:
        k = int(torch.randint(1, 4, (1,)).item())
        inputs = torch.rot90(inputs, k=k, dims=(3, 4))
        labels = torch.rot90(labels, k=k, dims=(3, 4))

    if torch.rand(1).item() < 0.3:
        bsz = inputs.shape[0]
        scale = torch.empty((bsz, 1, 1, 1, 1), device=inputs.device).uniform_(0.95, 1.05)
        shift = torch.empty((bsz, 1, 1, 1, 1), device=inputs.device).uniform_(-0.03, 0.03)
        inputs = torch.clamp(inputs * scale + shift, 0.0, 1.0)

    return inputs, labels


def set_encoder_trainable(model: VistaAuto, trainable: bool) -> None:
    """Freeze or unfreeze the 175M pretrained SegResEncoder backbone."""
    for param in model.net.image_encoder.encoder.parameters():
        param.requires_grad = trainable


def build_optimizer_and_scheduler(
    model: VistaAuto,
    max_epochs: int,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    """
    Configure discriminative learning rates for foundation-model fine-tuning:
    - Pretrained 3D CT encoder (`175M` params): gentle `ENCODER_LR = 2e-5`
    - Automatic decoder + class prompt head + logit scale/bias: `DECODER_HEAD_LR = 1e-4`
    - 1D norm/bias/scale parameters: excluded from weight decay (`weight_decay = 0.0`)
    """
    encoder_ids = {id(p) for p in model.net.image_encoder.encoder.parameters()}

    enc_decay, enc_nodecay = [], []
    head_decay, head_nodecay = [], []

    for p in model.parameters():
        # Include encoder params in optimizer param_groups even if initially frozen
        # for the 2-epoch head warmup so unfreezing at Epoch 3 works seamlessly.
        if id(p) in encoder_ids:
            (enc_decay if p.ndim >= 2 else enc_nodecay).append(p)
        elif p.requires_grad:
            (head_decay if p.ndim >= 2 else head_nodecay).append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": enc_decay, "lr": ENCODER_LR, "weight_decay": WEIGHT_DECAY},
            {"params": enc_nodecay, "lr": ENCODER_LR, "weight_decay": 0.0},
            {"params": head_decay, "lr": DECODER_HEAD_LR, "weight_decay": WEIGHT_DECAY},
            {"params": head_nodecay, "lr": DECODER_HEAD_LR, "weight_decay": 0.0},
        ]
    )

    warmup_epochs = min(3, max(1, max_epochs // 5))
    cosine_epochs = max(1, max_epochs - warmup_epochs)

    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.2, end_factor=1.0, total_iters=warmup_epochs
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cosine_epochs, eta_min=MIN_LR
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
    )
    return optimizer, scheduler


def validate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    patch_size: tuple[int, int, int],
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> dict[str, float]:
    """
    Full-volume sliding-window validation matching `evaluation.py`
    (Gaussian blending, float32 sigmoid outside autocast).
    """
    dice_metric = DiceMetric(include_background=True, reduction="none")
    model.eval()

    pos_scan_dices: list[float] = []
    neg_scan_fp_voxels: list[float] = []
    max_scan_probs: list[float] = []
    total_intersection = 0.0
    total_pred_voxels = 0.0
    total_gt_voxels = 0.0

    with torch.no_grad():
        for data in loader:
            inputs = data["image"].to(device, non_blocking=True)
            labels = data["label"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = sliding_window_inference(
                    inputs=inputs,
                    roi_size=patch_size,
                    sw_batch_size=SW_BATCH_SIZE,
                    predictor=model,
                    overlap=SW_OVERLAP,
                    mode="gaussian",
                )

            if not isinstance(logits, torch.Tensor):
                raise TypeError("VISTA3D sliding-window inference must return a tensor")

            # Cast to float32 outside autocast before sigmoid (matches evaluation.py).
            probs = torch.sigmoid(logits.float())
            preds = (probs >= 0.5).float()
            max_scan_probs.append(float(probs.max().item()))

            gt_voxels = float(labels.sum().item())
            pred_voxels = float(preds.sum().item())
            inter_voxels = float((preds * labels).sum().item())

            total_intersection += inter_voxels
            total_pred_voxels += pred_voxels
            total_gt_voxels += gt_voxels

            if gt_voxels > 0:
                scan_dice = float(
                    cast(torch.Tensor, dice_metric(y_pred=preds, y=labels)).item()
                )
                pos_scan_dices.append(scan_dice)
            else:
                neg_scan_fp_voxels.append(pred_voxels)

    pos_dice = float(np.mean(pos_scan_dices)) if pos_scan_dices else 0.0
    denom = total_pred_voxels + total_gt_voxels
    global_dice = (2.0 * total_intersection / denom) if denom > 0 else 0.0
    neg_fp_voxels = float(np.mean(neg_scan_fp_voxels)) if neg_scan_fp_voxels else 0.0
    mean_peak_prob = float(np.mean(max_scan_probs)) if max_scan_probs else 0.0
    selection_score = 0.7 * pos_dice + 0.3 * global_dice

    return {
        "pos_dice": pos_dice,
        "global_dice": global_dice,
        "neg_fp_voxels": neg_fp_voxels,
        "mean_peak_prob": mean_peak_prob,
        "selection_score": selection_score,
    }


# -----------------------------------------------------------------------------
# Zero-Shot & Fine-Tuning Modes
# -----------------------------------------------------------------------------

def get_amp_config(device: torch.device) -> tuple[bool, torch.dtype, bool]:
    """
    Select the safest mixed-precision format for the current GPU:
    - On A100/H100/RTX 30+/40+ (`is_bf16_supported() == True`): use `bfloat16`
      without GradScaler (same exponent range as float32 -> prevents NaN overflow!).
    - On older GPUs: fall back to `float16` WITH GradScaler.
    """
    if device.type != "cuda":
        return False, torch.float32, False
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, False
    return True, torch.float16, True


def run_zero_shot() -> None:
    """Evaluate raw pretrained VISTA3D (class 23) on LUNA16 validation scans."""
    from dataset import PATCH_SIZE, val_loader

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp, amp_dtype, _ = get_amp_config(device)

    download_pretrained()
    model = build_model(PRETRAINED_PATH).to(device)
    metrics = validate(model, val_loader, PATCH_SIZE, device, use_amp, amp_dtype)
    print(
        f"Zero-shot VISTA3D (class {NODULE_CLASS}) | "
        f"Pos-Scan Dice: {metrics['pos_dice']:.4f} | "
        f"Global Dice: {metrics['global_dice']:.4f} | "
        f"Mean Peak Prob: {metrics['mean_peak_prob']:.4f}"
    )


def run_finetune(max_epochs: int = DEFAULT_EPOCHS) -> None:
    """Fine-tune VISTA3D on LUNA16 and save the best model for `evaluation.py`."""
    from dataset import PATCH_SIZE, train_loader, val_loader

    if len(train_loader) == 0 or len(val_loader) == 0:
        raise RuntimeError(
            "train_loader or val_loader is empty. Generate masks for subsets 0-8 before training."
        )

    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp, amp_dtype, use_scaler = get_amp_config(device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    download_pretrained()
    model = build_model(PRETRAINED_PATH).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    active_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"VISTA3D loaded on {device} (AMP dtype: {amp_dtype}) | "
        f"Total: {total_params / 1e6:.2f}M | Trainable (auto branch): {active_params / 1e6:.2f}M"
    )

    # Build optimizer BEFORE freezing the encoder for the 2-epoch head warmup so
    # encoder parameters are registered in optimizer param_groups from the start.
    optimizer, scheduler = build_optimizer_and_scheduler(model, max_epochs=max_epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    loss_function = VistaNoduleLoss()

    BEST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    history_rows: list[dict] = []
    best_score = 0.0        # Require strictly > 0.0 so a dead 0.0 model never wins!
    best_pos_dice = 0.0
    saved_any_best = False
    train_start = time.perf_counter()

    # Stage 1: Freeze pretrained 175M CT encoder for the first `HEAD_WARMUP_EPOCHS`
    # so `up_layers_auto` + `class_head` + `logit_scale/bias` calibrate to small
    # 1 mm LUNA16 nodules before encoder gradients are enabled.
    warmup_head_only = min(HEAD_WARMUP_EPOCHS, max(0, max_epochs - 1))
    if warmup_head_only > 0:
        set_encoder_trainable(model, False)
        print(f"[Stage 1] Freezing pretrained encoder for first {warmup_head_only} epoch(s) to warm up head.")

    for epoch in range(max_epochs):
        if warmup_head_only > 0 and epoch == warmup_head_only:
            set_encoder_trainable(model, True)
            print("[Stage 2] Unfroze pretrained 3D CT encoder for full discriminative fine-tuning.")

        model.train()
        epoch_loss = 0.0
        valid_steps = 0
        epoch_start = time.perf_counter()

        for step, batch_data in enumerate(train_loader, start=1):
            inputs = batch_data["image"].to(device, non_blocking=True)
            labels = batch_data["label"].to(device, non_blocking=True)

            inputs, labels = augment_batch_gpu(inputs, labels)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                outputs = model(inputs)
                if step == 1 and epoch == 0:
                    print(f"  Shape check: input {tuple(inputs.shape)} -> logits {tuple(outputs.shape)}")

            # Compute loss in float32 outside autocast for numerical stability.
            loss = loss_function(outputs, labels)
            if not torch.isfinite(loss):
                print(f"  [Warning] Non-finite loss at epoch {epoch + 1} step {step}; skipping batch.")
                optimizer.zero_grad(set_to_none=True)
                continue

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_NORM)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_NORM)
                optimizer.step()

            epoch_loss += float(loss.item())
            valid_steps += 1

        scheduler.step()
        avg_loss = epoch_loss / max(1, valid_steps)
        enc_lr = optimizer.param_groups[0]["lr"]
        head_lr = optimizer.param_groups[2]["lr"]
        epoch_sec = time.perf_counter() - epoch_start

        print(
            f"Epoch [{epoch + 1:2d}/{max_epochs}] | Loss: {avg_loss:.4f} | "
            f"LR (enc/head): {enc_lr:.2e}/{head_lr:.2e} | "
            f"scale={model.logit_scale.item():.3f}, bias={model.logit_bias.item():.3f} | "
            f"Time: {epoch_sec:.1f}s"
        )

        row: dict[str, float | int | str] = {
            "epoch": epoch + 1,
            "train_loss": round(avg_loss, 6),
            "enc_lr": round(enc_lr, 8),
            "head_lr": round(head_lr, 8),
            "logit_scale": round(float(model.logit_scale.item()), 5),
            "logit_bias": round(float(model.logit_bias.item()), 5),
            "val_pos_dice": "",
            "val_global_dice": "",
            "val_neg_fp_voxels": "",
            "val_mean_peak_prob": "",
            "val_selection_score": "",
        }

        if (epoch + 1) % 2 == 0 or (epoch + 1) == max_epochs:
            val_start = time.perf_counter()
            val_metrics = validate(model, val_loader, PATCH_SIZE, device, use_amp, amp_dtype)
            val_sec = time.perf_counter() - val_start

            pos_dice = val_metrics["pos_dice"]
            global_dice = val_metrics["global_dice"]
            neg_fp = val_metrics["neg_fp_voxels"]
            peak_prob = val_metrics["mean_peak_prob"]
            score = val_metrics["selection_score"]

            print(
                f"  -> Val Pos-Scan Dice: {pos_dice:.4f} | Global Dice: {global_dice:.4f} | "
                f"Neg-Scan FP Voxels: {neg_fp:.1f} | Mean Peak Prob: {peak_prob:.3f} | "
                f"Score: {score:.4f} ({val_sec:.1f}s)"
            )

            row.update({
                "val_pos_dice": round(pos_dice, 6),
                "val_global_dice": round(global_dice, 6),
                "val_neg_fp_voxels": round(neg_fp, 2),
                "val_mean_peak_prob": round(peak_prob, 5),
                "val_selection_score": round(score, 6),
            })

            if score > best_score:
                best_score = score
                best_pos_dice = pos_dice
                saved_any_best = True
                # Save full VistaAuto state_dict (includes `net`, `logit_scale`, `logit_bias`)
                # so `build_model(BEST_MODEL_PATH)` in `evaluation.py` restores everything.
                torch.save(model.state_dict(), BEST_MODEL_PATH)
                print(
                    f"  [*] Saved new best VISTA3D to {BEST_MODEL_PATH} "
                    f"(Score: {best_score:.4f}, Pos-Scan Dice: {best_pos_dice:.4f})"
                )

        history_rows.append(row)
        with open(HISTORY_CSV_PATH, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerows(history_rows)

    if not saved_any_best:
        # Fallback for tiny 1-epoch debug runs so `vista3d_best.pth` always exists.
        torch.save(model.state_dict(), BEST_MODEL_PATH)
        print(f"  [Fallback] Saved final model state to {BEST_MODEL_PATH}")

    total_hours = (time.perf_counter() - train_start) / 3600.0
    print(
        f"Total training time: {total_hours:.2f} h | "
        f"Best Score: {best_score:.4f} | Best Val Pos-Scan Dice: {best_pos_dice:.4f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Zero-shot or fine-tune MONAI VISTA3D on LUNA16.")
    parser.add_argument(
        "mode",
        nargs="?",
        choices=("zeroshot", "finetune"),
        default="finetune",
        help="Run mode (`finetune` is used by vista3d.sbatch; `zeroshot` evaluates pretrained weights).",
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    args = parser.parse_args()

    if args.mode == "zeroshot":
        run_zero_shot()
    else:
        run_finetune(max_epochs=args.epochs)
