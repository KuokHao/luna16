"""
Evaluation script for 3D lung nodule segmentation & detection on LUNA16.

What this script measures for a trained model (V-Net, SwinUNETR, VISTA3D, or MedNeXt):
1. Voxel-level segmentation metrics on positive scans (Dice, IoU, HD95 in mm).
2. Lesion-level detection metrics at a fixed probability threshold of 0.5
   (TP, FP, FN, Sensitivity, Precision, F1, and FPs/scan).
3. FROC curve and approximate CPM (Competition Performance Metric) across the
   7 standard LUNA16 false-positive rates: [0.125, 0.25, 0.5, 1, 2, 4, 8] FPs/scan.
4. Efficiency metrics (parameter count, mean inference time per scan, peak VRAM).

Usage:
    python evaluation.py --model vnet
    python evaluation.py --model swinunetr
    python evaluation.py --model vista3d
    python evaluation.py --model mednext
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from monai.data.dataloader import DataLoader
from monai.data.dataset import Dataset
from monai.inferers.utils import sliding_window_inference
from monai.metrics.hausdorff_distance import HausdorffDistanceMetric
from monai.metrics.meandice import DiceMetric
from monai.metrics.meaniou import MeanIoU
from scipy import ndimage

from dataset import PATCH_SIZE, test_files, val_transforms

# -----------------------------------------------------------------------------
# Evaluation Constants
# -----------------------------------------------------------------------------

# Standard LUNA16 operating points (average false positives per CT scan) used
# to compute the Competition Performance Metric (CPM).
FROC_FP_LEVELS = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]

# Candidate extraction and inference settings (kept identical across all models
# so comparisons are fair).
CANDIDATE_MIN_PROB = 0.1
SNAPSHOT_THRESHOLD = 0.5
MIN_CANDIDATE_VOXELS = 5
SLIDING_WINDOW_BATCH_SIZE = 4
SLIDING_WINDOW_OVERLAP = 0.5


# -----------------------------------------------------------------------------
# Model & Parameter Utilities
# -----------------------------------------------------------------------------

def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (total_params, trainable_params) for a PyTorch model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def load_model(model_name: str, device: torch.device) -> nn.Module:
    """Instantiate the requested architecture and load its best checkpoint."""
    model_path = Path(__file__).resolve().parent / "models" / f"{model_name}_best.pth"

    if model_name == "vista3d":
        from vista3d import build_model

        return build_model(model_path).to(device)

    if model_name == "swinunetr":
        from monai.networks.nets.swin_unetr import SwinUNETR

        model: nn.Module = SwinUNETR(
            in_channels=1,
            out_channels=1,
            feature_size=48,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            dropout_path_rate=0.1,
            use_checkpoint=True,
        )
    elif model_name == "vnet":
        # Import the exact builder used in vnet.py (InstanceNorm3d + 32-ch output head)
        # so training and evaluation state_dict keys are guaranteed to match.
        from vnet import build_vnet

        model = build_vnet()
    elif model_name == "mednext":
        # Import the exact MedNeXt-B (k=3) builder used in mednext.py so state_dict
        # keys match; in model.eval() mode it returns a single full-res logit tensor.
        from mednext import build_mednext

        model = build_mednext()
    else:
        raise ValueError(f"Unknown model: {model_name}")

    state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    return model.to(device)


# -----------------------------------------------------------------------------
# Nodule & Candidate Extraction (3D Connected Components)
# -----------------------------------------------------------------------------

def extract_gt_nodules(label_np: np.ndarray) -> list[dict]:
    """
    Extract ground-truth nodules from a 1 mm isotropic binary 3D mask.

    Each connected component in `label_np > 0` represents one nodule.
    Because `val_transforms` resamples every scan to (1.0, 1.0, 1.0) mm:
    - 1 voxel == 1 mm^3, so `volume_mm3` is simply the voxel count.
    - We approximate each nodule's hit radius using an equivalent sphere:
          V = (4/3) * pi * r^3   =>   r = (3 * V / (4 * pi))^(1/3)
    - We floor the radius at 1.5 mm (LUNA16 minimum nodule diameter is 3 mm).
    """
    labeled, num_features = cast(tuple[np.ndarray, int], ndimage.label(label_np > 0))
    nodules = []

    if num_features == 0:
        return nodules

    # find_objects returns the tight 3D bounding box for each label ID so we
    # don't scan the entire CT volume repeatedly.
    slices = ndimage.find_objects(labeled)
    for idx, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        component = labeled[slc] == idx
        volume_mm3 = int(component.sum())

        # Compute centroid inside the bounding box, then offset back to full-scan coords.
        local_centroid = ndimage.center_of_mass(component)
        centroid = np.array([local_centroid[d] + slc[d].start for d in range(3)])

        radius_mm = (3.0 * volume_mm3 / (4.0 * np.pi)) ** (1.0 / 3.0)
        nodules.append({
            "centroid": centroid,
            "radius": max(radius_mm, 1.5),
            "volume_mm3": volume_mm3,
        })

    # Sort deterministically by (S, A, R) coordinates so `nodule_id` is 100%
    # identical across all evaluated models when merging `nodule_hits.csv`.
    nodules.sort(
        key=lambda n: (
            round(float(n["centroid"][2]), 2),
            round(float(n["centroid"][1]), 2),
            round(float(n["centroid"][0]), 2),
        )
    )
    return nodules


def extract_pred_candidates(
    logit_np: np.ndarray,
    prob_np: np.ndarray,
    min_prob: float = CANDIDATE_MIN_PROB,
    min_voxels: int = MIN_CANDIDATE_VOXELS,
) -> list[dict]:
    """
    Convert a 3D probability/logit volume into discrete candidate detections.

    Steps:
    1. Threshold `prob_np >= min_prob` and group touching voxels into 3D
       connected components (blobs).
    2. Discard tiny noise specks smaller than `min_voxels`.
    3. Compute a probability-weighted center of mass so the candidate centroid
       pulls toward the peak of the prediction rather than faint edges.
    4. Record TWO scores per candidate:
       - `score` (raw float32 max logit): used for FROC ranking. Probabilities
         saturate to exact 1.0 in float16 (logit >= ~7.7) and even float32
         (logit >= ~16.6), causing massive score ties that distort FROC curves.
         Raw logits preserve strict ordering at any confidence level.
       - `prob_score` (max probability in [0, 1]): used for fixed-threshold
         metrics like F1@0.5.
    """
    labeled, num_features = cast(tuple[np.ndarray, int], ndimage.label(prob_np >= min_prob))
    candidates = []

    if num_features == 0:
        return candidates

    slices = ndimage.find_objects(labeled)
    for idx, slc in enumerate(slices, start=1):
        if slc is None:
            continue

        component = labeled[slc] == idx
        voxel_count = int(component.sum())
        if voxel_count < min_voxels:
            continue

        # Probability-weighted centroid inside the bounding box, shifted to global coords.
        blob_probs = prob_np[slc] * component
        local_centroid = ndimage.center_of_mass(blob_probs)
        centroid = np.array([local_centroid[d] + slc[d].start for d in range(3)])

        logit_score = float(logit_np[slc][component].max())
        prob_score = float(prob_np[slc][component].max())

        candidates.append({
            "centroid": centroid,
            "score": logit_score,       # Used to rank candidates on the FROC curve
            "prob_score": prob_score,   # Used for probability-threshold metrics (e.g. 0.5)
            "volume_mm3": voxel_count,  # Candidate blob size in 1 mm^3 voxels
        })

    return candidates


# -----------------------------------------------------------------------------
# Detection Matching & Metrics (FROC / CPM / Fixed-Threshold)
# -----------------------------------------------------------------------------

def match_candidates_detailed(
    candidates: list[dict],
    gt_nodules: list[dict],
) -> tuple[list[tuple[float, float, int]], list[dict | None], list[dict]]:
    """
    Greedy 1-to-1 matching that returns both aggregate tuples AND per-nodule /
    per-false-positive spatial records for qualitative visualization.

    Returns:
        - `scored_preds`: List of `(logit_score, prob_score, is_tp)` tuples.
        - `gt_matches`: List aligned with `gt_nodules` (`dict` if hit, `None` if missed).
        - `fp_candidates`: List of unmatched candidate dicts (false positives).
    """
    candidates = sorted(candidates, key=lambda c: c["score"], reverse=True)
    matched_gt: set[int] = set()
    scored_preds: list[tuple[float, float, int]] = []
    gt_matches: list[dict | None] = [None] * len(gt_nodules)
    fp_candidates: list[dict] = []

    for cand in candidates:
        best_gt_idx = None
        best_dist = float("inf")

        for gt_idx, gt in enumerate(gt_nodules):
            if gt_idx in matched_gt:
                continue
            dist = float(np.linalg.norm(cand["centroid"] - gt["centroid"]))
            if dist <= gt["radius"] and dist < best_dist:
                best_dist = dist
                best_gt_idx = gt_idx

        hit = best_gt_idx is not None
        if best_gt_idx is not None:
            matched_gt.add(best_gt_idx)
            gt_matches[best_gt_idx] = {
                "centroid": cand["centroid"],
                "score": cand["score"],
                "prob_score": cand["prob_score"],
                "dist_mm": best_dist,
                "volume_mm3": cand.get("volume_mm3", 0),
            }
        else:
            fp_candidates.append(cand)

        scored_preds.append((cand["score"], cand["prob_score"], 1 if hit else 0))

    return scored_preds, gt_matches, fp_candidates


def match_candidates(
    candidates: list[dict],
    gt_nodules: list[dict],
) -> list[tuple[float, float, int]]:
    """
    Match predicted candidates to ground-truth nodules (1-to-1 greedy matching).

    Rules (following LUNA16 hit criterion):
    - Sort candidates by descending raw-logit confidence so the strongest
      prediction gets first pick.
    - A candidate is a True Positive (TP) if its centroid lies within a GT
      nodule's radius (Euclidean distance <= radius).
    - If a candidate falls inside more than one unmatched GT nodule, it claims
      the closest one.
    - Each GT nodule can only be matched once; duplicate detections on the same
      nodule count as False Positives (FP).

    Returns:
        List of (logit_score, prob_score, is_tp) tuples where is_tp is 1 or 0.
    """
    scored_preds, _, _ = match_candidates_detailed(candidates, gt_nodules)
    return scored_preds


def compute_froc_and_cpm(
    all_scored_preds: list[tuple[float, float, int]],
    total_gt_nodules: int,
    num_scans: int,
) -> tuple[np.ndarray, np.ndarray, dict[float, float], float]:
    """
    Compute the FROC curve and approximate CPM across all test scans.

    How FROC works:
    - Sort all candidates across the entire test set by descending raw logit.
    - As we lower the confidence threshold, cumulative TP and FP increase.
    - Sensitivity = cum_tp / total_gt_nodules (y-axis).
    - Average FPs/scan = cum_fp / num_scans (x-axis).
    - CPM = mean sensitivity interpolated at the 7 standard LUNA16 FP rates.
    """
    if num_scans == 0 or total_gt_nodules == 0:
        raise ValueError("FROC requires at least one scan and one ground-truth nodule.")
    if not all_scored_preds:
        return np.array([0.0]), np.array([0.0]), {fp: 0.0 for fp in FROC_FP_LEVELS}, 0.0

    # Sort descending by raw logit score (index 0).
    all_scored_preds = sorted(all_scored_preds, key=lambda x: x[0], reverse=True)
    scores = np.array([x[0] for x in all_scored_preds])
    is_tp = np.array([x[2] for x in all_scored_preds])

    # Group any predictions that still share an exact score into one operating point.
    threshold_ends = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True])
    cum_tp = np.cumsum(is_tp)[threshold_ends]
    cum_fp = np.cumsum(1 - is_tp)[threshold_ends]

    # Prepend the (0 FP, 0 sensitivity) origin point.
    sensitivities = np.r_[0.0, cum_tp / total_gt_nodules]
    fps_per_scan = np.r_[0.0, cum_fp / num_scans]

    # When consecutive predictions are all TPs, fps_per_scan repeats the same x-value.
    # np.interp requires strictly increasing x-values, so collapse duplicate FP rates
    # by keeping the last entry (which has the highest sensitivity at that FP rate).
    unique_fp_ends = np.flatnonzero(np.r_[fps_per_scan[:-1] != fps_per_scan[1:], True])
    fps_per_scan = fps_per_scan[unique_fp_ends]
    sensitivities = sensitivities[unique_fp_ends]

    # Interpolate sensitivity at each of the 7 standard LUNA16 operating points.
    sens_at_fp = {
        fp_level: float(np.interp(fp_level, fps_per_scan, sensitivities))
        for fp_level in FROC_FP_LEVELS
    }
    cpm = float(np.mean(list(sens_at_fp.values())))
    return fps_per_scan, sensitivities, sens_at_fp, cpm


def compute_lesion_metrics_at_threshold(
    all_scored_preds: list[tuple[float, float, int]],
    total_gt_nodules: int,
    num_scans: int,
    threshold: float = SNAPSHOT_THRESHOLD,
) -> dict[str, float | int]:
    """Compute lesion-level TP, FP, FN, sensitivity, precision, F1, and FPs/scan."""
    tp = sum(1 for _, prob, is_tp in all_scored_preds if prob >= threshold and is_tp == 1)
    fp = sum(1 for _, prob, is_tp in all_scored_preds if prob >= threshold and is_tp == 0)
    fn = total_gt_nodules - tp

    sensitivity = tp / total_gt_nodules if total_gt_nodules > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = (
        2.0 * precision * sensitivity / (precision + sensitivity)
        if (precision + sensitivity) > 0
        else 0.0
    )
    fps_per_scan = fp / num_scans if num_scans > 0 else 0.0

    return {
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "sensitivity": sensitivity,
        "precision": precision,
        "f1": f1,
        "fps_per_scan": fps_per_scan,
    }


# -----------------------------------------------------------------------------
# Plotting & Main Evaluation Loop
# -----------------------------------------------------------------------------

def save_froc_plot(
    fps_curve: np.ndarray,
    sens_curve: np.ndarray,
    cpm: float,
    model_name: str,
    out_path: Path,
) -> None:
    """Plot and save the log-scale FROC curve across [0.125, 8.0] FPs/scan."""
    # Clip and anchor the plotted curve to the standard LUNA16 x-axis range.
    in_range = fps_curve[(fps_curve > FROC_FP_LEVELS[0]) & (fps_curve < FROC_FP_LEVELS[-1])]
    plot_fps = np.r_[FROC_FP_LEVELS[0], in_range, FROC_FP_LEVELS[-1]]
    plot_sens = np.interp(plot_fps, fps_curve, sens_curve)

    plt.figure(figsize=(7, 5))
    plt.plot(plot_fps, plot_sens, linewidth=2, label=f"{model_name} (approx. CPM={cpm:.4f})")
    plt.xscale("log")
    plt.xlim(FROC_FP_LEVELS[0], FROC_FP_LEVELS[-1])
    plt.ylim(0.0, 1.05)
    plt.xticks(FROC_FP_LEVELS, [str(x) for x in FROC_FP_LEVELS])
    plt.xlabel("Average False Positives per Scan")
    plt.ylabel("Sensitivity")
    plt.title(f"FROC Curve - {model_name}")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def evaluate_model(
    model: nn.Module,
    model_name: str,
    test_loader: DataLoader,
    device: torch.device,
    output_root: Path = Path(__file__).resolve().parent / "results",
) -> dict:
    """Run full-volume sliding-window evaluation and save CSV, PNG, and JSON outputs."""
    out_dir = Path(output_root) / model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Set model to eval mode (disables dropout and freezes any norm stats).
    model.eval()
    total_params, trainable_params = count_parameters(model)

    # Voxel-level metrics: our output has 1 channel (nodule foreground), so
    # include_background=True tells MONAI to evaluate channel 0 instead of skipping it.
    dice_metric = DiceMetric(include_background=True, reduction="none")
    iou_metric = MeanIoU(include_background=True, reduction="none")
    hd95_metric = HausdorffDistanceMetric(include_background=True, percentile=95, reduction="none")

    all_scored_preds: list[tuple[float, float, int]] = []     # min_prob=0.1 -> FROC/CPM
    all_scored_preds_05: list[tuple[float, float, int]] = []  # min_prob=0.5 -> snapshot@0.5
    total_gt_nodules = 0
    per_scan_rows: list[dict] = []
    nodule_hit_rows: list[dict] = []
    false_positive_rows: list[dict] = []
    inference_times: list[float] = []

    use_amp = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (use_amp and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    if use_amp:
        torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        for batch in test_loader:
            uid = batch["uid"][0]
            inputs = batch["image"].to(device)
            labels = batch["label"].to(device)

            # Synchronize CUDA before/after inference because GPU kernels run
            # asynchronously; otherwise perf_counter() only times kernel launch.
            if use_amp:
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            # Sliding-window inference runs the 96x96x96 patch model across the
            # entire 3D CT scan; Gaussian blending smooths seams between patches.
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = sliding_window_inference(
                    inputs,
                    PATCH_SIZE,
                    SLIDING_WINDOW_BATCH_SIZE,
                    model,
                    overlap=SLIDING_WINDOW_OVERLAP,
                    mode="gaussian",
                )

            if not isinstance(logits, torch.Tensor):
                raise TypeError("Sliding-window inference must return a tensor")

            # Cast to float32 OUTSIDE autocast before sigmoid to avoid float16
            # saturation (where logits >= ~7.7 round to exact 1.0).
            logits = logits.float()
            probs = torch.sigmoid(logits)

            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            inference_times.append(elapsed)

            preds_bin = (probs >= SNAPSHOT_THRESHOLD).float()

            # --- 1. Voxel-level segmentation metrics (positive scans only) ---
            # Dice/IoU/HD95 are only meaningful when the scan contains at least one
            # ground-truth nodule; HD95 also requires at least one predicted voxel.
            has_nodule = bool(labels.sum().item() > 0)
            dice_val = iou_val = hd95_val = np.nan
            if has_nodule:
                dice_val = float(cast(torch.Tensor, dice_metric(y_pred=preds_bin, y=labels)).item())
                iou_val = float(cast(torch.Tensor, iou_metric(y_pred=preds_bin, y=labels)).item())
                if preds_bin.sum().item() > 0:
                    hd95_val = float(
                        cast(
                            torch.Tensor,
                            hd95_metric(y_pred=preds_bin, y=labels, spacing=(1.0, 1.0, 1.0)),
                        ).item()
                    )

            # --- 2. Lesion-level detection matching ---
            logit_np = logits[0, 0].cpu().numpy()
            prob_np = probs[0, 0].cpu().numpy()
            label_np = labels[0, 0].cpu().numpy()

            gt_nodules = extract_gt_nodules(label_np)

            # Low-threshold candidates (0.1) capture the full FROC curve.
            candidates_froc = extract_pred_candidates(
                logit_np, prob_np, min_prob=CANDIDATE_MIN_PROB
            )
            scored_froc = match_candidates(candidates_froc, gt_nodules)

            # Exact 0.5-threshold candidates match `preds_bin` without merging
            # nearby >= 0.5 detections across faint 0.1-0.49 probability bridges.
            candidates_05 = extract_pred_candidates(
                logit_np, prob_np, min_prob=SNAPSHOT_THRESHOLD
            )
            scored_05, gt_matches_05, fp_cands_05 = match_candidates_detailed(
                candidates_05, gt_nodules
            )
            scan_lesion_metrics = compute_lesion_metrics_at_threshold(
                scored_05, len(gt_nodules), num_scans=1, threshold=SNAPSHOT_THRESHOLD
            )

            # Record per-nodule hit/miss details for qualitative case selection.
            for nod_idx, (gt, match_info) in enumerate(zip(gt_nodules, gt_matches_05)):
                c_r, c_a, c_s = (float(gt["centroid"][0]), float(gt["centroid"][1]), float(gt["centroid"][2]))
                r_mm = float(gt["radius"])

                # Also inspect peak voxel probability inside the GT sphere bounding box
                # so we can distinguish "near-miss (p=0.45)" from "total miss (p=0.01)".
                r_int = int(np.ceil(r_mm))
                r0, r1 = max(0, int(round(c_r)) - r_int), min(prob_np.shape[0], int(round(c_r)) + r_int + 1)
                a0, a1 = max(0, int(round(c_a)) - r_int), min(prob_np.shape[1], int(round(c_a)) + r_int + 1)
                s0, s1 = max(0, int(round(c_s)) - r_int), min(prob_np.shape[2], int(round(c_s)) + r_int + 1)
                gt_sub = label_np[r0:r1, a0:a1, s0:s1] > 0
                max_prob_in_gt = (
                    float(prob_np[r0:r1, a0:a1, s0:s1][gt_sub].max())
                    if gt_sub.any()
                    else 0.0
                )

                nodule_hit_rows.append({
                    "uid": uid,
                    "nodule_id": nod_idx,
                    "coord_r": round(c_r, 2),
                    "coord_a": round(c_a, 2),
                    "coord_s": round(c_s, 2),
                    "radius_mm": round(r_mm, 3),
                    "diameter_mm": round(2.0 * r_mm, 3),
                    "volume_mm3": int(gt.get("volume_mm3", 0)),
                    "hit_at_05": 1 if match_info is not None else 0,
                    "matched_prob_score": round(float(match_info["prob_score"]), 5) if match_info else np.nan,
                    "matched_logit_score": round(float(match_info["score"]), 5) if match_info else np.nan,
                    "matched_dist_mm": round(float(match_info["dist_mm"]), 3) if match_info else np.nan,
                    "pred_coord_r": round(float(match_info["centroid"][0]), 2) if match_info else np.nan,
                    "pred_coord_a": round(float(match_info["centroid"][1]), 2) if match_info else np.nan,
                    "pred_coord_s": round(float(match_info["centroid"][2]), 2) if match_info else np.nan,
                    "max_voxel_prob_in_gt": round(max_prob_in_gt, 5),
                })

            # Record false-positive blobs at >= 0.5 for error-analysis visualization.
            for fp_idx, fp_cand in enumerate(fp_cands_05):
                false_positive_rows.append({
                    "uid": uid,
                    "fp_id": fp_idx,
                    "scan_has_nodule": has_nodule,
                    "pred_coord_r": round(float(fp_cand["centroid"][0]), 2),
                    "pred_coord_a": round(float(fp_cand["centroid"][1]), 2),
                    "pred_coord_s": round(float(fp_cand["centroid"][2]), 2),
                    "prob_score": round(float(fp_cand["prob_score"]), 5),
                    "logit_score": round(float(fp_cand["score"]), 5),
                    "volume_mm3": int(fp_cand.get("volume_mm3", 0)),
                })

            total_gt_nodules += len(gt_nodules)
            all_scored_preds.extend(scored_froc)
            all_scored_preds_05.extend(scored_05)

            per_scan_rows.append({
                "uid": uid,
                "has_nodule": has_nodule,
                "num_gt_nodules": len(gt_nodules),
                "dice": dice_val,
                "iou": iou_val,
                "hd95_mm": hd95_val,
                "inference_time_sec": elapsed,
                "tp": scan_lesion_metrics["tp"],
                "fp": scan_lesion_metrics["fp"],
                "fn": scan_lesion_metrics["fn"],
            })

    # --- 3. Aggregate dataset-level metrics ---
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda"
        else 0.0
    )

    num_scans = len(per_scan_rows)
    fps_curve, sens_curve, sens_at_fp, cpm = compute_froc_and_cpm(
        all_scored_preds, total_gt_nodules, num_scans
    )
    lesion_05 = compute_lesion_metrics_at_threshold(
        all_scored_preds_05, total_gt_nodules, num_scans, threshold=SNAPSHOT_THRESHOLD
    )

    # --- 4. Save CSVs, FROC plot, and summary JSON ---
    df_scans = pd.DataFrame(per_scan_rows)
    df_scans.to_csv(out_dir / "per_scan_metrics.csv", index=False)

    nodule_cols = [
        "uid", "nodule_id", "coord_r", "coord_a", "coord_s",
        "radius_mm", "diameter_mm", "volume_mm3", "hit_at_05",
        "matched_prob_score", "matched_logit_score", "matched_dist_mm",
        "pred_coord_r", "pred_coord_a", "pred_coord_s", "max_voxel_prob_in_gt",
    ]
    df_nodules = pd.DataFrame(nodule_hit_rows, columns=nodule_cols)
    df_nodules.to_csv(out_dir / "nodule_hits.csv", index=False)

    fp_cols = [
        "uid", "fp_id", "scan_has_nodule",
        "pred_coord_r", "pred_coord_a", "pred_coord_s",
        "prob_score", "logit_score", "volume_mm3",
    ]
    df_fps = pd.DataFrame(false_positive_rows, columns=fp_cols)
    if not df_fps.empty:
        df_fps = df_fps.sort_values("logit_score", ascending=False).reset_index(drop=True)
    df_fps.to_csv(out_dir / "false_positives.csv", index=False)

    df_froc = pd.DataFrame({"fps_per_scan": fps_curve, "sensitivity": sens_curve})
    df_froc.to_csv(out_dir / "froc_curve.csv", index=False)

    save_froc_plot(fps_curve, sens_curve, cpm, model_name, out_dir / "froc_curve.png")

    # Average HD95 over positive scans where the model predicted at least one voxel;
    # also record how many positive scans had undefined HD95 so partial recall is transparent.
    positive_scans = df_scans[df_scans["has_nodule"]]
    hd95_valid = positive_scans["hd95_mm"].replace([np.inf, -np.inf], np.nan).dropna()
    mean_hd95 = float(hd95_valid.mean()) if len(hd95_valid) > 0 else None

    summary = {
        "model_name": model_name,
        "num_test_scans": num_scans,
        "total_gt_nodules": total_gt_nodules,
        "params_total": total_params,
        "params_trainable": trainable_params,
        "peak_vram_mb": round(peak_vram_mb, 2),
        "mean_inference_time_sec": float(np.mean(inference_times)),
        "mean_dice_pos_scans": float(df_scans["dice"].mean(skipna=True)),
        "mean_iou_pos_scans": float(df_scans["iou"].mean(skipna=True)),
        "mean_hd95_mm_pos_scans": mean_hd95,
        "hd95_undefined_positive_scans": int(len(positive_scans) - len(hd95_valid)),
        "cpm": cpm,
        "cpm_method": "Approximate: mask-derived nodules; irrelevant findings are not excluded.",
        "lesion_candidate_threshold": CANDIDATE_MIN_PROB,
        "froc_sensitivity_at_fp": {str(k): v for k, v in sens_at_fp.items()},
        "lesion_metrics_at_0.5": lesion_05,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, allow_nan=False)

    hd95_text = f"{mean_hd95:.2f} mm" if mean_hd95 is not None else "undefined"
    print(f"[{model_name}] Saved results to {out_dir}")
    print(
        f"  Approximate CPM: {cpm:.4f} | Dice: {summary['mean_dice_pos_scans']:.4f} | "
        f"IoU: {summary['mean_iou_pos_scans']:.4f} | HD95: {hd95_text}"
    )
    print(
        f"  F1@0.5: {lesion_05['f1']:.4f} | Sens@0.5: {lesion_05['sensitivity']:.4f} | "
        f"FP/scan@0.5: {lesion_05['fps_per_scan']:.2f}"
    )
    return summary


# -----------------------------------------------------------------------------
# CLI Entrypoint
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained LUNA16 3D model.")
    parser.add_argument(
        "--model",
        choices=("vnet", "swinunetr", "vista3d", "mednext"),
        default="vnet",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_ds = Dataset(data=test_files, transform=val_transforms)
    test_loader = DataLoader(
        test_ds,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    model = load_model(args.model, device)
    evaluate_model(model, model_name=args.model, test_loader=test_loader, device=device)
