import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import ndimage
from monai.data import DataLoader, Dataset
from monai.inferers import sliding_window_inference
from monai.metrics  import DiceMetric, HausdorffDistanceMetric, MeanIoU
from dataset import PATCH_SIZE, test_files, val_transforms

def count_parameters(model):
    total = sum(p.numel() for p in model.parameters() )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

def extract_gt_nodules(label_np):
    """Extract (z,y,x) centroids and radii in (mm) from a 1mm isotropic binary mask."""

    labeled, num_features = ndimage.label(label_np > 0)

    nodules = []

    for idx in range(1, num_features + 1):
        component = labeled == idx
        volume_mm3 = component.sum()
        centroid = ndimage.center_of_mass(component)

        #Equivalent sphere radius from volume: V = (4/3) * pi * r^3

        radius_mm = (3.0 * volume_mm3 / (4 * np.pi)) **(1.0/3.0)
        nodules.append({"centroid": np.array(centroid), "radius": max(radius_mm, 1.5)})

    return nodules

def extract_pred_candidates(prob_np, min_prob = 0.1, min_voxels = 5):
    """Convert a 3D probability map into discrete candidate blobs with confidence scores"""
    labeled, num_features = ndimage.label(prob_np >= min_prob)
    candidates = []

    for idx in range(1, num_features + 1):
        component = labeled == idx
        if component.sum() < min_voxels:
            continue
        centroid = ndimage.center_of_mass(component)
        score = float(prob_np[component].max())
        candidates.append({"centroid": np.array(centroid), "score": score})
    return candidates

FROC_FP_LEVELS = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]


def match_candidates(candidates, gt_nodules):
    """Match predicted blobs to GT nodules (hit if centroid is within GT radius)."""
    # Sort highest-confidence candidates first so the best prediction claims the nodule
    candidates = sorted(candidates, key=lambda c: c["score"], reverse=True)
    matched_gt = set()
    scored_preds = []

    for cand in candidates:
        hit = False
        for gt_idx, gt in enumerate(gt_nodules):
            if gt_idx in matched_gt:
                continue
            dist = np.linalg.norm(cand["centroid"] - gt["centroid"])
            if dist <= gt["radius"]:
                matched_gt.add(gt_idx)
                hit = True
                break
        scored_preds.append((cand["score"], 1 if hit else 0))

    return scored_preds  # list of (confidence_score, is_tp)


def compute_froc_and_cpm(all_scored_preds, total_gt_nodules, num_scans):
    """Compute FROC and approximate CPM at the seven standard FP/scan rates."""
    if num_scans == 0 or total_gt_nodules == 0:
        raise ValueError("FROC requires at least one scan and one ground-truth nodule.")
    if not all_scored_preds:
        return np.array([0.0]), np.array([0.0]), {fp: 0.0 for fp in FROC_FP_LEVELS}, 0.0

    # Sort all predictions across the entire test set by descending confidence
    all_scored_preds = sorted(all_scored_preds, key=lambda x: x[0], reverse=True)
    scores = np.array([x[0] for x in all_scored_preds])
    is_tp = np.array([x[1] for x in all_scored_preds])
    threshold_ends = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True])

    cum_tp = np.cumsum(is_tp)[threshold_ends]
    cum_fp = np.cumsum(1 - is_tp)[threshold_ends]

    sensitivities = np.r_[0.0, cum_tp / total_gt_nodules]
    fps_per_scan = np.r_[0.0, cum_fp / num_scans]

    # Interpolate sensitivity at the 7 LUNA16 operating points
    sens_at_fp = {}
    for fp_level in FROC_FP_LEVELS:
        sens_at_fp[fp_level] = float(np.interp(fp_level, fps_per_scan, sensitivities))

    cpm = float(np.mean(list(sens_at_fp.values())))
    return fps_per_scan, sensitivities, sens_at_fp, cpm

def compute_lesion_metrics_at_threshold(all_scored_preds, total_gt_nodules, num_scans, threshold=0.5):
    tp = sum(1 for score, is_tp in all_scored_preds if score >= threshold and is_tp == 1)
    fp = sum(1 for score, is_tp in all_scored_preds if score >= threshold and is_tp == 0)
    fn = total_gt_nodules - tp

    sensitivity = tp / total_gt_nodules if total_gt_nodules > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = (2 * precision * sensitivity / (precision + sensitivity)) if (precision + sensitivity) > 0 else 0.0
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

def evaluate_model(model, model_name, test_loader, device, output_root=Path(__file__).resolve().parent / "results"):
    out_dir = Path(output_root) / model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    model.eval()
    total_params, trainable_params = count_parameters(model)

    # Single-channel binary metrics (include_background=True so channel 0 is evaluated)
    dice_metric = DiceMetric(include_background=True, reduction="none")
    iou_metric = MeanIoU(include_background=True, reduction="none")
    hd95_metric = HausdorffDistanceMetric(include_background=True, percentile=95, reduction="none")

    all_scored_preds = []
    total_gt_nodules = 0
    per_scan_rows = []
    inference_times = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        for batch in test_loader:
            uid = batch["uid"][0]
            inputs = batch["image"].to(device)
            labels = batch["label"].to(device)

            # Time GPU inference accurately with cuda.synchronize()
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = sliding_window_inference(inputs, PATCH_SIZE, 4, model, overlap=0.25)
                probs = torch.sigmoid(logits)

            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            inference_times.append(elapsed)

            preds_bin = (probs >= 0.5).float()

            # Voxel-level metrics (computed only on positive scans with nodules)
            has_nodule = bool(labels.sum().item() > 0)
            dice_val = iou_val = hd95_val = np.nan
            if has_nodule:
                dice_val = float(dice_metric(y_pred=preds_bin, y=labels).item())
                iou_val = float(iou_metric(y_pred=preds_bin, y=labels).item())
                if preds_bin.sum().item() > 0:
                    hd95_val = float(hd95_metric(y_pred=preds_bin, y=labels, spacing=(1.0, 1.0, 1.0)).item())

            # Lesion-level detection matching
            prob_np = probs[0, 0].cpu().numpy()
            label_np = labels[0, 0].cpu().numpy()
            gt_nodules = extract_gt_nodules(label_np)
            candidates = extract_pred_candidates(prob_np, min_prob=0.1)
            scored = match_candidates(candidates, gt_nodules)
            scan_lesion_metrics = compute_lesion_metrics_at_threshold(
                scored, len(gt_nodules), 1, threshold=0.5
            )

            total_gt_nodules += len(gt_nodules)
            all_scored_preds.extend(scored)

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

    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda" else 0.0
    )


    num_scans = len(per_scan_rows)
    fps_curve, sens_curve, sens_at_fp, cpm = compute_froc_and_cpm(
        all_scored_preds, total_gt_nodules, num_scans
    )
    lesion_05 = compute_lesion_metrics_at_threshold(
        all_scored_preds, total_gt_nodules, num_scans, threshold=0.5
    )

    df_scans = pd.DataFrame(per_scan_rows)
    df_scans.to_csv(out_dir / "per_scan_metrics.csv", index=False)

    df_froc = pd.DataFrame({"fps_per_scan": fps_curve, "sensitivity": sens_curve})
    df_froc.to_csv(out_dir / "froc_curve.csv", index=False)

    # Save FROC plot
    plt.figure(figsize=(7, 5))
    plot_fps = np.r_[FROC_FP_LEVELS[0], fps_curve[(fps_curve > FROC_FP_LEVELS[0]) & (fps_curve < FROC_FP_LEVELS[-1])], FROC_FP_LEVELS[-1]]
    plot_sens = np.interp(plot_fps, fps_curve, sens_curve)
    plt.plot(plot_fps, plot_sens, linewidth=2, label=f"{model_name} (approx. CPM={cpm:.4f})")
    plt.xscale("log")
    plt.xlim(0.125, 8.0)
    plt.ylim(0.0, 1.05)
    plt.xticks(FROC_FP_LEVELS, [str(x) for x in FROC_FP_LEVELS])
    plt.xlabel("Average False Positives per Scan")
    plt.ylabel("Sensitivity")
    plt.title(f"FROC Curve - {model_name}")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_dir / "froc_curve.png", dpi=200)
    plt.close()

    positive_scans = df_scans[df_scans["has_nodule"]]
    hd95_valid = positive_scans["hd95_mm"].replace([np.inf, -np.inf], np.nan).dropna()
    mean_hd95 = float(hd95_valid.mean()) if len(hd95_valid) == len(positive_scans) else None

    # Save master summary JSON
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
        "lesion_candidate_threshold": 0.1,
        "froc_sensitivity_at_fp": {str(k): v for k, v in sens_at_fp.items()},
        "lesion_metrics_at_0.5": lesion_05,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, allow_nan=False)

    print(f"[{model_name}] Saved results to {out_dir}")
    hd95_text = f"{mean_hd95:.2f} mm" if mean_hd95 is not None else "undefined"
    print(f"  Approximate CPM: {cpm:.4f} | Dice: {summary['mean_dice_pos_scans']:.4f} | "
          f"IoU: {summary['mean_iou_pos_scans']:.4f} | HD95: {hd95_text}")
    print(f"  F1@0.5: {lesion_05['f1']:.4f} | Sens@0.5: {lesion_05['sensitivity']:.4f} | "
          f"FP/scan@0.5: {lesion_05['fps_per_scan']:.2f}")
    return summary

def load_model(model_name, device):
    model_path = Path(__file__).resolve().parent / "models" / f"{model_name}_best.pth"
    if model_name == "vista3d":
        from vista3d import build_model

        return build_model(model_path).to(device)

    if model_name == "swinunetr":
        from monai.networks.nets import SwinUNETR

        model = SwinUNETR(
            in_channels=1,
            out_channels=1,
            feature_size=48,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            dropout_path_rate=0.1,
            use_checkpoint=True,
        )
    elif model_name == "vnet":
        from monai.networks.nets import VNet

        model = VNet(
            spatial_dims=3,
            in_channels=1,
            out_channels=1,
            act=("elu", {"inplace": True}),
            dropout_prob_down=0.5,
            dropout_prob_up=(0.5, 0.5),
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    return model.to(device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("vnet", "swinunetr", "vista3d"), default="vnet")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_ds = Dataset(data=test_files, transform=val_transforms)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    model = load_model(args.model, device)
    evaluate_model(model, model_name=args.model, test_loader=test_loader, device=device)