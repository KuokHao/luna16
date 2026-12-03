import glob
import os
import numpy as np
import torch

from monai.data import DataLoader, PersistentDataset
from monai.transforms import (
    CastToTyped,
    Compose,
    CropForegroundd,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    Orientationd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandRotate90d,
    ScaleIntensityRanged,
    Spacingd,
    SpatialPadd,
)

from config import DATA_DIR

LUNA_DIR = DATA_DIR
MASK_OUT_DIR = os.path.join(DATA_DIR, "masks")
CACHE_DIR = os.path.join(DATA_DIR, "monai_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

PATCH_SIZE = (96, 96, 96)


def build_data_dictionaries(subset_indices):
    data_dicts = []
    for i in subset_indices:
        for mhd_path in sorted(glob.glob(os.path.join(LUNA_DIR, f"subset{i}", "*.mhd"))):
            uid = os.path.splitext(os.path.basename(mhd_path))[0]
            mask_path = os.path.join(MASK_OUT_DIR, f"{uid}_mask.nii.gz")
            if os.path.exists(mask_path):
                data_dicts.append({"uid": uid, "image": mhd_path, "label": mask_path})
    return data_dicts


train_files = build_data_dictionaries(range(0, 8))
val_files = build_data_dictionaries([8])
test_files = build_data_dictionaries([9])

print(f"Train: {len(train_files)} | Val: {len(val_files)} | Test: {len(test_files)}")

train_transforms = Compose([
    LoadImaged(keys=["image", "label"], reader="ITKReader"),
    EnsureChannelFirstd(keys=["image", "label"]),
    Orientationd(keys=["image", "label"], axcodes="RAS"),
    Spacingd(
        keys=["image", "label"],
        pixdim=(1.0, 1.0, 1.0),
        mode=("bilinear", "nearest"),
    ),
    ScaleIntensityRanged(
        keys=["image"],
        a_min=-1000.0,
        a_max=400.0,
        b_min=0.0,
        b_max=1.0,
        clip=True,
    ),
    CropForegroundd(keys=["image", "label"], source_key="image"),
    SpatialPadd(keys=["image", "label"], spatial_size=PATCH_SIZE),
    CastToTyped(keys=["image", "label"], dtype=(np.float16, np.uint8)),
    RandCropByPosNegLabeld(
        keys=["image", "label"],
        label_key="label",
        spatial_size=PATCH_SIZE,
        pos=1,
        neg=1,
        num_samples=4,
    ),
    RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
    RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
    RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3),
    # Cache misses return these coords as ndarray but cache hits as Tensor; mixed batches break collate.
    EnsureTyped(keys=["foreground_start_coord", "foreground_end_coord"]),
    EnsureTyped(keys=["image", "label"], dtype=torch.float32),
])

val_transforms = Compose([
    LoadImaged(keys=["image", "label"], reader="ITKReader"),
    EnsureChannelFirstd(keys=["image", "label"]),
    Orientationd(keys=["image", "label"], axcodes="RAS"),
    Spacingd(
        keys=["image", "label"],
        pixdim=(1.0, 1.0, 1.0),
        mode=("bilinear", "nearest"),
    ),
    ScaleIntensityRanged(
        keys=["image"],
        a_min=-1000.0,
        a_max=400.0,
        b_min=0.0,
        b_max=1.0,
        clip=True,
    ),
    CropForegroundd(keys=["image", "label"], source_key="image"),
    SpatialPadd(keys=["image", "label"], spatial_size=PATCH_SIZE),
    EnsureTyped(keys=["image", "label"], dtype=torch.float32),
])

train_ds = PersistentDataset(data=train_files, transform=train_transforms, cache_dir=CACHE_DIR)
val_ds = PersistentDataset(data=val_files, transform=val_transforms, cache_dir=CACHE_DIR)

# batch_size 2 scans * num_samples 4 patches = 8 patches per training step
train_loader = DataLoader(
    train_ds,
    batch_size=2,
    shuffle=True,
    num_workers=4,
    pin_memory=True,
    persistent_workers=True,
)
val_loader = DataLoader(
    val_ds,
    batch_size=1,
    shuffle=False,
    num_workers=2,
    pin_memory=True,
    persistent_workers=True,
)