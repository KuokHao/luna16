import os
import glob

from monai.data import DataLoader, PersistentDataset
from monai.transforms import (
    Compose,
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
        for mhd_path in glob.glob(os.path.join(LUNA_DIR, f"subset{i}", "*.mhd")):
            uid = os.path.splitext(os.path.basename(mhd_path))[0]
            mask_path = os.path.join(MASK_OUT_DIR, f"{uid}_mask.nii.gz")
            if os.path.exists(mask_path):
                # Keys match LoadImaged(keys=["image", "label"]) in the training transforms.
                data_dicts.append({"uid": uid, "image": mhd_path, "label": mask_path})
    return data_dicts

train_files = build_data_dictionaries(range(0, 8))  # subset 0 - 7 as training datasets
val_files = build_data_dictionaries([8])
test_files = build_data_dictionaries([9])

print(f"Train: {len(train_files)} | Val: {len(val_files)} | Test: {len(test_files)}")

train_transforms = Compose([
    LoadImaged(keys=["image", "label"]),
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
    # Pad any resampled scan smaller than the crop size.
    SpatialPadd(keys=["image", "label"], spatial_size=PATCH_SIZE),
    # 4 random patches per scan: half centered on a nodule, half background.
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
    EnsureTyped(keys=["image", "label"]),
])

val_transforms = Compose([
    LoadImaged(keys=["image", "label"]),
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
    # Keep validation volumes at least as large as the sliding-window ROI.
    SpatialPadd(keys=["image", "label"], spatial_size=PATCH_SIZE),
    EnsureTyped(keys=["image", "label"]),
])

train_ds = PersistentDataset(data=train_files, transform=train_transforms, cache_dir=CACHE_DIR)
val_ds = PersistentDataset(data=val_files, transform=val_transforms, cache_dir=CACHE_DIR)

# batch_size 2 scans * num_samples 4 patches = 8 patches per training step
train_loader = DataLoader(train_ds, batch_size=2, shuffle=True, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)