import glob
import os
import numpy as np
import pandas as pd
import SimpleITK as sitk

from config import DATA_DIR

# On kudu-taught, DATA_DIR is /tia/lab-share/u5619062/LUNA16.
# Locally it falls back to sample_data.
# subset0 was already processed; continue with subset1 through subset9.
SUBSETS = [f"subset{i}" for i in range(0, 10)]

annotations_csv = DATA_DIR / "annotations.csv"

# Existing output folder from the previous run (subset0).
# On the server this is /tia/lab-share/u5619062/LUNA16/masks
MASK_OUT_DIR = DATA_DIR / "masks"
os.makedirs(MASK_OUT_DIR, exist_ok=True)

# Load annotations and group nodules by the scan ID
df = pd.read_csv(annotations_csv)
nodules_by_uid = df.groupby("seriesuid")

print(f"Annotations: {annotations_csv}")
print(f"Writing masks to {MASK_OUT_DIR}")

written = 0
skipped_existing = 0
skipped_no_nodules = 0

for subset in SUBSETS:
    subset_dir = DATA_DIR / subset
    mhd_files = sorted(glob.glob(str(subset_dir / "*.mhd")))
    print(f"Reading scans from {subset_dir} ({len(mhd_files)} .mhd files)")

    for mhd_path in mhd_files:
        uid = os.path.splitext(os.path.basename(mhd_path))[0]

        out_path = os.path.join(MASK_OUT_DIR, f"{uid}_mask.nii.gz")

        if os.path.exists(out_path):
            skipped_existing += 1
            continue

        # now we load CT scan and meta data
        ct_img = sitk.ReadImage(mhd_path)
        size_xyz = ct_img.GetSize()
        spacing_zyx = np.array(ct_img.GetSpacing())[::-1]  # flip this to (z, y, x)

        # create an empty binary mask with the spacing shape
        mask = np.zeros((size_xyz[2], size_xyz[1], size_xyz[0]), dtype=np.uint8)

        # Draw a 3D sphere for all nodules in this scan
        if uid in nodules_by_uid.groups:
            for _, row in nodules_by_uid.get_group(uid).iterrows():
                cx, cy, cz = ct_img.TransformPhysicalPointToIndex((row["coordX"], row["coordY"], row["coordZ"]))
                r_mm = row["diameter_mm"] / 2.0

                # computing a tight bounding box in voxel coordinates for speed
                rz = int(np.ceil(r_mm / spacing_zyx[0]))
                ry = int(np.ceil(r_mm / spacing_zyx[1]))
                rx = int(np.ceil(r_mm / spacing_zyx[2]))

                z_min, z_max = max(0, cz - rz), min(mask.shape[0] - 1, cz + rz)
                y_min, y_max = max(0, cy - ry), min(mask.shape[1] - 1, cy + ry)
                x_min, x_max = max(0, cx - rx), min(mask.shape[2] - 1, cx + rx)

                # calculating the true physical distance in mm from nodule center
                zz, yy, xx = np.ogrid[z_min:z_max + 1, y_min:y_max + 1, x_min:x_max + 1]
                dist_sq = (
                    ((zz - cz) * spacing_zyx[0]) ** 2
                    + ((yy - cy) * spacing_zyx[1]) ** 2
                    + ((xx - cx) * spacing_zyx[2]) ** 2
                )
                mask[z_min:z_max + 1, y_min:y_max + 1, x_min:x_max + 1][dist_sq <= r_mm ** 2] = 1
        else:
            skipped_no_nodules += 1

        # save the  numpy mask back into si        python -c "import torch; print(torch.cuda.is_available())"mpleITK and copy CT's origin, spacing and direction
        mask_img = sitk.GetImageFromArray(mask)
        mask_img.CopyInformation(ct_img)
        sitk.WriteImage(mask_img, out_path)
        written += 1

print(f"Done. Wrote {written} new masks to {MASK_OUT_DIR}")
print(f"Skipped {skipped_existing} already-existing masks and found {skipped_no_nodules} scans with no annotations.")
