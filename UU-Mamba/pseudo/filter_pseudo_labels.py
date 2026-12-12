import os
import shutil
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.ndimage import label

import argparse

parser = argparse.ArgumentParser()
parser.add_argument(
    "--infered_label_dir", type=str, required=True, help="Directory containing the inferred pseudo-labels."
)
parser.add_argument(
    "--pseudo_label_dir", type=str, required=True, help="Directory to save the selected pseudo-labels."
)
parser.add_argument(
    "--qc_csv", type=str, required=True, help="Path to save the QC CSV file."
)

args = parser.parse_args()
infered_label_dir = args.infered_label_dir
pseudo_label_dir = args.pseudo_label_dir
qc_csv = args.qc_csv

os.makedirs(pseudo_label_dir, exist_ok=True)

# -----------------------------
# Your label classes
# Adjust if needed
# 0 = background
# 1 = LA
# 2 = LAA
# 3 = PV
# -----------------------------
classes = {
    1: "LA",
    2: "LAA",
    3: "PV"
}



# -----------------------------
# Thresholds: start loose first
# You should adjust after seeing CSV
# -----------------------------
min_voxels = {
    1: 100,   # LA
    2: 20,    # LAA
    3: 20    # PV
}

max_components = {
    1: 1,
    2: 1,
    3: 4
}

min_components = {
    1: 1,
    2: 1,
    3: 4
}

min_largest_component_ratio = {
    1: 0.60,
    2: 0.50,
    3: 0.28
}

min_smallest_component_ratio = {
    1: 0.50,
    2: 0.30,
    3: 0.10    
}


def connected_component_stats(binary_mask):
    """
    Returns number of connected components and largest component ratio.
    """
    struct = np.ones((3, 3, 3), dtype=np.int8)
    labeled, n_comp = label(binary_mask, structure=struct)

    if n_comp == 0:
        return 0, 0.0, 0.0

    counts = np.bincount(labeled.ravel())
    counts = counts[1:]  # remove background
    largest = counts.max()
    smallest = counts.min()
    total = binary_mask.sum()


    return int(n_comp), float(largest / total), float(smallest / total)


records = []
selected_cases = []

for fname in sorted(os.listdir(infered_label_dir)):
    if not fname.endswith(".nii.gz"):
        continue

    path = os.path.join(infered_label_dir, fname)
    img = nib.load(path)
    seg = img.get_fdata().astype(np.int16)

    case_record = {
        "case": fname,
        "pass_filter": True,
        "reason": []
    }

    for cls, cls_name in classes.items():
        mask = seg == cls
        voxels = int(mask.sum())

        n_comp, largest_ratio, smallest_ratio = connected_component_stats(mask)

        case_record[f"{cls_name}_voxels"] = voxels
        case_record[f"{cls_name}_n_components"] = n_comp
        case_record[f"{cls_name}_largest_component_ratio"] = largest_ratio
        case_record[f"{cls_name}_smallest_component_ratio"] = smallest_ratio

        if voxels < min_voxels[cls]:
            case_record["pass_filter"] = False
            case_record["reason"].append(f"{cls_name}_too_small")

        if n_comp > max_components[cls]:
            case_record["pass_filter"] = False
            case_record["reason"].append(f"{cls_name}_too_many_components")

        if n_comp < min_components[cls]:
            case_record["pass_filter"] = False
            case_record["reason"].append(f"{cls_name}_too_few_components")

        if voxels > 0 and largest_ratio < min_largest_component_ratio[cls]:
            case_record["pass_filter"] = False
            case_record["reason"].append(f"{cls_name}_fragmented")

        if voxels > 0 and smallest_ratio < min_smallest_component_ratio[cls]:
            case_record["pass_filter"] = False
            case_record["reason"].append(f"{cls_name}_too_many_small_components")

    case_record["reason"] = ";".join(case_record["reason"])

    records.append(case_record)

    if case_record["pass_filter"]:
        selected_cases.append(fname)
        shutil.copy(path, os.path.join(pseudo_label_dir, fname))



df = pd.DataFrame(records)
df.to_csv(qc_csv, index=False)

print("Finished pseudo-label QC.")
print(f"Total pseudo-labels: {len(records)}")
print(f"Selected pseudo-labels: {len(selected_cases)}")
print(f"QC CSV saved to: {qc_csv}")
print(f"Selected labels copied to: {pseudo_label_dir}")