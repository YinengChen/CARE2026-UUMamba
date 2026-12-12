import os
import json
import numpy as np
import nibabel as nib
from glob import glob
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--label_dir', type = str, required = True,
                    help = 'Label data path')
parser.add_argument('--num_class', type = int, required = True,
                    help = 'Number of classes')
parser.add_argument('--output_json', type=str, required=True)
args = parser.parse_args()

label_dir = args.label_dir
num_classes = args.num_class

# CHANGE THIS

# number of classes INCLUDING background
#num_classes = 4

voxel_counts = np.zeros(num_classes, dtype=np.int64)

label_files = sorted(glob(os.path.join(label_dir, "*.nii.gz")))

print(f"Found {len(label_files)} label files")

for f in label_files:
    seg = nib.load(f).get_fdata().astype(np.int32)

    for c in range(num_classes):
        voxel_counts[c] += np.sum(seg == c)

total_voxels = voxel_counts.sum()

base_probs = voxel_counts / total_voxels

stats = {
    "num_classes": num_classes,
    "voxel_counts": voxel_counts.tolist(),
    "total_voxels": int(total_voxels),
    "base_probs": base_probs.tolist()
} 

with open(args.output_json, "w") as f:
    json.dump(stats, f, indent=4)

print("\nVoxel counts:")
for c in range(num_classes):
    print(f"Class {c}: {voxel_counts[c]}")

print("\nBase probabilities:")
for c in range(num_classes):
    print(f"Class {c}: {base_probs[c]:.8f}")

print("\nPython list:")
print(base_probs.tolist())

print(f"Saved to {args.output_json}")