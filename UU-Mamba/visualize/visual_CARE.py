#!/usr/bin/env python3

import os
import argparse
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

cmap = ListedColormap([
    "black",      # background
    "#1f77b4",    # LA
    "#ff7f0e",    # LAA
    "#2ca02c"     # PV
])


def get_best_slice(label):
    """
    Return the slice index with the largest foreground area.
    label shape: (Z, Y, X)
    """
    areas = np.sum(label > 0, axis=(1, 2))
    return int(np.argmax(areas))


def main(args):

    os.makedirs(args.output_dir, exist_ok=True)

    # Load image
    img = nib.load(args.image).get_fdata()

    # Load label
    lab = nib.load(args.label).get_fdata()

    # Best slice
    z = get_best_slice(lab)

    img_slice = img[z]
    lab_slice = lab[z]

    # Normalize CT for display
    p1 = np.percentile(img_slice, 1)
    p99 = np.percentile(img_slice, 99)

    img_slice = np.clip(img_slice, p1, p99)
    img_slice = (img_slice - img_slice.min()) / (img_slice.max() - img_slice.min())

    # Plot
    fig, ax = plt.subplots(1, 2, figsize=(8,4))

    ax[0].imshow(img_slice, cmap='gray')
    ax[0].set_title("CT")
    ax[0].axis("off")

    ax[1].imshow(lab_slice, cmap=cmap, interpolation="nearest")
    #ax[1].imshow(lab_slice, cmap='gray')
    ax[1].set_title("Ground Truth")
    ax[1].axis("off")

    plt.tight_layout()

    save_path = os.path.join(args.output_dir, "ct_gt.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved to {save_path}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--image", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--output_dir", required=True)

    args = parser.parse_args()

    main(args)