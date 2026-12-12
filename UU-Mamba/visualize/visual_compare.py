import os
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(
    os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2])
)

DATASET_DIR = (
    PROJECT_ROOT
    / "UU-Mamba/train40/nnUNet_raw/Dataset000_CARE"
)

# Adjust this path if your validation images are stored elsewhere.
IMAGE_DIR = DATASET_DIR / "imagesTs"
GT_DIR = DATASET_DIR / "labelsTs"

BASELINE_DIR = (
    PROJECT_ROOT
    / "UU-Mamba/train40/nnUNet_results/"
      "Dataset000_CARE/results/postprocessed/seg_labeled"
)

NEW_LOSS_DIR = (
    PROJECT_ROOT
    / "UU-Mamba/train40/nnUNet_results/"
      "Dataset000_CARE/results_newloss/postprocessed/seg_labeled"
)

FINAL_DIR = (
    PROJECT_ROOT
    / "UU-Mamba/train40/nnUNet_results/"
      "Dataset315_LA_GT_Pseudo44/results/seg_labeled/postprocessed"
)

OUTPUT_PATH = Path("qualitative_segmentation_comparison.png")

# Enter the cases to display.
# Use IDs without .nii.gz, for example: ["0013", "0024", "0030"].
CASE_IDS = ["0013", "0024", "0030"]

# Assumed label mapping. Change this if your dataset uses another mapping.
LABEL_NAMES = {
    1: "LA",
    2: "LAA",
    3: "PV",
}

# Contour colors.
LABEL_COLORS = {
    1: "lime",
    2: "red",
    3: "deepskyblue",
}

COLUMN_TITLES = [
    "Ground Truth",
    "Baseline UU-Mamba",
    "Logit-adjusted Loss",
    "QC Pseudo-label Fine-tuning",
]


# ============================================================
# File utilities
# ============================================================

def strip_nii_suffix(filename: str) -> str:
    """Remove .nii or .nii.gz from a filename."""
    if filename.endswith(".nii.gz"):
        return filename[:-7]
    if filename.endswith(".nii"):
        return filename[:-4]
    return filename


def normalize_case_id(case_id: str) -> str:
    """
    Normalize inputs such as:
      0013
      0013.nii.gz
      0013_0000.nii.gz
    """
    case_id = strip_nii_suffix(Path(case_id).name)

    if case_id.endswith("_0000"):
        case_id = case_id[:-5]

    return case_id


def find_nifti(directory: Path, case_id: str, is_image: bool = False) -> Path:
    """
    Find a NIfTI file while supporting common nnU-Net naming conventions.
    """
    case_id = normalize_case_id(case_id)

    if is_image:
        candidate_names = [
            f"{case_id}_0000.nii.gz",
            f"{case_id}.nii.gz",
            f"{case_id}_0000.nii",
            f"{case_id}.nii",
        ]
    else:
        candidate_names = [
            f"{case_id}.nii.gz",
            f"{case_id}_0000.nii.gz",
            f"{case_id}.nii",
            f"{case_id}_0000.nii",
        ]

    for filename in candidate_names:
        path = directory / filename
        if path.exists():
            return path

    # Fall back to a recursive search.
    recursive_matches = []

    for pattern in [
        f"**/{case_id}.nii.gz",
        f"**/{case_id}_0000.nii.gz",
        f"**/{case_id}.nii",
        f"**/{case_id}_0000.nii",
    ]:
        recursive_matches.extend(directory.glob(pattern))

    recursive_matches = sorted(set(recursive_matches))

    if recursive_matches:
        return recursive_matches[0]

    raise FileNotFoundError(
        f"Could not find case {case_id} in:\n{directory}"
    )


def load_nifti(path: Path, segmentation: bool = False) -> np.ndarray:
    """Load a NIfTI volume."""
    volume = nib.load(str(path)).get_fdata()

    if segmentation:
        volume = np.rint(volume).astype(np.int16)
    else:
        volume = volume.astype(np.float32)

    return volume


# ============================================================
# Visualization utilities
# ============================================================

def choose_axial_slice(gt: np.ndarray) -> int:
    """
    Select an axial slice emphasizing LAA and PV.

    The LAA and PV receive higher weights because they are smaller and are
    typically the structures for which method differences are most visible.
    """
    if gt.ndim != 3:
        raise ValueError(f"Expected a 3D ground-truth mask, got {gt.shape}")

    la_area = np.sum(gt == 1, axis=(0, 1))
    laa_area = np.sum(gt == 2, axis=(0, 1))
    pv_area = np.sum(gt == 3, axis=(0, 1))

    weighted_score = la_area + 4.0 * laa_area + 3.0 * pv_area

    if np.max(weighted_score) > 0:
        return int(np.argmax(weighted_score))

    foreground_area = np.sum(gt > 0, axis=(0, 1))

    if np.max(foreground_area) == 0:
        raise ValueError("The ground-truth segmentation is empty.")

    return int(np.argmax(foreground_area))


def window_ct_slice(
    image_slice: np.ndarray,
    lower_percentile: float = 1.0,
    upper_percentile: float = 99.0,
) -> np.ndarray:
    """Normalize a CT slice for visualization."""
    finite_values = image_slice[np.isfinite(image_slice)]

    if finite_values.size == 0:
        return np.zeros_like(image_slice, dtype=np.float32)

    lower = np.percentile(finite_values, lower_percentile)
    upper = np.percentile(finite_values, upper_percentile)

    if upper <= lower:
        lower = float(np.min(finite_values))
        upper = float(np.max(finite_values))

    if upper <= lower:
        return np.zeros_like(image_slice, dtype=np.float32)

    image_slice = np.clip(image_slice, lower, upper)
    image_slice = (image_slice - lower) / (upper - lower)

    return image_slice


def prepare_slice(volume: np.ndarray, slice_index: int) -> np.ndarray:
    """
    Extract and rotate an axial slice for standard display orientation.
    """
    return np.rot90(volume[:, :, slice_index])


def plot_segmentation_contours(
    ax,
    image_slice: np.ndarray,
    segmentation_slice: np.ndarray,
    linewidth: float = 1.2,
) -> None:
    """Plot a CT image with one contour per anatomical label."""
    ax.imshow(image_slice, cmap="gray", interpolation="nearest")

    for label_value, color in LABEL_COLORS.items():
        binary_mask = segmentation_slice == label_value

        if np.any(binary_mask):
            ax.contour(
                binary_mask.astype(np.uint8),
                levels=[0.5],
                colors=[color],
                linewidths=linewidth,
            )

    ax.axis("off")


def validate_shapes(
    case_id: str,
    image: np.ndarray,
    segmentations: dict[str, np.ndarray],
) -> None:
    """Check that the image and masks have compatible dimensions."""
    for name, segmentation in segmentations.items():
        if image.shape != segmentation.shape:
            raise ValueError(
                f"Shape mismatch for case {case_id}:\n"
                f"Image: {image.shape}\n"
                f"{name}: {segmentation.shape}\n\n"
                "The image and segmentation may need to be reoriented or "
                "resampled into the same space."
            )


# ============================================================
# Main figure
# ============================================================

def create_comparison_figure(
    case_ids: list[str],
    output_path: Path,
) -> None:
    if not case_ids:
        raise ValueError("CASE_IDS is empty. Add at least one case ID.")

    n_cases = len(case_ids)
    n_columns = len(COLUMN_TITLES)

    fig, axes = plt.subplots(
        nrows=n_cases,
        ncols=n_columns,
        figsize=(14, 3.4 * n_cases),
        squeeze=False,
    )

    for row_index, case_id in enumerate(case_ids):
        case_id = normalize_case_id(case_id)

        image_path = find_nifti(IMAGE_DIR, case_id, is_image=True)
        gt_path = find_nifti(GT_DIR, case_id)
        baseline_path = find_nifti(BASELINE_DIR, case_id)
        new_loss_path = find_nifti(NEW_LOSS_DIR, case_id)
        final_path = find_nifti(FINAL_DIR, case_id)

        print(f"\nCase {case_id}")
        print(f"  Image:     {image_path}")
        print(f"  GT:        {gt_path}")
        print(f"  Baseline:  {baseline_path}")
        print(f"  New loss:  {new_loss_path}")
        print(f"  Final:     {final_path}")

        image = load_nifti(image_path)
        gt = load_nifti(gt_path, segmentation=True)
        baseline = load_nifti(baseline_path, segmentation=True)
        new_loss = load_nifti(new_loss_path, segmentation=True)
        final = load_nifti(final_path, segmentation=True)

        predictions = {
            "Ground Truth": gt,
            "Baseline UU-Mamba": baseline,
            "Logit-adjusted Loss": new_loss,
            "QC Pseudo-label Fine-tuning": final,
        }

        validate_shapes(case_id, image, predictions)

        slice_index = choose_axial_slice(gt)
        print(f"  Selected axial slice: {slice_index}")

        image_slice = prepare_slice(image, slice_index)
        image_slice = window_ct_slice(image_slice)

        segmentation_volumes = [
            gt,
            baseline,
            new_loss,
            final,
        ]

        for column_index, segmentation in enumerate(segmentation_volumes):
            ax = axes[row_index, column_index]

            segmentation_slice = prepare_slice(
                segmentation,
                slice_index,
            )

            plot_segmentation_contours(
                ax=ax,
                image_slice=image_slice,
                segmentation_slice=segmentation_slice,
            )

            if row_index == 0:
                ax.set_title(
                    COLUMN_TITLES[column_index],
                    fontsize=12,
                    fontweight="bold",
                    pad=10,
                )

            if column_index == 0:
                ax.text(
                    -0.05,
                    0.5,
                    f"Case {case_id}\nSlice {slice_index}",
                    transform=ax.transAxes,
                    rotation=90,
                    va="center",
                    ha="right",
                    fontsize=11,
                    fontweight="bold",
                )

    # Add a figure-level legend.
    legend_handles = [
        plt.Line2D(
            [0],
            [0],
            color=LABEL_COLORS[label],
            linewidth=2,
            label=LABEL_NAMES[label],
        )
        for label in LABEL_NAMES
    ]

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=len(legend_handles),
        frameon=False,
        fontsize=11,
        bbox_to_anchor=(0.5, 0.01),
    )

    fig.subplots_adjust(
        left=0.08,
        right=0.99,
        top=0.93,
        bottom=0.08,
        wspace=0.03,
        hspace=0.10,
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print(f"\nSaved figure to:\n{output_path.resolve()}")


if __name__ == "__main__":
    # Verify directories before beginning.
    required_directories = {
        "IMAGE_DIR": IMAGE_DIR,
        "GT_DIR": GT_DIR,
        "BASELINE_DIR": BASELINE_DIR,
        "NEW_LOSS_DIR": NEW_LOSS_DIR,
        "FINAL_DIR": FINAL_DIR,
    }

    for directory_name, directory_path in required_directories.items():
        if not directory_path.exists():
            raise FileNotFoundError(
                f"{directory_name} does not exist:\n{directory_path}"
            )

    create_comparison_figure(
        case_ids=CASE_IDS,
        output_path=OUTPUT_PATH,
    )