import argparse
from html import parser
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import SimpleITK as sitk
from scipy import ndimage


# ============================================================
# Constants
# ============================================================

BACKGROUND_LABEL = 0
LA_LABEL = 1
LAA_LABEL = 2
PV_LABEL = 3

# 6-connectivity in 3D.
CONNECTIVITY = ndimage.generate_binary_structure(
    rank=3,
    connectivity=3
)


# ============================================================
# Configuration
# ============================================================

def load_postprocessing_config(
    config_path: str
) -> Dict:
    """
    Load and validate post-processing thresholds from JSON.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Post-processing configuration not found: "
            f"{config_path}"
        )

    with open(
        config_path,
        "r",
        encoding="utf-8"
    ) as file:
        config = json.load(file)

    required_sections = ["LA", "LAA", "PV"]

    for section in required_sections:
        if section not in config:
            raise KeyError(
                f"Missing section '{section}' in "
                f"{config_path}"
            )

    required_keys = {
        "LA": [
            "num_keep",
            "min_component_volume_mm3"
        ],
        "LAA": [
            "num_keep",
            "min_component_volume_mm3"
        ],
        "PV": [
            "min_component_volume_mm3",
            "max_components",
            "max_distance_mm"
        ]
    }

    for section, keys in required_keys.items():
        for key in keys:
            if key not in config[section]:
                raise KeyError(
                    f"Missing key '{section}.{key}' "
                    f"in {config_path}"
                )

    return config


# ============================================================
# NIfTI utilities
# ============================================================

def load_segmentation(
    file_path: str
) -> Tuple[np.ndarray, sitk.Image, Tuple[float, float, float]]:
    """
    Load a NIfTI segmentation.

    Returns
    -------
    segmentation:
        NumPy array in z, y, x order.

    image:
        Original SimpleITK image containing spatial metadata.

    spacing_zyx:
        Spacing in z, y, x order.
    """
    image = sitk.ReadImage(file_path)
    segmentation = sitk.GetArrayFromImage(image)

    if segmentation.ndim != 3:
        raise ValueError(
            f"Expected a 3D segmentation, but got "
            f"shape {segmentation.shape}: {file_path}"
        )

    spacing_xyz = image.GetSpacing()
    spacing_zyx = tuple(reversed(spacing_xyz))

    return segmentation, image, spacing_zyx


def save_segmentation(
    segmentation: np.ndarray,
    reference_image: sitk.Image,
    output_path: str
) -> None:
    """
    Save a segmentation while preserving spatial metadata.
    """
    output_parent = os.path.dirname(
        os.path.abspath(output_path)
    )

    os.makedirs(output_parent, exist_ok=True)

    output_image = sitk.GetImageFromArray(
        segmentation.astype(np.uint8)
    )

    output_image.CopyInformation(reference_image)

    sitk.WriteImage(
        output_image,
        output_path,
        useCompression=True
    )


# ============================================================
# Connected-component utilities
# ============================================================

def get_component_information(
    mask: np.ndarray,
    spacing_zyx: Tuple[float, float, float]
) -> Tuple[np.ndarray, List[Dict]]:
    """
    Label connected components and calculate their physical volumes.

    Returns
    -------
    labeled:
        Connected-component label map.

    components:
        List of component dictionaries sorted from largest
        to smallest physical volume.
    """
    binary_mask = mask.astype(bool)

    labeled, number_of_components = ndimage.label(
        binary_mask,
        structure=CONNECTIVITY
    )

    if number_of_components == 0:
        return labeled, []

    voxel_volume_mm3 = float(np.prod(spacing_zyx))

    component_voxel_counts = np.bincount(
        labeled.ravel()
    )[1:]

    components = []

    for index, voxel_count in enumerate(
        component_voxel_counts,
        start=1
    ):
        components.append({
            "component_id": int(index),
            "voxel_count": int(voxel_count),
            "volume_mm3": float(
                voxel_count * voxel_volume_mm3
            )
        })

    components.sort(
        key=lambda item: item["volume_mm3"],
        reverse=True
    )

    return labeled, components


def keep_components_by_volume(
    mask: np.ndarray,
    spacing_zyx: Tuple[float, float, float],
    minimum_volume_mm3: float = 0.0,
    maximum_components: Optional[int] = None
) -> np.ndarray:
    """
    Keep components that meet the minimum physical-volume threshold.

    If maximum_components is provided, only the largest eligible
    components are retained.
    """
    labeled, components = get_component_information(
        mask=mask,
        spacing_zyx=spacing_zyx
    )

    if len(components) == 0:
        return np.zeros_like(mask, dtype=bool)

    eligible_components = [
        component
        for component in components
        if component["volume_mm3"] >= minimum_volume_mm3
    ]

    if maximum_components is not None:
        eligible_components = eligible_components[
            :maximum_components
        ]

    retained_ids = [
        component["component_id"]
        for component in eligible_components
    ]

    if len(retained_ids) == 0:
        return np.zeros_like(mask, dtype=bool)

    return np.isin(labeled, retained_ids)


def keep_largest_components(
    mask: np.ndarray,
    spacing_zyx: Tuple[float, float, float],
    number_to_keep: int,
    minimum_volume_mm3: float = 0.0,
    fallback_keep_largest: bool = True
) -> np.ndarray:
    """
    Keep the largest connected components after volume filtering.

    Parameters
    ----------
    fallback_keep_largest:
        If every component is below the threshold, retain the single
        largest component instead of returning an empty mask.

        This avoids accidentally deleting a complete anatomical class
        because the configured threshold is too strict.
    """
    labeled, components = get_component_information(
        mask=mask,
        spacing_zyx=spacing_zyx
    )

    if len(components) == 0:
        return np.zeros_like(mask, dtype=bool)

    eligible_components = [
        component
        for component in components
        if component["volume_mm3"] >= minimum_volume_mm3
    ]

    if len(eligible_components) == 0:
        if not fallback_keep_largest:
            return np.zeros_like(mask, dtype=bool)

        eligible_components = [components[0]]

    selected_components = eligible_components[
        :max(1, number_to_keep)
    ]

    retained_ids = [
        component["component_id"]
        for component in selected_components
    ]

    return np.isin(labeled, retained_ids)


# ============================================================
# Spatial filtering
# ============================================================

def calculate_distance_to_mask(
    reference_mask: np.ndarray,
    spacing_zyx: Tuple[float, float, float]
) -> Optional[np.ndarray]:
    """
    Calculate the distance in millimeters to a reference mask.

    Returns None if the reference mask is empty.
    """
    reference_mask = reference_mask.astype(bool)

    if not np.any(reference_mask):
        return None

    return ndimage.distance_transform_edt(
        ~reference_mask,
        sampling=spacing_zyx
    )


def keep_components_close_to_mask(
    candidate_mask: np.ndarray,
    reference_mask: np.ndarray,
    spacing_zyx: Tuple[float, float, float],
    minimum_volume_mm3: float,
    maximum_distance_mm: float,
    maximum_components: Optional[int],
    fallback_keep_largest: bool = True
) -> np.ndarray:
    """
    Retain candidate components that are sufficiently large and
    sufficiently close to the reference structure.

    A component is retained when its minimum voxel-to-reference
    distance is no greater than maximum_distance_mm.
    """
    labeled, components = get_component_information(
        mask=candidate_mask,
        spacing_zyx=spacing_zyx
    )

    if len(components) == 0:
        return np.zeros_like(candidate_mask, dtype=bool)

    distance_map = calculate_distance_to_mask(
        reference_mask=reference_mask,
        spacing_zyx=spacing_zyx
    )

    # If the LA is missing, distance-based filtering cannot be used.
    # Fall back to physical volume and component count.
    if distance_map is None:
        return keep_largest_components(
            mask=candidate_mask,
            spacing_zyx=spacing_zyx,
            number_to_keep=(
                maximum_components
                if maximum_components is not None
                else len(components)
            ),
            minimum_volume_mm3=minimum_volume_mm3,
            fallback_keep_largest=fallback_keep_largest
        )

    eligible_components = []

    for component in components:
        component_id = component["component_id"]

        if component["volume_mm3"] < minimum_volume_mm3:
            continue

        component_mask = labeled == component_id

        minimum_distance_mm = float(
            distance_map[component_mask].min()
        )

        component_with_distance = component.copy()
        component_with_distance[
            "minimum_distance_mm"
        ] = minimum_distance_mm

        if minimum_distance_mm <= maximum_distance_mm:
            eligible_components.append(
                component_with_distance
            )

    # Sort primarily by volume. This avoids retaining tiny nearby
    # fragments before larger anatomically meaningful structures.
    eligible_components.sort(
        key=lambda item: item["volume_mm3"],
        reverse=True
    )

    if maximum_components is not None:
        eligible_components = eligible_components[
            :maximum_components
        ]

    if len(eligible_components) == 0:
        if not fallback_keep_largest:
            return np.zeros_like(
                candidate_mask,
                dtype=bool
            )

        # Conservative fallback:
        # choose the component with the best combination of proximity
        # and size. Distance is prioritized, then volume.
        fallback_candidates = []

        for component in components:
            component_id = component["component_id"]
            component_mask = labeled == component_id

            minimum_distance_mm = float(
                distance_map[component_mask].min()
            )

            fallback_candidates.append({
                **component,
                "minimum_distance_mm": minimum_distance_mm
            })

        fallback_candidates.sort(
            key=lambda item: (
                item["minimum_distance_mm"],
                -item["volume_mm3"]
            )
        )

        eligible_components = [fallback_candidates[0]]

    retained_ids = [
        component["component_id"]
        for component in eligible_components
    ]

    return np.isin(labeled, retained_ids)

def keep_components_by_distance_only(
    candidate_mask,
    reference_mask,
    spacing_zyx,
    maximum_distance_mm
):
    labeled, components = get_component_information(
        mask=candidate_mask,
        spacing_zyx=spacing_zyx
    )

    if len(components) == 0:
        return np.zeros_like(candidate_mask, dtype=bool)

    distance_map = calculate_distance_to_mask(
        reference_mask=reference_mask,
        spacing_zyx=spacing_zyx
    )

    if distance_map is None:
        # Do not modify PV if LA is unexpectedly absent.
        return candidate_mask.astype(bool)

    retained_ids = []

    for component in components:
        component_id = component["component_id"]
        component_mask = labeled == component_id

        minimum_distance_mm = float(
            distance_map[component_mask].min()
        )

        if minimum_distance_mm <= maximum_distance_mm:
            retained_ids.append(component_id)

    return np.isin(labeled, retained_ids)

# ============================================================
# Post-processing
# ============================================================

def postprocess_segmentation(
    segmentation: np.ndarray,
    spacing_zyx: Tuple[float, float, float],
    config: Dict
) -> np.ndarray:
    """
    Apply anatomy-aware post-processing to a multi-class prediction.

    Labels
    ------
    0: background
    1: LA
    2: LAA
    3: PV
    """
    segmentation = np.asarray(segmentation)

    unique_labels = set(
        int(label)
        for label in np.unique(segmentation)
    )

    allowed_labels = {
        BACKGROUND_LABEL,
        LA_LABEL,
        LAA_LABEL,
        PV_LABEL
    }

    unexpected_labels = unique_labels - allowed_labels

    if unexpected_labels:
        raise ValueError(
            f"Unexpected segmentation labels: "
            f"{sorted(unexpected_labels)}"
        )

    la_raw = segmentation == LA_LABEL
    laa_raw = segmentation == LAA_LABEL
    pv_raw = segmentation == PV_LABEL

    # --------------------------------------------------------
    # LA
    # --------------------------------------------------------

    la_processed = keep_largest_components(
        mask=la_raw,
        spacing_zyx=spacing_zyx,
        number_to_keep=int(
            config["LA"]["num_keep"]
        ),
        minimum_volume_mm3=float(
            config["LA"][
                "min_component_volume_mm3"
            ]
        ),
        fallback_keep_largest=True
    )

    # --------------------------------------------------------
    # LAA
    # --------------------------------------------------------

    laa_processed = keep_largest_components(
        mask=laa_raw,
        spacing_zyx=spacing_zyx,
        number_to_keep=int(
            config["LAA"]["num_keep"]
        ),
        minimum_volume_mm3=float(
            config["LAA"][
                "min_component_volume_mm3"
            ]
        ),
        fallback_keep_largest=True
    )

    # --------------------------------------------------------
    # PV
    # --------------------------------------------------------
    ''' Version 4: PV filtering is now based on proximity to the LA mask.
    pv_processed = keep_components_close_to_mask(
        candidate_mask=pv_raw,
        reference_mask=la_processed,
        spacing_zyx=spacing_zyx,
        minimum_volume_mm3=float(
            config["PV"][
                "min_component_volume_mm3"
            ]
        ),
        maximum_distance_mm=float(
            config["PV"]["max_distance_mm"]
        ),
        maximum_components=int(
            config["PV"]["max_components"]
        ),
        fallback_keep_largest=True
    )
    
    # test B:  PV: conservative removal of tiny isolated components
    pv_processed = keep_components_by_volume(
    mask=pv_raw,
    spacing_zyx=spacing_zyx,
    minimum_volume_mm3=float(
        config["PV"]["min_component_volume_mm3"]
    ),
    maximum_components=None))


    '''
    # test B:  PV: conservative removal of tiny isolated components
    pv_processed = keep_components_by_volume(
        mask=pv_raw,
        spacing_zyx=spacing_zyx,
        minimum_volume_mm3=float(
            config["PV"]["min_component_volume_mm3"]
        ),
        maximum_components=None)
    

    # --------------------------------------------------------
    # Reconstruct multi-class segmentation
    # --------------------------------------------------------

    output = np.zeros_like(
        segmentation,
        dtype=np.uint8
    )

    # Assign LA first, then LAA and PV. In a standard multiclass
    # prediction, masks should not overlap, but this assignment order
    # provides deterministic behavior if any overlap appears.
    output[la_processed] = LA_LABEL
    output[laa_processed] = LAA_LABEL
    output[pv_processed] = PV_LABEL

    return output


# ============================================================
# Processing reports
# ============================================================

def summarize_class_change(
    raw_segmentation: np.ndarray,
    processed_segmentation: np.ndarray,
    class_label: int,
    spacing_zyx: Tuple[float, float, float]
) -> Dict:
    """
    Summarize how post-processing changed one class.
    """
    voxel_volume_mm3 = float(np.prod(spacing_zyx))

    raw_voxels = int(
        np.sum(raw_segmentation == class_label)
    )

    processed_voxels = int(
        np.sum(processed_segmentation == class_label)
    )

    if raw_voxels > 0:
        retained_ratio = (
            processed_voxels / raw_voxels
        )
    else:
        retained_ratio = None

    return {
        "raw_voxels": raw_voxels,
        "processed_voxels": processed_voxels,
        "raw_volume_mm3": (
            raw_voxels * voxel_volume_mm3
        ),
        "processed_volume_mm3": (
            processed_voxels * voxel_volume_mm3
        ),
        "retained_ratio": retained_ratio
    }


def print_case_summary(
    case_name: str,
    raw_segmentation: np.ndarray,
    processed_segmentation: np.ndarray,
    spacing_zyx: Tuple[float, float, float]
) -> None:
    """
    Print a concise post-processing summary.
    """
    class_names = {
        LA_LABEL: "LA",
        LAA_LABEL: "LAA",
        PV_LABEL: "PV"
    }

    summary_parts = []

    for class_label, class_name in class_names.items():
        change = summarize_class_change(
            raw_segmentation=raw_segmentation,
            processed_segmentation=processed_segmentation,
            class_label=class_label,
            spacing_zyx=spacing_zyx
        )

        retained_ratio = change["retained_ratio"]

        if retained_ratio is None:
            retained_text = "NA"
        else:
            retained_text = f"{retained_ratio:.3f}"

        summary_parts.append(
            f"{class_name}: "
            f"{change['raw_voxels']}→"
            f"{change['processed_voxels']} "
            f"(retained={retained_text})"
        )

    print(
        f"[OK] {case_name} | "
        + " | ".join(summary_parts)
    )


# ============================================================
# Directory processing
# ============================================================

def find_nifti_files(
    input_dir: str
) -> List[Path]:
    """
    Recursively find .nii and .nii.gz files.
    """
    input_path = Path(input_dir)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input directory not found: {input_dir}"
        )

    nifti_files = [
        path
        for path in input_path.rglob("*")
        if path.is_file()
        and (
            path.name.endswith(".nii.gz")
            or path.name.endswith(".nii")
        )
    ]

    return sorted(nifti_files)


def process_file(
    input_path: Path,
    output_path: Path,
    config: Dict,
    overwrite: bool = False
) -> bool:
    """
    Post-process one segmentation file.

    Returns True when processed, False when skipped.
    """
    if output_path.exists() and not overwrite:
        print(
            f"[SKIP] Output already exists: "
            f"{output_path}"
        )
        return False

    raw_segmentation, reference_image, spacing_zyx = (
        load_segmentation(str(input_path))
    )

    processed_segmentation = postprocess_segmentation(
        segmentation=raw_segmentation,
        spacing_zyx=spacing_zyx,
        config=config
    )

    save_segmentation(
        segmentation=processed_segmentation,
        reference_image=reference_image,
        output_path=str(output_path)
    )

    print_case_summary(
        case_name=input_path.name,
        raw_segmentation=raw_segmentation,
        processed_segmentation=processed_segmentation,
        spacing_zyx=spacing_zyx
    )

    return True


def process_directory(
    input_dir: str,
    output_dir: str,
    config: Dict,
    overwrite: bool = False,
    add_pred_suffix: bool=False,
    split_into_case_folders=False,
) -> None:
    """
    Post-process all NIfTI files while preserving directory structure.
    """
    input_root = Path(input_dir).resolve()
    output_root = Path(output_dir).resolve()

    files = find_nifti_files(str(input_root))

    if len(files) == 0:
        raise FileNotFoundError(
            f"No NIfTI files found in: {input_root}"
        )

    print(f"Input directory:  {input_root}")
    print(f"Output directory: {output_root}")
    print(f"Files found:      {len(files)}")

    processed_count = 0
    skipped_count = 0
    failed_count = 0

    for input_path in files:
        #relative_path = input_path.relative_to(
        #    input_root)

        #output_path = output_root / relative_path

        case_id = input_path.name.replace(".nii.gz", "")

        if add_pred_suffix:
            out_name = f"{case_id}_pred.nii.gz"
        else:
            out_name = f"{case_id}.nii.gz"

        # Output directory
        if split_into_case_folders:
            case_folder = output_root / f"val_{int(case_id)}"
            case_folder.mkdir(parents=True, exist_ok=True)
            output_path = case_folder / out_name
        else:
            output_path = output_root / out_name    


        try:
            was_processed = process_file(
                input_path=input_path,
                output_path=output_path,
                config=config,
                overwrite=overwrite
            )

            if was_processed:
                processed_count += 1
            else:
                skipped_count += 1

        except Exception as error:
            failed_count += 1

            print(
                f"[ERROR] {input_path}: {error}"
            )

    print("")
    print("Post-processing complete.")
    print(f"Processed: {processed_count}")
    print(f"Skipped:   {skipped_count}")
    print(f"Failed:    {failed_count}")

    if failed_count > 0:
        raise RuntimeError(
            f"Post-processing failed for "
            f"{failed_count} file(s)."
        )


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Apply anatomy-aware post-processing to "
            "LA, LAA, and PV segmentation predictions."
        )
    )

    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help=(
            "Directory containing raw prediction "
            "NIfTI files."
        )
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help=(
            "Directory where post-processed predictions "
            "will be saved."
        )
    )

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to postprocessing_thresholds.json."
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files."
    )

    parser.add_argument( '--add_pred_suffix', action='store_true', help='Rename output to *_pred.nii.gz')

    parser.add_argument('--split_into_case_folders',action='store_true',help='Create val_xxxx folders for each case')


    args = parser.parse_args()

    config = load_postprocessing_config(
        args.config
    )

    print("Post-processing parameters:")
    print(
        json.dumps(
            config,
            indent=4,
            ensure_ascii=False
        )
    )
    print("")

    process_directory(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        config=config,
        overwrite=args.overwrite,
        add_pred_suffix=args.add_pred_suffix,
        split_into_case_folders=args.split_into_case_folders
    )


if __name__ == "__main__":
    main()