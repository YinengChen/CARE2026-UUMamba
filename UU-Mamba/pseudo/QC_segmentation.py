import os
import argparse
import json
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage


# ============================================================
# Configuration
# ============================================================


CLASS_INFO = {
    1: "LA",
    2: "LAA",
    3: "PV"
}

CONNECTIVITY = ndimage.generate_binary_structure(
    rank=3,
    connectivity=1
)


# ============================================================
# File utilities
# ============================================================

def get_nii_files(input_dir):
    """
    Recursively find all .nii.gz files.
    """
    nii_files = []

    for root, _, files in os.walk(input_dir):
        for filename in files:
            if filename.endswith(".nii.gz"):
                nii_files.append(os.path.join(root, filename))

    return sorted(nii_files)


def get_case_id(file_path):
    """
    Extract case ID from filename.

    Examples
    --------
    0001.nii.gz        -> 0001
    0001_pred.nii.gz   -> 0001
    val_0001.nii.gz    -> 0001
    """
    filename = os.path.basename(file_path)

    case_id = filename.replace(".nii.gz", "")
    case_id = case_id.replace("_pred", "")

    if case_id.startswith("val_"):
        case_id = case_id.replace("val_", "", 1)

    if case_id.startswith("test_"):
        case_id = case_id.replace("test_", "", 1)

    return case_id


def load_segmentation(file_path):
    """
    Load a NIfTI segmentation.

    Returns
    -------
    seg : np.ndarray
        Segmentation in z, y, x order.
    spacing_zyx : tuple
        Spacing in z, y, x order.
    image : sitk.Image
        Original SimpleITK image object.
    """
    image = sitk.ReadImage(file_path)
    seg = sitk.GetArrayFromImage(image)

    # SimpleITK gives spacing in x, y, z order.
    spacing_xyz = image.GetSpacing()
    spacing_zyx = spacing_xyz[::-1]

    return seg, spacing_zyx, image



# ============================================================
# Connected-component metrics
# ============================================================

def calculate_component_metrics(
    mask,
    spacing_zyx,
    major_k=1
):
    """
    Calculate connected-component and volume metrics for one class.

    Parameters
    ----------
    mask : np.ndarray
        Binary mask.
    spacing_zyx : tuple
        Image spacing in z, y, x order.
    major_k : int
        Number of largest components considered anatomically important.
        Recommended:
            LA  = 1
            LAA = 1
            PV  = 4 or another calibrated value

    Returns
    -------
    dict
        Component and volume metrics.
    """
    mask = mask.astype(bool)

    voxel_volume_mm3 = float(np.prod(spacing_zyx))
    total_voxels = int(mask.sum())
    total_volume_mm3 = total_voxels * voxel_volume_mm3

    labeled, n_components = ndimage.label(
        mask,
        structure=CONNECTIVITY
    )

    empty_result = {
        "present": False,
        "voxel_count": 0,
        "volume_mm3": 0.0,
        "volume_ml": 0.0,
        "n_components": 0,
        "largest_component_voxels": 0,
        "largest_component_volume_mm3": 0.0,
        "largest_component_ratio": 0.0,
        "smallest_component_voxels": 0,
        "smallest_component_ratio": 0.0,
        "major_component_coverage": 0.0,
        "fragment_ratio": 0.0,
        "component_sizes_voxels": "",
        "component_volumes_mm3": ""
    }

    if n_components == 0:
        return empty_result

    component_sizes = np.bincount(labeled.ravel())[1:]
    component_sizes = np.asarray(component_sizes, dtype=np.int64)
    component_sizes = np.sort(component_sizes)[::-1]

    component_volumes = (
        component_sizes.astype(float) * voxel_volume_mm3
    )

    largest_component_voxels = int(component_sizes[0])
    smallest_component_voxels = int(component_sizes[-1])

    largest_component_ratio = (
        largest_component_voxels / total_voxels
        if total_voxels > 0
        else 0.0
    )

    smallest_component_ratio = (
        smallest_component_voxels / total_voxels
        if total_voxels > 0
        else 0.0
    )

    effective_k = min(major_k, len(component_sizes))

    major_component_coverage = (
        component_sizes[:effective_k].sum() / total_voxels
        if total_voxels > 0
        else 0.0
    )

    fragment_ratio = 1.0 - major_component_coverage

    return {
        "present": True,
        "voxel_count": total_voxels,
        "volume_mm3": float(total_volume_mm3),
        "volume_ml": float(total_volume_mm3 / 1000.0),
        "n_components": int(n_components),
        "largest_component_voxels": largest_component_voxels,
        "largest_component_volume_mm3": float(
            component_volumes[0]
        ),
        "largest_component_ratio": float(
            largest_component_ratio
        ),
        "smallest_component_voxels": smallest_component_voxels,
        "smallest_component_ratio": float(
            smallest_component_ratio
        ),
        "major_component_coverage": float(
            major_component_coverage
        ),
        "fragment_ratio": float(fragment_ratio),

        # Save as strings so they can be written to CSV.
        "component_sizes_voxels": ",".join(
            map(str, component_sizes.tolist())
        ),
        "component_volumes_mm3": ",".join(
            f"{x:.3f}" for x in component_volumes.tolist()
        )
    }


# ============================================================
# Spatial relationship metrics
# ============================================================

def minimum_distance_between_masks(
    mask_a,
    mask_b,
    spacing_zyx
):
    """
    Calculate minimum physical distance in millimeters between two masks.

    Returns NaN if either mask is empty.

    Distance equals 0 when the masks touch or overlap.
    """
    mask_a = mask_a.astype(bool)
    mask_b = mask_b.astype(bool)

    if not np.any(mask_a) or not np.any(mask_b):
        return np.nan

    distance_to_b = ndimage.distance_transform_edt(
        ~mask_b,
        sampling=spacing_zyx
    )

    return float(distance_to_b[mask_a].min())


def masks_touch(mask_a, mask_b):
    """
    Determine whether two structures touch under 6-connectivity.
    """
    mask_a = mask_a.astype(bool)
    mask_b = mask_b.astype(bool)

    if not np.any(mask_a) or not np.any(mask_b):
        return False

    dilated_a = ndimage.binary_dilation(
        mask_a,
        structure=CONNECTIVITY,
        iterations=1
    )

    return bool(np.any(dilated_a & mask_b))


# ============================================================
# Case-level QC
# ============================================================

def calculate_case_qc_metrics(
    seg,
    spacing_zyx,
    case_id,
    source_type,
    file_path=None
):
    """
    Calculate QC metrics for ground truth, raw prediction,
    or post-processed prediction.

    Labels
    ------
    0 = background
    1 = LA
    2 = LAA
    3 = PV
    """
    seg = np.asarray(seg)

    unique_labels = np.unique(seg)
    unexpected_labels = [
        int(x)
        for x in unique_labels
        if x not in [0, 1, 2, 3]
    ]

    result = {
        "case_id": case_id,
        "source_type": source_type,
        "file_path": file_path if file_path is not None else "",
        "shape_z": int(seg.shape[0]),
        "shape_y": int(seg.shape[1]),
        "shape_x": int(seg.shape[2]),
        "spacing_z": float(spacing_zyx[0]),
        "spacing_y": float(spacing_zyx[1]),
        "spacing_x": float(spacing_zyx[2]),
        "voxel_volume_mm3": float(np.prod(spacing_zyx)),
        "unexpected_labels": ",".join(map(str, unexpected_labels)),
        "has_unexpected_labels": len(unexpected_labels) > 0
    }

    class_masks = {
        "LA": seg == 1,
        "LAA": seg == 2,
        "PV": seg == 3
    }

    major_component_counts = {
        "LA": 1,
        "LAA": 1,
        "PV": 4
    }

    all_class_metrics = {}

    for class_name, mask in class_masks.items():
        metrics = calculate_component_metrics(
            mask=mask,
            spacing_zyx=spacing_zyx,
            major_k=major_component_counts[class_name]
        )

        all_class_metrics[class_name] = metrics

        for metric_name, value in metrics.items():
            result[f"{class_name}_{metric_name}"] = value

    # --------------------------------------------------------
    # Volume ratios
    # --------------------------------------------------------

    la_volume = all_class_metrics["LA"]["volume_mm3"]
    laa_volume = all_class_metrics["LAA"]["volume_mm3"]
    pv_volume = all_class_metrics["PV"]["volume_mm3"]

    result["LAA_to_LA_volume_ratio"] = (
        laa_volume / la_volume
        if la_volume > 0
        else np.nan
    )

    result["PV_to_LA_volume_ratio"] = (
        pv_volume / la_volume
        if la_volume > 0
        else np.nan
    )

    result["LAA_to_total_foreground_ratio"] = (
        laa_volume / (la_volume + laa_volume + pv_volume)
        if (la_volume + laa_volume + pv_volume) > 0
        else np.nan
    )

    result["PV_to_total_foreground_ratio"] = (
        pv_volume / (la_volume + laa_volume + pv_volume)
        if (la_volume + laa_volume + pv_volume) > 0
        else np.nan
    )

    # --------------------------------------------------------
    # Spatial relationships
    # --------------------------------------------------------

    la_mask = class_masks["LA"]
    laa_mask = class_masks["LAA"]
    pv_mask = class_masks["PV"]

    result["LAA_to_LA_min_distance_mm"] = (
        minimum_distance_between_masks(
            laa_mask,
            la_mask,
            spacing_zyx
        )
    )

    result["PV_to_LA_min_distance_mm"] = (
        minimum_distance_between_masks(
            pv_mask,
            la_mask,
            spacing_zyx
        )
    )

    result["LAA_touches_LA"] = masks_touch(
        laa_mask,
        la_mask
    )

    result["PV_touches_LA"] = masks_touch(
        pv_mask,
        la_mask
    )

    # --------------------------------------------------------
    # Basic failure flags
    # --------------------------------------------------------

    result["LA_missing"] = not all_class_metrics["LA"]["present"]
    result["LAA_missing"] = not all_class_metrics["LAA"]["present"]
    result["PV_missing"] = not all_class_metrics["PV"]["present"]

    result["n_missing_classes"] = int(
        result["LA_missing"]
        + result["LAA_missing"]
        + result["PV_missing"]
    )

    result["any_class_missing"] = (
        result["n_missing_classes"] > 0
    )

    total_foreground_voxels = int(np.sum(seg > 0))

    result["total_foreground_voxels"] = total_foreground_voxels
    result["total_foreground_volume_mm3"] = float(
        total_foreground_voxels * np.prod(spacing_zyx)
    )

    result["empty_segmentation"] = (
        total_foreground_voxels == 0
    )

    return result



# ============================================================
# Raw versus post-processing comparison
# ============================================================

def compare_raw_and_postprocessed(
    raw_seg,
    pp_seg,
    spacing_zyx,
    case_id,
    raw_file_path="",
    pp_file_path=""
):
    """
    Compare raw prediction and post-processed prediction.

    This measures how much of each predicted class remains after
    post-processing.
    """
    if raw_seg.shape != pp_seg.shape:
        raise ValueError(
            f"Shape mismatch for case {case_id}: "
            f"raw={raw_seg.shape}, postprocessed={pp_seg.shape}"
        )

    voxel_volume_mm3 = float(np.prod(spacing_zyx))

    result = {
        "case_id": case_id,
        "raw_file_path": raw_file_path,
        "postprocessed_file_path": pp_file_path
    }

    for class_id, class_name in CLASS_INFO.items():
        raw_mask = raw_seg == class_id
        pp_mask = pp_seg == class_id

        raw_voxels = int(raw_mask.sum())
        pp_voxels = int(pp_mask.sum())

        raw_volume_mm3 = raw_voxels * voxel_volume_mm3
        pp_volume_mm3 = pp_voxels * voxel_volume_mm3

        if raw_voxels > 0:
            retained_ratio = pp_voxels / raw_voxels
            removed_ratio = 1.0 - retained_ratio
        else:
            retained_ratio = np.nan
            removed_ratio = np.nan

        removed_voxels = max(raw_voxels - pp_voxels, 0)
        added_voxels = int(np.sum(pp_mask & ~raw_mask))

        result[f"{class_name}_raw_voxels"] = raw_voxels
        result[f"{class_name}_pp_voxels"] = pp_voxels
        result[f"{class_name}_removed_voxels"] = removed_voxels
        result[f"{class_name}_added_voxels"] = added_voxels

        result[f"{class_name}_raw_volume_mm3"] = float(
            raw_volume_mm3
        )
        result[f"{class_name}_pp_volume_mm3"] = float(
            pp_volume_mm3
        )

        result[f"{class_name}_retained_ratio"] = float(
            retained_ratio
        ) if not np.isnan(retained_ratio) else np.nan

        result[f"{class_name}_removed_ratio"] = float(
            removed_ratio
        ) if not np.isnan(removed_ratio) else np.nan

    return result


# ============================================================
# Directory-level QC
# ============================================================

def run_qc_on_directory(
    input_dir,
    source_type,
    output_csv
):
    """
    Run QC on one directory.

    source_type must be one of:
        ground_truth
        raw_prediction
        postprocessed_prediction
    """
    valid_source_types = {
        "ground_truth",
        "raw_prediction",
        "postprocessed_prediction"
    }

    if source_type not in valid_source_types:
        raise ValueError(
            f"Invalid source_type: {source_type}. "
            f"Choose from {sorted(valid_source_types)}."
        )

    files = get_nii_files(input_dir)

    if len(files) == 0:
        raise FileNotFoundError(
            f"No .nii.gz files found in {input_dir}"
        )

    print(
        f"Found {len(files)} files for {source_type} QC."
    )

    all_results = []

    for file_path in files:
        case_id = get_case_id(file_path)

        try:
            seg, spacing_zyx, _ = load_segmentation(file_path)

            metrics = calculate_case_qc_metrics(
                seg=seg,
                spacing_zyx=spacing_zyx,
                case_id=case_id,
                source_type=source_type,
                file_path=file_path
            )

            all_results.append(metrics)

            print(
                f"[{source_type}] Processed case {case_id}"
            )

        except Exception as error:
            print(
                f"[ERROR] Failed case {case_id}: {error}"
            )

            all_results.append({
                "case_id": case_id,
                "source_type": source_type,
                "file_path": file_path,
                "processing_error": str(error)
            })

    result_df = pd.DataFrame(all_results)
    result_df.to_csv(output_csv, index=False)

    print(f"Saved QC metrics to: {output_csv}")

    return result_df


# ============================================================
# Pair raw and post-processed files
# ============================================================

def build_case_file_map(input_dir):
    """
    Map case IDs to file paths.
    """
    file_map = {}

    for file_path in get_nii_files(input_dir):
        case_id = get_case_id(file_path)

        if case_id in file_map:
            print(
                f"Warning: duplicate case ID {case_id}. "
                f"Using {file_path}"
            )

        file_map[case_id] = file_path

    return file_map


def compare_raw_and_postprocessed_directories(
    raw_dir,
    postprocessed_dir,
    output_csv
):
    """
    Compare matching raw and post-processed predictions.
    """
    raw_map = build_case_file_map(raw_dir)
    pp_map = build_case_file_map(postprocessed_dir)

    common_case_ids = sorted(
        set(raw_map.keys()) & set(pp_map.keys())
    )

    missing_pp = sorted(
        set(raw_map.keys()) - set(pp_map.keys())
    )

    missing_raw = sorted(
        set(pp_map.keys()) - set(raw_map.keys())
    )

    if missing_pp:
        print(
            "Cases missing post-processed predictions:",
            missing_pp
        )

    if missing_raw:
        print(
            "Cases missing raw predictions:",
            missing_raw
        )

    if len(common_case_ids) == 0:
        raise ValueError(
            "No matching raw and post-processed cases were found."
        )

    all_results = []

    for case_id in common_case_ids:
        raw_path = raw_map[case_id]
        pp_path = pp_map[case_id]

        try:
            raw_seg, raw_spacing_zyx, raw_img = (
                load_segmentation(raw_path)
            )

            pp_seg, pp_spacing_zyx, pp_img = (
                load_segmentation(pp_path)
            )

            if not np.allclose(
                raw_spacing_zyx,
                pp_spacing_zyx
            ):
                raise ValueError(
                    f"Spacing mismatch: "
                    f"raw={raw_spacing_zyx}, "
                    f"pp={pp_spacing_zyx}"
                )

            if raw_img.GetOrigin() != pp_img.GetOrigin():
                print(
                    f"Warning: origin differs for case {case_id}"
                )

            if raw_img.GetDirection() != pp_img.GetDirection():
                print(
                    f"Warning: direction differs for case {case_id}"
                )

            metrics = compare_raw_and_postprocessed(
                raw_seg=raw_seg,
                pp_seg=pp_seg,
                spacing_zyx=raw_spacing_zyx,
                case_id=case_id,
                raw_file_path=raw_path,
                pp_file_path=pp_path
            )

            all_results.append(metrics)

            print(f"[comparison] Processed case {case_id}")

        except Exception as error:
            print(
                f"[ERROR] Comparison failed for "
                f"{case_id}: {error}"
            )

            all_results.append({
                "case_id": case_id,
                "raw_file_path": raw_path,
                "postprocessed_file_path": pp_path,
                "processing_error": str(error)
            })

    result_df = pd.DataFrame(all_results)
    result_df.to_csv(output_csv, index=False)

    print(f"Saved comparison metrics to: {output_csv}")

    return result_df


# ============================================================
# Summary statistics
# ============================================================

def create_qc_summary(
    case_metrics_csv,
    summary_csv
):
    """
    Create numerical summary statistics from case-level QC metrics.
    """
    df = pd.read_csv(case_metrics_csv)

    numeric_columns = df.select_dtypes(
        include=[np.number]
    ).columns

    summary_rows = []

    for column in numeric_columns:
        values = df[column].dropna()

        if len(values) == 0:
            continue

        summary_rows.append({
            "metric": column,
            "n": int(values.shape[0]),
            "min": float(values.min()),
            "p01": float(values.quantile(0.01)),
            "p025": float(values.quantile(0.025)),
            "p05": float(values.quantile(0.05)),
            "q1": float(values.quantile(0.25)),
            "median": float(values.median()),
            "q3": float(values.quantile(0.75)),
            "p95": float(values.quantile(0.95)),
            "p975": float(values.quantile(0.975)),
            "p99": float(values.quantile(0.99)),
            "max": float(values.max()),
            "mean": float(values.mean()),
            "std": float(values.std())
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(summary_csv, index=False)

    print(f"Saved summary to: {summary_csv}")

    return summary_df


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run unified QC for ground truth, raw predictions, "
            "or post-processed predictions."
        )
    )

    parser.add_argument(
        "--input_dir",
        type=str,
        default=None,
        help="Directory containing segmentation masks."
    )

    parser.add_argument(
        "--source_type",
        type=str,
        choices=[
            "ground_truth",
            "raw_prediction",
            "postprocessed_prediction"
        ],
        default=None,
        help="Type of segmentation being evaluated."
    )

    parser.add_argument(
        "--output_csv",
        type=str,
        default=None,
        help="Output CSV for case-level QC metrics."
    )

    parser.add_argument(
        "--summary_csv",
        type=str,
        default=None,
        help="Optional output CSV for summary statistics."
    )

    parser.add_argument(
        "--raw_dir",
        type=str,
        default=None,
        help="Raw prediction directory for raw-versus-PP comparison."
    )

    parser.add_argument(
        "--postprocessed_dir",
        type=str,
        default=None,
        help="Post-processed prediction directory for comparison."
    )

    parser.add_argument(
        "--comparison_csv",
        type=str,
        default=None,
        help="Output CSV for raw-versus-postprocessed comparison."
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Run standalone QC
    # --------------------------------------------------------

    if args.input_dir is not None:
        if args.source_type is None:
            raise ValueError(
                "--source_type is required when using --input_dir."
            )

        if args.output_csv is None:
            raise ValueError(
                "--output_csv is required when using --input_dir."
            )

        run_qc_on_directory(
            input_dir=args.input_dir,
            source_type=args.source_type,
            output_csv=args.output_csv
        )

        if args.summary_csv is not None:
            create_qc_summary(
                case_metrics_csv=args.output_csv,
                summary_csv=args.summary_csv
            )

    # --------------------------------------------------------
    # Compare raw versus post-processed predictions
    # --------------------------------------------------------

    if (
        args.raw_dir is not None
        or args.postprocessed_dir is not None
    ):
        if args.raw_dir is None:
            raise ValueError(
                "--raw_dir is required for comparison."
            )

        if args.postprocessed_dir is None:
            raise ValueError(
                "--postprocessed_dir is required for comparison."
            )

        if args.comparison_csv is None:
            raise ValueError(
                "--comparison_csv is required for comparison."
            )

        compare_raw_and_postprocessed_directories(
            raw_dir=args.raw_dir,
            postprocessed_dir=args.postprocessed_dir,
            output_csv=args.comparison_csv
        )

    if (
        args.input_dir is None
        and args.raw_dir is None
        and args.postprocessed_dir is None
    ):
        parser.error(
            "Provide either --input_dir for standalone QC, "
            "or --raw_dir and --postprocessed_dir for comparison."
        )


if __name__ == "__main__":
    main()

