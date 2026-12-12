import argparse
import json
import math
import os
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


# ============================================================
# Helper functions
# ============================================================

def to_python_number(value: Any) -> Optional[float]:
    """
    Convert a pandas/numpy value to a JSON-safe Python float.

    Returns None for NaN, infinity, or nonnumeric values.
    """
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None

    if not math.isfinite(value):
        return None

    return value


def get_summary_value(
    summary_df: pd.DataFrame,
    metric: str,
    statistic: str,
    required: bool = True
) -> Optional[float]:
    """
    Retrieve one statistic for one metric from the summary table.

    Expected summary format:
        metric, n, min, p01, p025, p05, q1, median,
        q3, p95, p975, p99, max, mean, std
    """
    if metric not in summary_df.index:
        message = f"Metric not found in summary CSV: {metric}"

        if required:
            raise KeyError(message)

        print(f"Warning: {message}")
        return None

    if statistic not in summary_df.columns:
        raise KeyError(
            f"Statistic column '{statistic}' was not found. "
            f"Available columns: {list(summary_df.columns)}"
        )

    value = summary_df.loc[metric, statistic]

    # Protect against duplicate metric rows.
    if isinstance(value, pd.Series):
        print(
            f"Warning: duplicate rows found for metric '{metric}'. "
            f"Using the first row."
        )
        value = value.iloc[0]

    value = to_python_number(value)

    if value is None and required:
        raise ValueError(
            f"Invalid value for metric='{metric}', "
            f"statistic='{statistic}'."
        )

    return value


def clamp(value: float, lower: float, upper: float) -> float:
    """
    Restrict a number to a specified interval.
    """
    return max(lower, min(value, upper))


def round_float(value: Optional[float], digits: int = 6):
    """
    Round a number while preserving None.
    """
    if value is None:
        return None

    return round(float(value), digits)


def floor_integer(value: float, minimum: int = 0) -> int:
    """
    Convert to a conservative lower integer threshold.
    """
    return max(minimum, int(math.floor(value)))


def ceil_integer(value: float, minimum: int = 0) -> int:
    """
    Convert to a conservative upper integer threshold.
    """
    return max(minimum, int(math.ceil(value)))


def write_json(data: Dict[str, Any], output_path: str) -> None:
    """
    Save a dictionary as formatted JSON.
    """
    output_parent = os.path.dirname(
        os.path.abspath(output_path)
    )

    os.makedirs(output_parent, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    print(f"Saved: {output_path}")


# ============================================================
# Post-processing thresholds
# ============================================================

def generate_postprocessing_thresholds(
    summary_df: pd.DataFrame,
    min_volume_statistic: str = "p025",
    pv_component_statistic: str = "p975",
    min_volume_scale: float = 0.25,
    pv_max_components_buffer: int = 1,
    pv_max_distance_mm: float = 8.0
) -> Dict[str, Any]:
    """
    Generate thresholds used directly by post-processing.

    Important
    ---------
    The total anatomical volume of a structure is much larger than
    the small-component threshold needed for post-processing.

    Therefore, the minimum component volume is calculated as:

        GT lower-percentile total volume × min_volume_scale

    For example, if LA p2.5 total volume is 10,000 mm3 and
    min_volume_scale is 0.25, the component threshold is 2,500 mm3.

    This is intentionally more permissive than requiring a component
    to have the full lower-percentile anatomical volume.
    """

    if not 0 < min_volume_scale <= 1:
        raise ValueError(
            "--min_volume_scale must be greater than 0 "
            "and no greater than 1."
        )

    la_lower_volume = get_summary_value(
        summary_df,
        "LA_volume_mm3",
        min_volume_statistic
    )

    laa_lower_volume = get_summary_value(
        summary_df,
        "LAA_volume_mm3",
        min_volume_statistic
    )

    pv_lower_volume = get_summary_value(
        summary_df,
        "PV_volume_mm3",
        min_volume_statistic
    )

    pv_max_components_reference = get_summary_value(
        summary_df,
        "PV_n_components",
        pv_component_statistic
    )

    pv_max_components = (
        ceil_integer(pv_max_components_reference, minimum=1)
        + pv_max_components_buffer
    )

    thresholds = {
        "metadata": {
            "source": "ground_truth_qc_summary.csv",
            "purpose": "postprocessing",
            "minimum_volume_statistic": min_volume_statistic,
            "minimum_component_volume_scale": min_volume_scale,
            "pv_component_statistic": pv_component_statistic,
            "pv_component_buffer": pv_max_components_buffer,
            "notes": [
                (
                    "Minimum component-volume thresholds are derived "
                    "from lower-percentile total anatomical volumes "
                    "and scaled down for component filtering."
                ),
                (
                    "PV maximum distance cannot usually be calibrated "
                    "from ground truth because correctly annotated PV "
                    "commonly touches the LA. It is supplied as a "
                    "separate configurable parameter."
                )
            ]
        },

        "LA": {
            "num_keep": 1,
            "min_component_volume_mm3": round_float(
                la_lower_volume * min_volume_scale,
                digits=3
            )
        },

        "LAA": {
            "num_keep": 1,
            "min_component_volume_mm3": round_float(
                laa_lower_volume * min_volume_scale,
                digits=3
            )
        },

        "PV": {
            "min_component_volume_mm3": round_float(
                pv_lower_volume * min_volume_scale,
                digits=3
            ),
            "max_components": int(pv_max_components),
            "max_distance_mm": round_float(
                pv_max_distance_mm,
                digits=3
            )
        }
    }

    return thresholds


# ============================================================
# QC thresholds
# ============================================================

def build_range(
    summary_df: pd.DataFrame,
    metric: str,
    lower_statistic: str,
    upper_statistic: str,
    lower_scale: float = 1.0,
    upper_scale: float = 1.0,
    clamp_lower: Optional[float] = None,
    clamp_upper: Optional[float] = None,
    required: bool = True
) -> Optional[Dict[str, float]]:
    """
    Build a lower/upper QC interval for one metric.
    """
    lower = get_summary_value(
        summary_df,
        metric,
        lower_statistic,
        required=required
    )

    upper = get_summary_value(
        summary_df,
        metric,
        upper_statistic,
        required=required
    )

    if lower is None or upper is None:
        return None

    lower *= lower_scale
    upper *= upper_scale

    if clamp_lower is not None:
        lower = max(lower, clamp_lower)

    if clamp_upper is not None:
        upper = min(upper, clamp_upper)

    if lower > upper:
        raise ValueError(
            f"Invalid range for {metric}: "
            f"lower={lower}, upper={upper}"
        )

    return {
        "min": round_float(lower),
        "max": round_float(upper)
    }


def build_upper_limit(
    summary_df: pd.DataFrame,
    metric: str,
    statistic: str,
    scale: float = 1.0,
    clamp_upper: Optional[float] = None,
    required: bool = True
) -> Optional[float]:
    """
    Build a QC upper limit.
    """
    value = get_summary_value(
        summary_df,
        metric,
        statistic,
        required=required
    )

    if value is None:
        return None

    value *= scale

    if clamp_upper is not None:
        value = min(value, clamp_upper)

    return round_float(value)


def build_lower_limit(
    summary_df: pd.DataFrame,
    metric: str,
    statistic: str,
    scale: float = 1.0,
    clamp_lower: Optional[float] = None,
    required: bool = True
) -> Optional[float]:
    """
    Build a QC lower limit.
    """
    value = get_summary_value(
        summary_df,
        metric,
        statistic,
        required=required
    )

    if value is None:
        return None

    value *= scale

    if clamp_lower is not None:
        value = max(value, clamp_lower)

    return round_float(value)


def remove_none_values(data: Any) -> Any:
    """
    Recursively remove dictionary entries whose value is None.

    Empty dictionaries are also removed.
    """
    if isinstance(data, dict):
        cleaned = {}

        for key, value in data.items():
            value = remove_none_values(value)

            if value is None:
                continue

            if isinstance(value, dict) and len(value) == 0:
                continue

            cleaned[key] = value

        return cleaned

    if isinstance(data, list):
        return [
            remove_none_values(value)
            for value in data
            if value is not None
        ]

    return data


def generate_qc_thresholds(
    summary_df: pd.DataFrame,
    lower_statistic: str = "p025",
    upper_statistic: str = "p975",
    volume_lower_scale: float = 0.80,
    volume_upper_scale: float = 1.20,
    ratio_lower_scale: float = 0.80,
    ratio_upper_scale: float = 1.20,
    fragment_upper_scale: float = 1.20,
    component_upper_buffer: int = 2
) -> Dict[str, Any]:
    """
    Generate anatomy-aware QC thresholds.

    QC ranges are intentionally widened beyond the observed ground-truth
    percentile interval to reduce rejection of plausible anatomical
    variation.

    Default volume range:
        lower = p2.5 × 0.80
        upper = p97.5 × 1.20

    Default ratio range:
        lower = p2.5 × 0.80
        upper = p97.5 × 1.20
    """

    qc = {
        "metadata": {
            "source": "ground_truth_qc_summary.csv",
            "purpose": "quality_control",
            "lower_statistic": lower_statistic,
            "upper_statistic": upper_statistic,
            "volume_lower_scale": volume_lower_scale,
            "volume_upper_scale": volume_upper_scale,
            "ratio_lower_scale": ratio_lower_scale,
            "ratio_upper_scale": ratio_upper_scale,
            "fragment_upper_scale": fragment_upper_scale,
            "component_upper_buffer": component_upper_buffer,
            "notes": [
                (
                    "These thresholds are intended to identify "
                    "anatomically implausible or severe segmentation "
                    "failures, not to require predictions to exactly "
                    "match the training distribution."
                ),
                (
                    "Cases near a threshold should preferably be "
                    "flagged for visual review rather than "
                    "automatically discarded."
                )
            ]
        },

        "required_labels": [1, 2, 3],

        "LA": {
            "volume_mm3": build_range(
                summary_df,
                "LA_volume_mm3",
                lower_statistic,
                upper_statistic,
                lower_scale=volume_lower_scale,
                upper_scale=volume_upper_scale,
                clamp_lower=0.0
            ),

            "n_components": {
                "min": 1,
                "max": ceil_integer(
                    get_summary_value(
                        summary_df,
                        "LA_n_components",
                        upper_statistic
                    ),
                    minimum=1
                ) + component_upper_buffer
            },

            "largest_component_ratio": {
                "min": build_lower_limit(
                    summary_df,
                    "LA_largest_component_ratio",
                    lower_statistic,
                    scale=0.95,
                    clamp_lower=0.0
                ),
                "max": 1.0
            },

            "fragment_ratio": {
                "min": 0.0,
                "max": build_upper_limit(
                    summary_df,
                    "LA_fragment_ratio",
                    upper_statistic,
                    scale=fragment_upper_scale,
                    clamp_upper=1.0
                )
            }
        },

        "LAA": {
            "volume_mm3": build_range(
                summary_df,
                "LAA_volume_mm3",
                lower_statistic,
                upper_statistic,
                lower_scale=volume_lower_scale,
                upper_scale=volume_upper_scale,
                clamp_lower=0.0
            ),

            "n_components": {
                "min": 1,
                "max": ceil_integer(
                    get_summary_value(
                        summary_df,
                        "LAA_n_components",
                        upper_statistic
                    ),
                    minimum=1
                ) + component_upper_buffer
            },

            "largest_component_ratio": {
                "min": build_lower_limit(
                    summary_df,
                    "LAA_largest_component_ratio",
                    lower_statistic,
                    scale=0.95,
                    clamp_lower=0.0
                ),
                "max": 1.0
            },

            "fragment_ratio": {
                "min": 0.0,
                "max": build_upper_limit(
                    summary_df,
                    "LAA_fragment_ratio",
                    upper_statistic,
                    scale=fragment_upper_scale,
                    clamp_upper=1.0
                )
            }
        },

        "PV": {
            "volume_mm3": build_range(
                summary_df,
                "PV_volume_mm3",
                lower_statistic,
                upper_statistic,
                lower_scale=volume_lower_scale,
                upper_scale=volume_upper_scale,
                clamp_lower=0.0
            ),

            "n_components": {
                "min": max(
                    1,
                    floor_integer(
                        get_summary_value(
                            summary_df,
                            "PV_n_components",
                            lower_statistic
                        ),
                        minimum=1
                    ) - 1
                ),
                "max": (
                    ceil_integer(
                        get_summary_value(
                            summary_df,
                            "PV_n_components",
                            upper_statistic
                        ),
                        minimum=1
                    )
                    + component_upper_buffer
                )
            },

            "major_component_coverage": {
                "min": build_lower_limit(
                    summary_df,
                    "PV_major_component_coverage",
                    lower_statistic,
                    scale=0.95,
                    clamp_lower=0.0
                ),
                "max": 1.0
            },

            "fragment_ratio": {
                "min": 0.0,
                "max": build_upper_limit(
                    summary_df,
                    "PV_fragment_ratio",
                    upper_statistic,
                    scale=fragment_upper_scale,
                    clamp_upper=1.0
                )
            }
        },

        "anatomical_ratios": {
            "LAA_to_LA_volume_ratio": build_range(
                summary_df,
                "LAA_to_LA_volume_ratio",
                lower_statistic,
                upper_statistic,
                lower_scale=ratio_lower_scale,
                upper_scale=ratio_upper_scale,
                clamp_lower=0.0
            ),

            "PV_to_LA_volume_ratio": build_range(
                summary_df,
                "PV_to_LA_volume_ratio",
                lower_statistic,
                upper_statistic,
                lower_scale=ratio_lower_scale,
                upper_scale=ratio_upper_scale,
                clamp_lower=0.0
            ),

            "LAA_to_total_foreground_ratio": build_range(
                summary_df,
                "LAA_to_total_foreground_ratio",
                lower_statistic,
                upper_statistic,
                lower_scale=ratio_lower_scale,
                upper_scale=ratio_upper_scale,
                clamp_lower=0.0,
                clamp_upper=1.0,
                required=False
            ),

            "PV_to_total_foreground_ratio": build_range(
                summary_df,
                "PV_to_total_foreground_ratio",
                lower_statistic,
                upper_statistic,
                lower_scale=ratio_lower_scale,
                upper_scale=ratio_upper_scale,
                clamp_lower=0.0,
                clamp_upper=1.0,
                required=False
            )
        },

        "spatial_relationships": {
            "LAA_to_LA_min_distance_mm": {
                "min": 0.0,
                "max": build_upper_limit(
                    summary_df,
                    "LAA_to_LA_min_distance_mm",
                    upper_statistic,
                    scale=1.20,
                    required=False
                )
            },

            "PV_to_LA_min_distance_mm": {
                "min": 0.0,
                "max": build_upper_limit(
                    summary_df,
                    "PV_to_LA_min_distance_mm",
                    upper_statistic,
                    scale=1.20,
                    required=False
                )
            },

            # Expected topology flags based on your label convention.
            "LAA_should_touch_LA": True,
            "PV_should_touch_LA": True
        },

        "automatic_failure_rules": {
            "fail_if_empty_segmentation": True,
            "fail_if_any_class_missing": True,
            "fail_if_unexpected_labels": True
        }
    }

    return remove_none_values(qc)


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate post-processing and QC JSON configurations "
            "from ground_truth_qc_summary.csv."
        )
    )

    parser.add_argument(
        "--summary_csv",
        type=str,
        required=True,
        help="Path to ground_truth_qc_summary.csv."
    )

    parser.add_argument(
        "--postprocessing_json",
        type=str,
        default="postprocessing_thresholds.json",
        help="Output path for post-processing thresholds."
    )

    parser.add_argument(
        "--qc_json",
        type=str,
        default="qc_thresholds.json",
        help="Output path for QC thresholds."
    )

    parser.add_argument(
        "--lower_statistic",
        type=str,
        default="p025",
        help="Lower percentile/statistic used for QC ranges."
    )

    parser.add_argument(
        "--upper_statistic",
        type=str,
        default="p975",
        help="Upper percentile/statistic used for QC ranges."
    )

    parser.add_argument(
        "--min_volume_statistic",
        type=str,
        default="p025",
        help=(
            "Ground-truth statistic used to derive minimum "
            "post-processing component volumes."
        )
    )

    parser.add_argument(
        "--min_volume_scale",
        type=float,
        default=0.25,
        help=(
            "Scale applied to lower-percentile total anatomical "
            "volume to obtain a minimum component volume."
        )
    )

    parser.add_argument(
        "--pv_component_statistic",
        type=str,
        default="p975",
        help=(
            "Ground-truth statistic used to derive the maximum "
            "number of retained PV components."
        )
    )

    parser.add_argument(
        "--pv_max_components_buffer",
        type=int,
        default=1,
        help=(
            "Additional components allowed above the selected "
            "ground-truth PV component statistic."
        )
    )

    parser.add_argument(
        "--pv_max_distance_mm",
        type=float,
        default=8.0,
        help=(
            "Maximum PV-to-LA distance used in post-processing. "
            "This is not generally estimable from ground truth."
        )
    )

    parser.add_argument(
        "--volume_lower_scale",
        type=float,
        default=0.80,
        help="Scale applied to QC lower volume thresholds."
    )

    parser.add_argument(
        "--volume_upper_scale",
        type=float,
        default=1.20,
        help="Scale applied to QC upper volume thresholds."
    )

    parser.add_argument(
        "--ratio_lower_scale",
        type=float,
        default=0.80,
        help="Scale applied to QC lower anatomical-ratio thresholds."
    )

    parser.add_argument(
        "--ratio_upper_scale",
        type=float,
        default=1.20,
        help="Scale applied to QC upper anatomical-ratio thresholds."
    )

    parser.add_argument(
        "--fragment_upper_scale",
        type=float,
        default=1.20,
        help="Scale applied to upper fragment-ratio thresholds."
    )

    parser.add_argument(
        "--component_upper_buffer",
        type=int,
        default=2,
        help=(
            "Additional connected components permitted above the "
            "ground-truth upper percentile during QC."
        )
    )

    args = parser.parse_args()

    if not os.path.exists(args.summary_csv):
        raise FileNotFoundError(
            f"Summary CSV not found: {args.summary_csv}"
        )

    summary_df = pd.read_csv(args.summary_csv)

    if "metric" not in summary_df.columns:
        raise ValueError(
            "The summary CSV must contain a 'metric' column."
        )

    summary_df = summary_df.set_index("metric")

    postprocessing_thresholds = (
        generate_postprocessing_thresholds(
            summary_df=summary_df,
            min_volume_statistic=args.min_volume_statistic,
            pv_component_statistic=args.pv_component_statistic,
            min_volume_scale=args.min_volume_scale,
            pv_max_components_buffer=(
                args.pv_max_components_buffer
            ),
            pv_max_distance_mm=args.pv_max_distance_mm
        )
    )

    qc_thresholds = generate_qc_thresholds(
        summary_df=summary_df,
        lower_statistic=args.lower_statistic,
        upper_statistic=args.upper_statistic,
        volume_lower_scale=args.volume_lower_scale,
        volume_upper_scale=args.volume_upper_scale,
        ratio_lower_scale=args.ratio_lower_scale,
        ratio_upper_scale=args.ratio_upper_scale,
        fragment_upper_scale=args.fragment_upper_scale,
        component_upper_buffer=args.component_upper_buffer
    )

    write_json(
        postprocessing_thresholds,
        args.postprocessing_json
    )

    write_json(
        qc_thresholds,
        args.qc_json
    )


if __name__ == "__main__":
    main()