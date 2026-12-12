import argparse
import json
import math
import os
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


CLASSES = ("LA", "LAA", "PV")


# ============================================================
# File utilities
# ============================================================

def load_json(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"JSON file not found: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data: Any, path: str) -> None:
    parent_dir = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent_dir, exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    print(f"Saved: {path}")


# ============================================================
# Value utilities
# ============================================================

def is_missing(value: Any) -> bool:
    try:
        return bool(pd.isna(value))
    except Exception:
        return value is None


def as_float(value: Any) -> Optional[float]:
    if is_missing(value):
        return None

    try:
        value = float(value)
    except (TypeError, ValueError):
        return None

    if not math.isfinite(value):
        return None

    return value


def as_bool(value: Any) -> Optional[bool]:
    if is_missing(value):
        return None

    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    if isinstance(
        value,
        (int, float, np.integer, np.floating)
    ):
        return bool(value)

    text = str(value).strip().lower()

    if text in {"true", "1", "yes", "y"}:
        return True

    if text in {"false", "0", "no", "n"}:
        return False

    return None


def append_reason(
    reasons: List[str],
    reason: str
) -> None:
    if reason not in reasons:
        reasons.append(reason)


def first_existing_column(
    row: pd.Series,
    candidates: List[str]
) -> Optional[str]:
    for candidate in candidates:
        if candidate in row.index:
            return candidate

    return None


def get_value(
    row: pd.Series,
    candidates: List[str],
    required: bool = False
) -> Any:
    column = first_existing_column(
        row=row,
        candidates=candidates
    )

    if column is None:
        if required:
            raise KeyError(
                "None of the expected columns were found: "
                + ", ".join(candidates)
            )

        return None

    return row[column]


# ============================================================
# Column mappings
# ============================================================

def case_id_candidates() -> List[str]:
    return [
        "case_id",
        "case",
        "case_name",
        "patient_id",
        "subject_id",
        "file_name",
        "filename"
    ]


def get_case_id(row: pd.Series) -> str:
    value = get_value(
        row=row,
        candidates=case_id_candidates(),
        required=True
    )

    return str(value)


def class_metric_candidates(
    class_name: str,
    metric: str
) -> List[str]:
    class_upper = class_name.upper()
    class_lower = class_name.lower()

    return [
        f"{class_upper}_{metric}",
        f"{class_lower}_{metric}",
        f"{metric}_{class_upper}",
        f"{metric}_{class_lower}"
    ]


def metric_candidates(metric: str) -> List[str]:
    return [
        metric,
        metric.lower()
    ]


def retained_ratio_candidates(
    class_name: str
) -> List[str]:
    class_upper = class_name.upper()
    class_lower = class_name.lower()

    return [
        f"{class_upper}_retained_ratio",
        f"{class_lower}_retained_ratio",
        f"{class_upper}_postprocessing_retained_ratio",
        f"{class_lower}_postprocessing_retained_ratio",
        f"{class_upper}_pp_retained_ratio",
        f"{class_lower}_pp_retained_ratio"
    ]


# ============================================================
# Threshold utilities
# ============================================================

def get_range(
    config: Dict[str, Any],
    section: str,
    metric: str
) -> Tuple[Optional[float], Optional[float]]:
    metric_config = (
        config
        .get(section, {})
        .get(metric, {})
    )

    if not isinstance(metric_config, dict):
        return None, None

    lower = as_float(metric_config.get("min"))
    upper = as_float(metric_config.get("max"))

    return lower, upper


def outside_range(
    value: Optional[float],
    lower: Optional[float],
    upper: Optional[float]
) -> bool:
    if value is None:
        return False

    if lower is not None and value < lower:
        return True

    if upper is not None and value > upper:
        return True

    return False


def near_range_boundary(
    value: Optional[float],
    lower: Optional[float],
    upper: Optional[float],
    warning_fraction: float
) -> bool:
    if value is None:
        return False

    if lower is None or upper is None:
        return False

    if upper <= lower:
        return False

    if outside_range(value, lower, upper):
        return False

    width = upper - lower

    lower_boundary = (
        lower + warning_fraction * width
    )

    upper_boundary = (
        upper - warning_fraction * width
    )

    return (
        value <= lower_boundary
        or value >= upper_boundary
    )


# ============================================================
# Basic label checks
# ============================================================

def evaluate_basic_failures(
    row: pd.Series
) -> Tuple[List[str], List[str]]:
    failures: List[str] = []
    warnings: List[str] = []

    # Empty segmentation
    empty_value = as_bool(
        get_value(
            row,
            [
                "empty_segmentation",
                "postprocessed_empty_segmentation",
                "pp_empty_segmentation"
            ]
        )
    )

    if empty_value is True:
        append_reason(
            failures,
            "empty_postprocessed_segmentation"
        )

    # Unexpected labels
    unexpected_labels = get_value(
        row,
        [
            "unexpected_labels",
            "postprocessed_unexpected_labels",
            "pp_unexpected_labels"
        ]
    )

    if unexpected_labels is not None:
        text = str(unexpected_labels).strip().lower()

        empty_representations = {
            "",
            "[]",
            "()",
            "{}",
            "none",
            "nan"
        }

        if text not in empty_representations:
            append_reason(
                failures,
                f"unexpected_labels:{unexpected_labels}"
            )

    # Missing structures
    for class_name in CLASSES:
        volume = as_float(
            get_value(
                row,
                class_metric_candidates(
                    class_name,
                    "volume_mm3"
                )
            )
        )

        present = as_bool(
            get_value(
                row,
                class_metric_candidates(
                    class_name,
                    "present"
                )
            )
        )

        missing_flag = as_bool(
            get_value(
                row,
                [
                    f"{class_name}_missing",
                    f"{class_name.lower()}_missing"
                ]
            )
        )

        class_missing = (
            present is False
            or missing_flag is True
            or (
                volume is not None
                and volume <= 0
            )
        )

        if class_missing:
            append_reason(
                failures,
                f"{class_name}_missing_after_postprocessing"
            )

        elif volume is None:
            append_reason(
                warnings,
                f"{class_name}_volume_missing"
            )

    return failures, warnings


# ============================================================
# Volume checks
# ============================================================

def evaluate_volumes(
    row: pd.Series,
    qc_config: Dict[str, Any],
    hard_lower_factor: float,
    hard_upper_factor: float,
    boundary_warning_fraction: float
) -> Tuple[List[str], List[str]]:
    failures: List[str] = []
    warnings: List[str] = []

    for class_name in CLASSES:
        value = as_float(
            get_value(
                row,
                class_metric_candidates(
                    class_name,
                    "volume_mm3"
                )
            )
        )

        if value is None:
            continue

        lower, upper = get_range(
            config=qc_config,
            section=class_name,
            metric="volume_mm3"
        )

        hard_lower = (
            lower * hard_lower_factor
            if lower is not None
            else None
        )

        hard_upper = (
            upper * hard_upper_factor
            if upper is not None
            else None
        )

        if (
            hard_lower is not None
            and value < hard_lower
        ):
            append_reason(
                failures,
                (
                    f"{class_name}_volume_extremely_low:"
                    f"{value:.3f}"
                )
            )

        elif (
            hard_upper is not None
            and value > hard_upper
        ):
            append_reason(
                failures,
                (
                    f"{class_name}_volume_extremely_high:"
                    f"{value:.3f}"
                )
            )

        elif outside_range(
            value=value,
            lower=lower,
            upper=upper
        ):
            append_reason(
                warnings,
                (
                    f"{class_name}_volume_outside_"
                    f"GT_reference_range:{value:.3f}"
                )
            )

        elif near_range_boundary(
            value=value,
            lower=lower,
            upper=upper,
            warning_fraction=boundary_warning_fraction
        ):
            append_reason(
                warnings,
                (
                    f"{class_name}_volume_near_"
                    f"GT_boundary:{value:.3f}"
                )
            )

    return failures, warnings


# ============================================================
# Component-count checks
# ============================================================

def evaluate_component_counts(
    row: pd.Series,
    postprocessing_config: Dict[str, Any]
) -> Tuple[List[str], List[str]]:
    failures: List[str] = []
    warnings: List[str] = []

    # LA and LAA are expected to be a single component after
    # keeping the largest component.
    for class_name in ("LA", "LAA"):
        n_components = as_float(
            get_value(
                row,
                class_metric_candidates(
                    class_name,
                    "n_components"
                )
            )
        )

        if n_components is None:
            append_reason(
                warnings,
                f"{class_name}_n_components_missing"
            )
            continue

        if n_components < 1:
            append_reason(
                failures,
                f"{class_name}_missing_component"
            )

        elif n_components > 1:
            append_reason(
                warnings,
                (
                    f"{class_name}_unexpected_component_count:"
                    f"{n_components:.0f}"
                )
            )

    # PV should be checked against post-processing rules rather
    # than a narrow GT percentile range.
    pv_components = as_float(
        get_value(
            row,
            class_metric_candidates(
                "PV",
                "n_components"
            )
        )
    )

    if pv_components is None:
        append_reason(
            warnings,
            "PV_n_components_missing"
        )
        return failures, warnings

    pv_config = postprocessing_config.get("PV", {})

    pv_max_components = pv_config.get(
        "max_components"
    )

    if pv_max_components is None:
        raise KeyError(
            "Missing PV.max_components in "
            "postprocessing_thresholds.json"
        )

    pv_max_components = int(pv_max_components)

    if pv_components < 1:
        append_reason(
            failures,
            "PV_missing_component"
        )

    elif pv_components > pv_max_components:
        append_reason(
            failures,
            (
                f"PV_too_many_components:"
                f"{pv_components:.0f}>"
                f"{pv_max_components}"
            )
        )

    elif pv_components == pv_max_components:
        append_reason(
            warnings,
            (
                f"PV_component_count_at_upper_limit:"
                f"{pv_components:.0f}"
            )
        )

    return failures, warnings


# ============================================================
# Fragmentation checks
# ============================================================

def evaluate_fragmentation(
    row: pd.Series,
    qc_config: Dict[str, Any],
    hard_multiplier: float
) -> Tuple[List[str], List[str]]:
    failures: List[str] = []
    warnings: List[str] = []

    for class_name in CLASSES:
        fragment_ratio = as_float(
            get_value(
                row,
                class_metric_candidates(
                    class_name,
                    "fragment_ratio"
                )
            )
        )

        if fragment_ratio is None:
            continue

        _, reference_upper = get_range(
            config=qc_config,
            section=class_name,
            metric="fragment_ratio"
        )

        if reference_upper is None:
            continue

        hard_upper = max(
            0.75,
            reference_upper * hard_multiplier
        )

        if fragment_ratio > hard_upper:
            append_reason(
                failures,
                (
                    f"{class_name}_fragment_ratio_extreme:"
                    f"{fragment_ratio:.4f}"
                )
            )

        elif fragment_ratio > reference_upper:
            append_reason(
                warnings,
                (
                    f"{class_name}_fragment_ratio_above_"
                    f"GT_reference:{fragment_ratio:.4f}"
                )
            )

    return failures, warnings


# ============================================================
# Component-quality checks
# ============================================================

def evaluate_component_quality(
    row: pd.Series,
    qc_config: Dict[str, Any],
    boundary_warning_fraction: float
) -> Tuple[List[str], List[str]]:
    """
    Evaluate component-quality metrics after post-processing.

    Because post-processing explicitly keeps the largest LA/LAA
    components and the major PV components, values close to 1 are
    expected and should not be flagged as near-boundary warnings.

    Only clearly abnormal low values are flagged.
    """
    failures: List[str] = []
    warnings: List[str] = []

    # --------------------------------------------------------
    # LA largest-component ratio
    # --------------------------------------------------------

    la_ratio = as_float(
        get_value(
            row,
            class_metric_candidates(
                "LA",
                "largest_component_ratio"
            )
        )
    )

    if la_ratio is not None:
        if la_ratio < 0.80:
            append_reason(
                failures,
                (
                    "LA_largest_component_ratio_"
                    f"extremely_low:{la_ratio:.4f}"
                )
            )

        elif la_ratio < 0.95:
            append_reason(
                warnings,
                (
                    "LA_largest_component_ratio_"
                    f"lower_than_expected:{la_ratio:.4f}"
                )
            )

    # --------------------------------------------------------
    # LAA largest-component ratio
    # --------------------------------------------------------

    laa_ratio = as_float(
        get_value(
            row,
            class_metric_candidates(
                "LAA",
                "largest_component_ratio"
            )
        )
    )

    if laa_ratio is not None:
        if laa_ratio < 0.80:
            append_reason(
                failures,
                (
                    "LAA_largest_component_ratio_"
                    f"extremely_low:{laa_ratio:.4f}"
                )
            )

        elif laa_ratio < 0.95:
            append_reason(
                warnings,
                (
                    "LAA_largest_component_ratio_"
                    f"lower_than_expected:{laa_ratio:.4f}"
                )
            )

    # --------------------------------------------------------
    # PV major-component coverage
    # --------------------------------------------------------

    pv_coverage = as_float(
        get_value(
            row,
            class_metric_candidates(
                "PV",
                "major_component_coverage"
            )
        )
    )

    if pv_coverage is not None:
        if pv_coverage < 0.50:
            append_reason(
                failures,
                (
                    "PV_major_component_coverage_"
                    f"extremely_low:{pv_coverage:.4f}"
                )
            )

        elif pv_coverage < 0.80:
            append_reason(
                warnings,
                (
                    "PV_major_component_coverage_"
                    f"lower_than_expected:{pv_coverage:.4f}"
                )
            )

    return failures, warnings

# ============================================================
# Anatomical-ratio checks
# ============================================================

def evaluate_anatomical_ratios(
    row: pd.Series,
    qc_config: Dict[str, Any],
    boundary_warning_fraction: float
) -> Tuple[List[str], List[str]]:
    failures: List[str] = []
    warnings: List[str] = []

    # Wide absolute limits are only used to reject obviously
    # implausible pseudo-labels.
    hard_limits = {
        "LAA_to_LA_volume_ratio": {
            "min": 0.005,
            "max": 1.0
        },
        "PV_to_LA_volume_ratio": {
            "min": 0.01,
            "max": 2.0
        },
        "LAA_to_total_foreground_ratio": {
            "min": 0.001,
            "max": 0.70
        },
        "PV_to_total_foreground_ratio": {
            "min": 0.005,
            "max": 0.90
        }
    }

    ratio_config = qc_config.get(
        "anatomical_ratios",
        {}
    )

    for metric, metric_config in ratio_config.items():
        if not isinstance(metric_config, dict):
            continue

        value = as_float(
            get_value(
                row,
                metric_candidates(metric)
            )
        )

        if value is None:
            append_reason(
                warnings,
                f"{metric}_missing"
            )
            continue

        reference_lower = as_float(
            metric_config.get("min")
        )

        reference_upper = as_float(
            metric_config.get("max")
        )

        absolute_limits = hard_limits.get(metric)

        if absolute_limits is not None:
            if (
                value < absolute_limits["min"]
                or value > absolute_limits["max"]
            ):
                append_reason(
                    failures,
                    f"{metric}_extreme:{value:.5f}"
                )
                continue

        if outside_range(
            value=value,
            lower=reference_lower,
            upper=reference_upper
        ):
            append_reason(
                warnings,
                (
                    f"{metric}_outside_"
                    f"GT_reference_range:{value:.5f}"
                )
            )

        elif near_range_boundary(
            value=value,
            lower=reference_lower,
            upper=reference_upper,
            warning_fraction=boundary_warning_fraction
        ):
            append_reason(
                warnings,
                (
                    f"{metric}_near_"
                    f"GT_boundary:{value:.5f}"
                )
            )

    return failures, warnings


# ============================================================
# Spatial relationship checks
# ============================================================

def evaluate_spatial_relationships(
    row: pd.Series,
    laa_warning_distance_mm: float,
    laa_hard_distance_mm: float,
    pv_warning_distance_mm: float,
    pv_hard_distance_mm: float
) -> Tuple[List[str], List[str]]:
    failures: List[str] = []
    warnings: List[str] = []

    distance_rules = {
        "LAA_to_LA_min_distance_mm": {
            "warning_max": laa_warning_distance_mm,
            "hard_max": laa_hard_distance_mm
        },
        "PV_to_LA_min_distance_mm": {
            "warning_max": pv_warning_distance_mm,
            "hard_max": pv_hard_distance_mm
        }
    }

    for metric, limits in distance_rules.items():
        value = as_float(
            get_value(
                row,
                metric_candidates(metric)
            )
        )

        if value is None:
            continue

        if value > limits["hard_max"]:
            append_reason(
                failures,
                f"{metric}_extreme:{value:.3f}"
            )

        elif value > limits["warning_max"]:
            append_reason(
                warnings,
                f"{metric}_elevated:{value:.3f}"
            )

    return failures, warnings


# ============================================================
# Raw-to-postprocessed stability
# ============================================================

def evaluate_postprocessing_stability(
    comparison_row: Optional[pd.Series],
    hard_min_retained: Dict[str, float],
    warning_min_retained: Dict[str, float],
    missing_comparison_is_warning: bool
) -> Tuple[List[str], List[str]]:
    failures: List[str] = []
    warnings: List[str] = []

    if comparison_row is None:
        if missing_comparison_is_warning:
            append_reason(
                warnings,
                "raw_to_postprocessed_comparison_missing"
            )

        return failures, warnings

    for class_name in CLASSES:
        retained_ratio = as_float(
            get_value(
                comparison_row,
                retained_ratio_candidates(class_name)
            )
        )

        if retained_ratio is None:
            append_reason(
                warnings,
                f"{class_name}_retained_ratio_missing"
            )
            continue

        hard_threshold = hard_min_retained[
            class_name
        ]

        warning_threshold = warning_min_retained[
            class_name
        ]

        if retained_ratio < hard_threshold:
            append_reason(
                failures,
                (
                    f"{class_name}_excessive_"
                    f"postprocessing_removal:"
                    f"retained={retained_ratio:.4f}"
                )
            )

        elif retained_ratio < warning_threshold:
            append_reason(
                warnings,
                (
                    f"{class_name}_substantial_"
                    f"postprocessing_removal:"
                    f"retained={retained_ratio:.4f}"
                )
            )

    return failures, warnings


# ============================================================
# Whole postprocessed case evaluation
# ============================================================

def evaluate_postprocessed_case(
    row: pd.Series,
    qc_config: Dict[str, Any],
    postprocessing_config: Dict[str, Any],
    volume_hard_lower_factor: float,
    volume_hard_upper_factor: float,
    fragment_hard_multiplier: float,
    boundary_warning_fraction: float,
    laa_warning_distance_mm: float,
    laa_hard_distance_mm: float,
    pv_warning_distance_mm: float,
    pv_hard_distance_mm: float
) -> Tuple[List[str], List[str]]:
    failures: List[str] = []
    warnings: List[str] = []

    evaluation_functions = [
        evaluate_basic_failures(row),
        evaluate_volumes(
            row=row,
            qc_config=qc_config,
            hard_lower_factor=volume_hard_lower_factor,
            hard_upper_factor=volume_hard_upper_factor,
            boundary_warning_fraction=(
                boundary_warning_fraction
            )
        ),
        evaluate_component_counts(
            row=row,
            postprocessing_config=(
                postprocessing_config
            )
        ),
        evaluate_fragmentation(
            row=row,
            qc_config=qc_config,
            hard_multiplier=fragment_hard_multiplier
        ),
        evaluate_component_quality(
            row=row,
            qc_config=qc_config,
            boundary_warning_fraction=(
                boundary_warning_fraction
            )
        ),
        evaluate_anatomical_ratios(
            row=row,
            qc_config=qc_config,
            boundary_warning_fraction=(
                boundary_warning_fraction
            )
        ),
        evaluate_spatial_relationships(
            row=row,
            laa_warning_distance_mm=(
                laa_warning_distance_mm
            ),
            laa_hard_distance_mm=(
                laa_hard_distance_mm
            ),
            pv_warning_distance_mm=(
                pv_warning_distance_mm
            ),
            pv_hard_distance_mm=(
                pv_hard_distance_mm
            )
        )
    ]

    for new_failures, new_warnings in evaluation_functions:
        failures.extend(new_failures)
        warnings.extend(new_warnings)

    failures = list(dict.fromkeys(failures))
    warnings = list(dict.fromkeys(warnings))

    return failures, warnings


# ============================================================
# Case decision
# ============================================================

def evaluate_case(
    postprocessed_row: pd.Series,
    comparison_row: Optional[pd.Series],
    qc_config: Dict[str, Any],
    postprocessing_config: Dict[str, Any],
    hard_min_retained: Dict[str, float],
    warning_min_retained: Dict[str, float],
    volume_hard_lower_factor: float,
    volume_hard_upper_factor: float,
    fragment_hard_multiplier: float,
    boundary_warning_fraction: float,
    laa_warning_distance_mm: float,
    laa_hard_distance_mm: float,
    pv_warning_distance_mm: float,
    pv_hard_distance_mm: float,
    missing_comparison_is_warning: bool
) -> Dict[str, Any]:
    case_id = get_case_id(postprocessed_row)

    hard_failures, soft_warnings = (
        evaluate_postprocessed_case(
            row=postprocessed_row,
            qc_config=qc_config,
            postprocessing_config=postprocessing_config,
            volume_hard_lower_factor=(
                volume_hard_lower_factor
            ),
            volume_hard_upper_factor=(
                volume_hard_upper_factor
            ),
            fragment_hard_multiplier=(
                fragment_hard_multiplier
            ),
            boundary_warning_fraction=(
                boundary_warning_fraction
            ),
            laa_warning_distance_mm=(
                laa_warning_distance_mm
            ),
            laa_hard_distance_mm=(
                laa_hard_distance_mm
            ),
            pv_warning_distance_mm=(
                pv_warning_distance_mm
            ),
            pv_hard_distance_mm=(
                pv_hard_distance_mm
            )
        )
    )

    stability_failures, stability_warnings = (
        evaluate_postprocessing_stability(
            comparison_row=comparison_row,
            hard_min_retained=hard_min_retained,
            warning_min_retained=warning_min_retained,
            missing_comparison_is_warning=(
                missing_comparison_is_warning
            )
        )
    )

    hard_failures.extend(stability_failures)
    soft_warnings.extend(stability_warnings)

    hard_failures = list(
        dict.fromkeys(hard_failures)
    )

    soft_warnings = list(
        dict.fromkeys(soft_warnings)
    )

    if hard_failures:
        automatic_status = "FAIL"
        selected_automatically = False
        manual_review_required = False
        final_selected: Any = False

    elif soft_warnings:
        automatic_status = "REVIEW"
        selected_automatically = False
        manual_review_required = True
        final_selected = ""

    else:
        automatic_status = "PASS"
        selected_automatically = True
        manual_review_required = False
        final_selected = True

    return {
        "case_id": case_id,
        "automatic_status": automatic_status,
        "selected_automatically": selected_automatically,
        "manual_review_required": manual_review_required,
        "n_hard_failures": len(hard_failures),
        "n_soft_warnings": len(soft_warnings),
        "hard_failure_reasons": " | ".join(
            hard_failures
        ),
        "soft_warning_reasons": " | ".join(
            soft_warnings
        ),
        "manual_decision": "",
        "manual_failure_reason": "",
        "final_selected": final_selected
    }


# ============================================================
# Comparison lookup
# ============================================================

def prepare_comparison_lookup(
    comparison_df: Optional[pd.DataFrame]
) -> Dict[str, pd.Series]:
    if comparison_df is None:
        return {}

    lookup: Dict[str, pd.Series] = {}

    for _, row in comparison_df.iterrows():
        lookup[get_case_id(row)] = row

    return lookup


# ============================================================
# Reason summaries
# ============================================================

def create_reason_summary(
    result_df: pd.DataFrame,
    reason_column: str,
    output_path: str
) -> pd.DataFrame:
    counter = Counter()

    for text in result_df[
        reason_column
    ].fillna(""):
        reasons = str(text).split(" | ")

        for reason in reasons:
            reason = reason.strip()

            if not reason:
                continue

            reason_type = reason.split(":")[0]
            counter[reason_type] += 1

    summary_df = pd.DataFrame(
        counter.most_common(),
        columns=[
            "reason",
            "n_cases"
        ]
    )

    if len(summary_df) > 0:
        summary_df["percentage"] = (
            summary_df["n_cases"]
            / len(result_df)
            * 100
        )
    else:
        summary_df["percentage"] = []

    summary_df.to_csv(
        output_path,
        index=False
    )

    print(f"Saved: {output_path}")

    return summary_df


# ============================================================
# Dataset selection
# ============================================================

def run_selection(
    postprocessed_qc_csv: str,
    qc_json: str,
    postprocessing_json: str,
    output_dir: str,
    comparison_csv: Optional[str],
    hard_min_retained: Dict[str, float],
    warning_min_retained: Dict[str, float],
    volume_hard_lower_factor: float,
    volume_hard_upper_factor: float,
    fragment_hard_multiplier: float,
    boundary_warning_fraction: float,
    laa_warning_distance_mm: float,
    laa_hard_distance_mm: float,
    pv_warning_distance_mm: float,
    pv_hard_distance_mm: float,
    missing_comparison_is_warning: bool
) -> pd.DataFrame:
    if not os.path.exists(postprocessed_qc_csv):
        raise FileNotFoundError(
            f"Postprocessed QC CSV not found: "
            f"{postprocessed_qc_csv}"
        )

    postprocessed_df = pd.read_csv(
        postprocessed_qc_csv
    )

    qc_config = load_json(qc_json)

    postprocessing_config = load_json(
        postprocessing_json
    )

    comparison_df = None

    if comparison_csv is not None:
        if not os.path.exists(comparison_csv):
            raise FileNotFoundError(
                f"Comparison CSV not found: "
                f"{comparison_csv}"
            )

        comparison_df = pd.read_csv(
            comparison_csv
        )

    comparison_lookup = (
        prepare_comparison_lookup(comparison_df)
    )

    os.makedirs(output_dir, exist_ok=True)

    results = []

    for _, postprocessed_row in (
        postprocessed_df.iterrows()
    ):
        case_id = get_case_id(
            postprocessed_row
        )

        comparison_row = comparison_lookup.get(
            case_id
        )

        result = evaluate_case(
            postprocessed_row=postprocessed_row,
            comparison_row=comparison_row,
            qc_config=qc_config,
            postprocessing_config=(
                postprocessing_config
            ),
            hard_min_retained=hard_min_retained,
            warning_min_retained=(
                warning_min_retained
            ),
            volume_hard_lower_factor=(
                volume_hard_lower_factor
            ),
            volume_hard_upper_factor=(
                volume_hard_upper_factor
            ),
            fragment_hard_multiplier=(
                fragment_hard_multiplier
            ),
            boundary_warning_fraction=(
                boundary_warning_fraction
            ),
            laa_warning_distance_mm=(
                laa_warning_distance_mm
            ),
            laa_hard_distance_mm=(
                laa_hard_distance_mm
            ),
            pv_warning_distance_mm=(
                pv_warning_distance_mm
            ),
            pv_hard_distance_mm=(
                pv_hard_distance_mm
            ),
            missing_comparison_is_warning=(
                missing_comparison_is_warning
            )
        )

        results.append(result)

    result_df = pd.DataFrame(results)

    selection_csv = os.path.join(
        output_dir,
        "pseudo_label_selection.csv"
    )

    result_df.to_csv(
        selection_csv,
        index=False
    )

    print(f"Saved: {selection_csv}")

    selected_cases = result_df.loc[
        result_df["automatic_status"] == "PASS",
        "case_id"
    ].astype(str).tolist()

    review_cases = result_df.loc[
        result_df["automatic_status"] == "REVIEW",
        "case_id"
    ].astype(str).tolist()

    failed_cases = result_df.loc[
        result_df["automatic_status"] == "FAIL",
        "case_id"
    ].astype(str).tolist()

    save_json(
        {
            "n_cases": len(selected_cases),
            "cases": selected_cases
        },
        os.path.join(
            output_dir,
            "selected_cases.json"
        )
    )

    save_json(
        {
            "n_cases": len(review_cases),
            "cases": review_cases
        },
        os.path.join(
            output_dir,
            "review_cases.json"
        )
    )

    save_json(
        {
            "n_cases": len(failed_cases),
            "cases": failed_cases
        },
        os.path.join(
            output_dir,
            "failed_cases.json"
        )
    )

    failure_summary_path = os.path.join(
        output_dir,
        "failure_reason_summary.csv"
    )

    warning_summary_path = os.path.join(
        output_dir,
        "warning_reason_summary.csv"
    )

    failure_summary = create_reason_summary(
        result_df=result_df,
        reason_column="hard_failure_reasons",
        output_path=failure_summary_path
    )

    warning_summary = create_reason_summary(
        result_df=result_df,
        reason_column="soft_warning_reasons",
        output_path=warning_summary_path
    )

    print("")
    print("Pseudo-label selection summary")
    print("--------------------------------")
    print(f"Total cases: {len(result_df)}")
    print(f"PASS:        {len(selected_cases)}")
    print(f"REVIEW:      {len(review_cases)}")
    print(f"FAIL:        {len(failed_cases)}")

    if len(failure_summary) > 0:
        print("")
        print("Most common hard failures:")
        print(
            failure_summary.head(10).to_string(
                index=False
            )
        )

    if len(warning_summary) > 0:
        print("")
        print("Most common soft warnings:")
        print(
            warning_summary.head(10).to_string(
                index=False
            )
        )

    return result_df


# ============================================================
# Argument validation
# ============================================================

def validate_thresholds(
    hard_min_retained: Dict[str, float],
    warning_min_retained: Dict[str, float]
) -> None:
    for class_name in CLASSES:
        hard_value = hard_min_retained[
            class_name
        ]

        warning_value = warning_min_retained[
            class_name
        ]

        if not 0 <= hard_value <= 1:
            raise ValueError(
                f"{class_name} hard retained threshold "
                f"must be between 0 and 1."
            )

        if not 0 <= warning_value <= 1:
            raise ValueError(
                f"{class_name} warning retained threshold "
                f"must be between 0 and 1."
            )

        if warning_value < hard_value:
            raise ValueError(
                f"{class_name} warning retained threshold "
                f"must be greater than or equal to the "
                f"hard retained threshold."
            )


# ============================================================
# Main
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Select pseudo-labels using postprocessed "
            "anatomical QC and raw-to-postprocessed "
            "stability checks."
        )
    )

    parser.add_argument(
        "--postprocessed_qc_csv",
        type=str,
        required=True,
        help="Path to postprocessed_qc_metrics.csv."
    )

    parser.add_argument(
        "--qc_json",
        type=str,
        required=True,
        help="Path to qc_thresholds.json."
    )

    parser.add_argument(
        "--postprocessing_json",
        type=str,
        required=True,
        help=(
            "Path to "
            "postprocessing_thresholds.json."
        )
    )

    parser.add_argument(
        "--comparison_csv",
        type=str,
        default=None,
        help=(
            "Optional path to "
            "raw_vs_postprocessed_qc.csv."
        )
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="pseudo_label_selection"
    )

    # Volume hard-failure thresholds:
    # fail below GT lower limit * factor
    # or above GT upper limit * factor.
    parser.add_argument(
        "--volume_hard_lower_factor",
        type=float,
        default=0.50
    )

    parser.add_argument(
        "--volume_hard_upper_factor",
        type=float,
        default=2.00
    )

    parser.add_argument(
        "--fragment_hard_multiplier",
        type=float,
        default=3.0
    )

    parser.add_argument(
        "--boundary_warning_fraction",
        type=float,
        default=0.05,
        help=(
            "Fraction near either GT reference boundary "
            "classified as a warning."
        )
    )

    # Spatial distance thresholds.
    parser.add_argument(
        "--laa_warning_distance_mm",
        type=float,
        default=3.0
    )

    parser.add_argument(
        "--laa_hard_distance_mm",
        type=float,
        default=10.0
    )

    parser.add_argument(
        "--pv_warning_distance_mm",
        type=float,
        default=3.0
    )

    parser.add_argument(
        "--pv_hard_distance_mm",
        type=float,
        default=10.0
    )

    # Raw-to-postprocessed retained-ratio thresholds.
    parser.add_argument(
        "--la_hard_retained",
        type=float,
        default=0.50
    )

    parser.add_argument(
        "--laa_hard_retained",
        type=float,
        default=0.25
    )

    parser.add_argument(
        "--pv_hard_retained",
        type=float,
        default=0.15
    )

    parser.add_argument(
        "--la_warning_retained",
        type=float,
        default=0.80
    )

    parser.add_argument(
        "--laa_warning_retained",
        type=float,
        default=0.60
    )

    parser.add_argument(
        "--pv_warning_retained",
        type=float,
        default=0.40
    )

    parser.add_argument(
        "--ignore_missing_comparison",
        action="store_true",
        help=(
            "Do not create a warning when a case has no "
            "raw-to-postprocessed comparison row."
        )
    )

    args = parser.parse_args()

    if args.volume_hard_lower_factor <= 0:
        raise ValueError(
            "volume_hard_lower_factor must be > 0."
        )

    if args.volume_hard_upper_factor <= 1:
        raise ValueError(
            "volume_hard_upper_factor should be > 1."
        )

    if not 0 <= args.boundary_warning_fraction < 0.5:
        raise ValueError(
            "boundary_warning_fraction must be "
            "between 0 and 0.5."
        )

    if (
        args.laa_hard_distance_mm
        < args.laa_warning_distance_mm
    ):
        raise ValueError(
            "LAA hard distance must be greater than "
            "or equal to the warning distance."
        )

    if (
        args.pv_hard_distance_mm
        < args.pv_warning_distance_mm
    ):
        raise ValueError(
            "PV hard distance must be greater than "
            "or equal to the warning distance."
        )

    hard_min_retained = {
        "LA": args.la_hard_retained,
        "LAA": args.laa_hard_retained,
        "PV": args.pv_hard_retained
    }

    warning_min_retained = {
        "LA": args.la_warning_retained,
        "LAA": args.laa_warning_retained,
        "PV": args.pv_warning_retained
    }

    validate_thresholds(
        hard_min_retained=hard_min_retained,
        warning_min_retained=(
            warning_min_retained
        )
    )

    run_selection(
        postprocessed_qc_csv=(
            args.postprocessed_qc_csv
        ),
        qc_json=args.qc_json,
        postprocessing_json=(
            args.postprocessing_json
        ),
        output_dir=args.output_dir,
        comparison_csv=args.comparison_csv,
        hard_min_retained=hard_min_retained,
        warning_min_retained=(
            warning_min_retained
        ),
        volume_hard_lower_factor=(
            args.volume_hard_lower_factor
        ),
        volume_hard_upper_factor=(
            args.volume_hard_upper_factor
        ),
        fragment_hard_multiplier=(
            args.fragment_hard_multiplier
        ),
        boundary_warning_fraction=(
            args.boundary_warning_fraction
        ),
        laa_warning_distance_mm=(
            args.laa_warning_distance_mm
        ),
        laa_hard_distance_mm=(
            args.laa_hard_distance_mm
        ),
        pv_warning_distance_mm=(
            args.pv_warning_distance_mm
        ),
        pv_hard_distance_mm=(
            args.pv_hard_distance_mm
        ),
        missing_comparison_is_warning=(
            not args.ignore_missing_comparison
        )
    )


if __name__ == "__main__":
    main()