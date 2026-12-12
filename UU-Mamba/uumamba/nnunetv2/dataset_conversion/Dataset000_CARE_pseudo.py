import argparse
import glob
import json
import os
import random
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from nnunetv2.dataset_conversion.generate_dataset_json import (
    generate_dataset_json,
)


LabeledCase = Tuple[str, str, str]
UnlabeledCase = Tuple[str, str]


# ============================================================
# Output directories
# ============================================================

def make_out_dirs(
    output_root: str,
    dataset_id: int,
    task_name: str,
    clean: bool = True,
):
    dataset_name = f"Dataset{dataset_id:03d}_{task_name}"
    out_dir = Path(output_root) / dataset_name

    if clean and out_dir.exists():
        print(f"Removing existing dataset: {out_dir}")
        shutil.rmtree(out_dir)

    out_train_dir = out_dir / "imagesTr"
    out_labels_dir = out_dir / "labelsTr"
    out_test_dir = out_dir / "imagesTs"
    out_testlabels_dir = out_dir / "labelsTs"
    out_validation_dir = out_dir / "imagesVal"

    for directory in [
        out_train_dir,
        out_labels_dir,
        out_test_dir,
        out_testlabels_dir,
        out_validation_dir,
    ]:
        directory.mkdir(parents=True, exist_ok=True)

    return (
        out_dir,
        out_train_dir,
        out_labels_dir,
        out_test_dir,
        out_testlabels_dir,
        out_validation_dir,
    )


# ============================================================
# Case ID utilities
# ============================================================

def normalize_case_id(case_id: str) -> str:
    """
    Normalize case IDs from filenames or JSON entries.

    Examples
    --------
    0001.nii.gz       -> 0001
    0001_0000.nii.gz  -> 0001
    val_1             -> 0001
    test_01           -> 0001
    """
    case_id = str(case_id).strip()

    if case_id.endswith(".nii.gz"):
        case_id = case_id[:-7]

    if case_id.endswith("_0000"):
        case_id = case_id[:-5]

    for prefix in ("val_", "test_", "train_"):
        if case_id.startswith(prefix):
            suffix = case_id[len(prefix):]

            if suffix.isdigit():
                return f"{int(suffix):04d}"

    return case_id


# ============================================================
# Collect GT and unlabeled cases
# ============================================================

def collect_cases(
    input_root: str,
) -> Tuple[List[LabeledCase], List[UnlabeledCase]]:
    labeled_cases: List[LabeledCase] = []
    unlabeled_cases: List[UnlabeledCase] = []

    input_root = os.path.abspath(input_root)

    if not os.path.isdir(input_root):
        raise NotADirectoryError(
            f"Input root does not exist: {input_root}"
        )

    for folder in sorted(os.listdir(input_root)):
        folder_path = os.path.join(input_root, folder)

        if not os.path.isdir(folder_path):
            continue

        for filename in sorted(os.listdir(folder_path)):
            if not filename.endswith(".nii.gz"):
                continue

            if filename.startswith("label_"):
                continue

            case_id = normalize_case_id(filename)
            image_path = os.path.join(folder_path, filename)
            label_path = os.path.join(
                folder_path,
                f"label_{case_id}.nii.gz",
            )

            if os.path.exists(label_path):
                labeled_cases.append(
                    (case_id, image_path, label_path)
                )
            else:
                unlabeled_cases.append(
                    (case_id, image_path)
                )

    # Detect duplicated case IDs
    labeled_ids = [case[0] for case in labeled_cases]
    unlabeled_ids = [case[0] for case in unlabeled_cases]

    duplicated_labeled = {
        case_id
        for case_id in labeled_ids
        if labeled_ids.count(case_id) > 1
    }

    duplicated_unlabeled = {
        case_id
        for case_id in unlabeled_ids
        if unlabeled_ids.count(case_id) > 1
    }

    if duplicated_labeled:
        raise ValueError(
            "Duplicated labeled case IDs found: "
            f"{sorted(duplicated_labeled)}"
        )

    if duplicated_unlabeled:
        raise ValueError(
            "Duplicated unlabeled case IDs found: "
            f"{sorted(duplicated_unlabeled)}"
        )

    print(f"Labeled GT cases: {len(labeled_cases)}")
    print(f"Unlabeled cases: {len(unlabeled_cases)}")

    return labeled_cases, unlabeled_cases


# ============================================================
# Train-validation split
# ============================================================

def split_cases(
    cases: List[LabeledCase],
    val_num: int = 10,
    seed: int = 42,
) -> Tuple[List[LabeledCase], List[LabeledCase]]:
    if val_num < 0:
        raise ValueError("val_num cannot be negative.")

    if val_num >= len(cases):
        raise ValueError(
            f"val_num={val_num} must be smaller than "
            f"the number of labeled cases ({len(cases)})."
        )

    random.seed(seed)

    shuffled_cases = cases.copy()
    random.shuffle(shuffled_cases)

    val_cases = shuffled_cases[:val_num]
    train_cases = shuffled_cases[val_num:]

    print(f"GT train: {len(train_cases)}")
    print(f"GT validation/test: {len(val_cases)}")

    return train_cases, val_cases


# ============================================================
# Copy GT cases
# ============================================================

def copy_cases(
    case_list: List[LabeledCase],
    image_dir: Path,
    label_dir: Path,
) -> int:
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    copied = 0

    for case_id, image_path, label_path in case_list:
        case_id = normalize_case_id(case_id)

        new_image_name = f"{case_id}_0000.nii.gz"
        new_label_name = f"{case_id}.nii.gz"

        target_image = image_dir / new_image_name
        target_label = label_dir / new_label_name

        if not os.path.exists(image_path):
            raise FileNotFoundError(
                f"GT image not found: {image_path}"
            )

        if not os.path.exists(label_path):
            raise FileNotFoundError(
                f"GT label not found: {label_path}"
            )

        shutil.copy2(image_path, target_image)
        shutil.copy2(label_path, target_label)

        copied += 1

    return copied


def copy_cases_unlabeled(
    case_list: List[UnlabeledCase],
    image_dir: Path,
) -> int:
    image_dir.mkdir(parents=True, exist_ok=True)

    copied = 0

    for case_id, image_path in case_list:
        case_id = normalize_case_id(case_id)
        new_image_name = f"{case_id}_0000.nii.gz"

        if not os.path.exists(image_path):
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        shutil.copy2(
            image_path,
            image_dir / new_image_name,
        )

        copied += 1

    return copied


# ============================================================
# Selected pseudo-label utilities
# ============================================================

def load_selected_cases(
    selected_json: str,
) -> Set[str]:
    if not os.path.exists(selected_json):
        raise FileNotFoundError(
            f"Selected-cases JSON not found: {selected_json}"
        )

    with open(selected_json, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict):
        if "cases" not in data:
            raise KeyError(
                "selected_cases.json must contain a 'cases' field."
            )

        selected = data["cases"]

    elif isinstance(data, list):
        selected = data

    else:
        raise ValueError(
            "Selected JSON must be either a list or a "
            "dictionary containing a 'cases' list."
        )

    selected_case_ids = {
        normalize_case_id(case_id)
        for case_id in selected
    }

    print(
        f"Selected pseudo-label IDs loaded: "
        f"{len(selected_case_ids)}"
    )

    return selected_case_ids


def build_unlabeled_image_lookup(
    unlabeled_cases: List[UnlabeledCase],
) -> Dict[str, str]:
    lookup: Dict[str, str] = {}

    for case_id, image_path in unlabeled_cases:
        normalized_id = normalize_case_id(case_id)

        if normalized_id in lookup:
            raise ValueError(
                f"Duplicated unlabeled case ID: {normalized_id}"
            )

        lookup[normalized_id] = image_path

    return lookup


def find_pseudo_label(
    pseudo_label_root: str,
    case_id: str,
) -> Optional[str]:
    """
    Search common pseudo-label filename structures.

    Supported examples:
        pseudo_root/0001.nii.gz
        pseudo_root/0001_pred.nii.gz
        pseudo_root/pseudo_0001.nii.gz
        pseudo_root/val_1/0001.nii.gz
        pseudo_root/test_01/01_pred.nii.gz
    """
    normalized_id = normalize_case_id(case_id)

    numeric_id = None
    if normalized_id.isdigit():
        numeric_id = int(normalized_id)

    candidate_names = [
        f"{normalized_id}.nii.gz",
        f"{normalized_id}_pred.nii.gz",
        f"pseudo_{normalized_id}.nii.gz",
        f"label_{normalized_id}.nii.gz",
    ]

    if numeric_id is not None:
        candidate_names.extend(
            [
                f"{numeric_id}.nii.gz",
                f"{numeric_id:02d}.nii.gz",
                f"{numeric_id:02d}_pred.nii.gz",
                f"{numeric_id:04d}_pred.nii.gz",
            ]
        )

    # Directly under pseudo_label_root
    for candidate_name in candidate_names:
        candidate_path = os.path.join(
            pseudo_label_root,
            candidate_name,
        )

        if os.path.exists(candidate_path):
            return candidate_path

    # Recursive search
    for candidate_name in candidate_names:
        matches = glob.glob(
            os.path.join(
                pseudo_label_root,
                "**",
                candidate_name,
            ),
            recursive=True,
        )

        if len(matches) == 1:
            return matches[0]

        if len(matches) > 1:
            raise RuntimeError(
                f"Multiple pseudo-label files found for "
                f"case {case_id}: {matches}"
            )

    return None


def copy_selected_pseudo_cases(
    selected_case_ids: Set[str],
    unlabeled_cases: List[UnlabeledCase],
    pseudo_label_root: str,
    image_dir: Path,
    label_dir: Path,
    gt_case_ids: Set[str],
    strict: bool = True,
) -> Tuple[int, List[str]]:
    """
    Copy selected unlabeled images and pseudo-labels into
    imagesTr and labelsTr using their original case IDs.
    """
    image_lookup = build_unlabeled_image_lookup(
        unlabeled_cases
    )

    copied = 0
    skipped: List[str] = []

    for original_case_id in sorted(selected_case_ids):
        case_id = normalize_case_id(original_case_id)

        # Safety check: GT and pseudo-label IDs should not overlap.
        if case_id in gt_case_ids:
            message = (
                f"Selected pseudo case {case_id} already exists "
                "as a ground-truth training case."
            )

            if strict:
                raise ValueError(message)

            print(f"Warning: {message} Skipping.")
            skipped.append(case_id)
            continue

        image_path = image_lookup.get(case_id)

        if image_path is None:
            message = (
                f"Original unlabeled image not found for "
                f"selected case: {case_id}"
            )

            if strict:
                raise FileNotFoundError(message)

            print(f"Warning: {message}")
            skipped.append(case_id)
            continue

        pseudo_label_path = find_pseudo_label(
            pseudo_label_root=pseudo_label_root,
            case_id=case_id,
        )

        if pseudo_label_path is None:
            message = (
                f"Pseudo-label not found for selected case: "
                f"{case_id}"
            )

            if strict:
                raise FileNotFoundError(message)

            print(f"Warning: {message}")
            skipped.append(case_id)
            continue

        # Keep the original case ID.
        target_image = (
            image_dir / f"{case_id}_0000.nii.gz"
        )

        target_label = (
            label_dir / f"{case_id}.nii.gz"
        )

        if target_image.exists():
            raise FileExistsError(
                f"Target image already exists: {target_image}"
            )

        if target_label.exists():
            raise FileExistsError(
                f"Target label already exists: {target_label}"
            )

        shutil.copy2(
            image_path,
            target_image,
        )

        shutil.copy2(
            pseudo_label_path,
            target_label,
        )

        copied += 1

        print(
            f"Copied pseudo case {case_id}: "
            f"{os.path.basename(image_path)} -> "
            f"{target_image.name}, "
            f"{os.path.basename(pseudo_label_path)} -> "
            f"{target_label.name}"
        )

    return copied, skipped

# ============================================================
# Validation cases
# ============================================================

def collect_validation_cases(
    input_root: str,
) -> List[UnlabeledCase]:
    cases: List[UnlabeledCase] = []

    for folder in sorted(os.listdir(input_root)):
        folder_path = os.path.join(input_root, folder)

        if not os.path.isdir(folder_path):
            continue

        if not folder.startswith("val_"):
            continue

        suffix = folder.replace("val_", "")

        if not suffix.isdigit():
            print(f"Invalid validation folder: {folder}")
            continue

        case_num = int(suffix)
        case_id = f"{case_num:04d}"

        nii_files = [
            path
            for path in glob.glob(
                os.path.join(folder_path, "*.nii.gz")
            )
            if not os.path.basename(path).startswith("label_")
        ]

        if len(nii_files) == 1:
            cases.append((case_id, nii_files[0]))

        elif len(nii_files) == 0:
            print(
                f"No image .nii.gz found in {folder_path}"
            )

        else:
            print(
                f"Multiple image .nii.gz files found in "
                f"{folder_path}: {nii_files}"
            )

    print(f"Validation cases found: {len(cases)}")

    return cases


# ============================================================
# Dataset preparation
# ============================================================

def prepare_dataset(
    input_root: str,
    output_root: str,
    dataset_id: int,
    task_name: str,
    mode: str = "train",
    val_num: int = 10,
    seed: int = 42,
    pseudo_label_root: Optional[str] = None,
    selected_json: Optional[str] = None,
    strict_pseudo: bool = True,
):
    clean = mode in ["train", "split"]

    (
        out_dir,
        train_dir,
        labels_dir,
        test_dir,
        testlabels_dir,
        validation_dir,
    ) = make_out_dirs(
        output_root=output_root,
        dataset_id=dataset_id,
        task_name=task_name,
        clean=clean,
    )

    print("out_dir:", out_dir)
    print("train_dir:", train_dir)
    print("labels_dir:", labels_dir)
    print("test_dir:", test_dir)
    print("testlabels_dir:", testlabels_dir)
    print("validation_dir:", validation_dir)

    # --------------------------------------------------------
    # Validation-only conversion
    # --------------------------------------------------------

    if mode == "validation":
        val_cases = collect_validation_cases(
            input_root
        )

        copy_cases_unlabeled(
            val_cases,
            validation_dir,
        )

        print("Validation dataset ready.")
        return

    # --------------------------------------------------------
    # Collect GT and unlabeled cases
    # --------------------------------------------------------

    labeled_cases, unlabeled_cases = collect_cases(
        input_root
    )

    # --------------------------------------------------------
    # Prepare GT data
    # --------------------------------------------------------

    if mode == "split":
        gt_train_cases, gt_test_cases = split_cases(
            labeled_cases,
            val_num=val_num,
            seed=seed,
        )

        n_gt_train = copy_cases(
            gt_train_cases,
            train_dir,
            labels_dir,
        )

        copy_cases(
            gt_test_cases,
            test_dir,
            testlabels_dir,
        )

        gt_training_case_ids = {
            normalize_case_id(case[0])
            for case in gt_train_cases
        }

    elif mode == "train":
        n_gt_train = copy_cases(
            labeled_cases,
            train_dir,
            labels_dir,
        )

        # Keep non-selected unlabeled images in imagesTs below.
        gt_training_case_ids = {
            normalize_case_id(case[0])
            for case in labeled_cases
        }

    else:
        raise ValueError(f"Unsupported mode: {mode}")

    # --------------------------------------------------------
    # Add selected pseudo-labels to imagesTr/labelsTr
    # --------------------------------------------------------

    n_pseudo_train = 0
    skipped_pseudo: List[str] = []
    selected_case_ids: Set[str] = set()

    pseudo_enabled = (
        pseudo_label_root is not None
        or selected_json is not None
    )

    if pseudo_enabled:
        if pseudo_label_root is None:
            raise ValueError(
                "--pseudo_label_root is required when "
                "using selected pseudo-labels."
            )

        if selected_json is None:
            raise ValueError(
                "--selected_json is required when using "
                "selected pseudo-labels."
            )

        selected_case_ids = load_selected_cases(
            selected_json
        )

        n_pseudo_train, skipped_pseudo = (
            copy_selected_pseudo_cases(
                selected_case_ids=selected_case_ids,
                unlabeled_cases=unlabeled_cases,
                pseudo_label_root=pseudo_label_root,
                image_dir=train_dir,
                label_dir=labels_dir,
                gt_case_ids=gt_training_case_ids,
                strict=strict_pseudo,
            )
        )

    # --------------------------------------------------------
    # Copy remaining unlabeled images into imagesTs
    # --------------------------------------------------------

    if mode == "train":
        remaining_unlabeled_cases = [
            (case_id, image_path)
            for case_id, image_path in unlabeled_cases
            if normalize_case_id(case_id)
            not in selected_case_ids
        ]

        copy_cases_unlabeled(
            remaining_unlabeled_cases,
            test_dir,
        )

        print(
            "Remaining unlabeled cases copied to imagesTs: "
            f"{len(remaining_unlabeled_cases)}"
        )

    # --------------------------------------------------------
    # Generate dataset.json
    # --------------------------------------------------------

    num_training_cases = (
        n_gt_train + n_pseudo_train
    )

    generate_dataset_json(
        str(out_dir),
        channel_names={
            0: "CT",
        },
        labels={
            "background": 0,
            "LA": 1,
            "LAA": 2,
            "PV": 3,
        },
        file_ending=".nii.gz",
        num_training_cases=num_training_cases,
    )

    # --------------------------------------------------------
    # Save pseudo-label provenance
    # --------------------------------------------------------

    provenance = {
        "dataset_name": out_dir.name,
        "mode": mode,
        "n_gt_training_cases": n_gt_train,
        "n_pseudo_training_cases": n_pseudo_train,
        "n_total_training_cases": num_training_cases,
        "selected_pseudo_case_ids": sorted(
            selected_case_ids
        ),
        "skipped_pseudo_case_ids": sorted(
            skipped_pseudo
        ),
    }

    provenance_path = (
        out_dir / "pseudo_label_provenance.json"
    )

    with open(
        provenance_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            provenance,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # --------------------------------------------------------
    # Final verification
    # --------------------------------------------------------

    n_images_tr = len(
        list(train_dir.glob("*_0000.nii.gz"))
    )

    n_labels_tr = len(
        list(labels_dir.glob("*.nii.gz"))
    )

    if n_images_tr != n_labels_tr:
        raise RuntimeError(
            "Training image-label count mismatch: "
            f"imagesTr={n_images_tr}, "
            f"labelsTr={n_labels_tr}"
        )

    if n_images_tr != num_training_cases:
        raise RuntimeError(
            "Training count does not match dataset.json: "
            f"files={n_images_tr}, "
            f"num_training_cases={num_training_cases}"
        )

    print("")
    print("=" * 55)
    print("Dataset preparation completed")
    print(f"Output dataset: {out_dir}")
    print(f"GT training cases: {n_gt_train}")
    print(f"Pseudo-label training cases: {n_pseudo_train}")
    print(f"Total training cases: {num_training_cases}")
    print(f"imagesTr files: {n_images_tr}")
    print(f"labelsTr files: {n_labels_tr}")
    print(f"Provenance: {provenance_path}")
    print("=" * 55)


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train_root",
        type=str,
        required=False,
    )

    parser.add_argument(
        "--val_root",
        type=str,
        required=False,
    )

    parser.add_argument(
        "--mode",
        type=str,
        choices=[
            "train",
            "split",
            "validation",
        ],
        required=True,
    )

    parser.add_argument(
        "-o",
        "--output_root",
        type=str,
        required=True,
        help=(
            "Parent directory where DatasetXXX_Name "
            "will be created."
        ),
    )

    parser.add_argument(
        "-d",
        "--dataset_id",
        type=int,
        default=0,
        help="New nnU-Net dataset ID.",
    )

    parser.add_argument(
        "--task_name",
        type=str,
        required=True,
        help="New nnU-Net dataset name.",
    )

    parser.add_argument(
        "--val_num",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    # New pseudo-label arguments
    parser.add_argument(
        "--pseudo_label_root",
        type=str,
        default=None,
        help=(
            "Directory containing post-processed "
            "pseudo-label .nii.gz files."
        ),
    )

    parser.add_argument(
        "--selected_json",
        type=str,
        default=None,
        help=(
            "Path to selected_cases.json containing "
            "the accepted pseudo-label case IDs."
        ),
    )

    parser.add_argument(
        "--skip_missing_pseudo",
        action="store_true",
        help=(
            "Skip selected cases with missing images or "
            "pseudo-labels instead of raising an error."
        ),
    )

    args = parser.parse_args()

    if (
        args.mode in ["train", "split"]
        and args.train_root is None
    ):
        raise ValueError(
            "--train_root is required for train/split mode."
        )

    if (
        args.mode == "validation"
        and args.val_root is None
    ):
        raise ValueError(
            "--val_root is required for validation mode."
        )

    if (
        args.selected_json is None
        and args.pseudo_label_root is not None
    ):
        raise ValueError(
            "--selected_json must be provided together with "
            "--pseudo_label_root."
        )

    if (
        args.selected_json is not None
        and args.pseudo_label_root is None
    ):
        raise ValueError(
            "--pseudo_label_root must be provided together "
            "with --selected_json."
        )

    print("Converting...")

    if args.mode == "validation":
        input_root = args.val_root
    else:
        input_root = args.train_root

    prepare_dataset(
        input_root=input_root,
        output_root=args.output_root,
        dataset_id=args.dataset_id,
        task_name=args.task_name,
        mode=args.mode,
        val_num=args.val_num,
        seed=args.seed,
        pseudo_label_root=args.pseudo_label_root,
        selected_json=args.selected_json,
        strict_pseudo=not args.skip_missing_pseudo,
    )

    print("Done!")


if __name__ == "__main__":
    main()