import os
import shutil
from pathlib import Path

from nnunetv2.dataset_conversion.generate_dataset_json import generate_dataset_json
from nnunetv2.paths import nnUNet_raw

import os
import random
import shutil


def make_out_dirs(output_root, dataset_id: int, task_name):
    dataset_name = f"Dataset{dataset_id:03d}_{task_name}"
    out_dir = Path(output_root) / dataset_name

    out_train_dir = out_dir / "imagesTr"
    out_labels_dir = out_dir / "labelsTr"
    out_test_dir = out_dir / "imagesTs"
    out_test_labels_dir = out_dir / "labelsTs"
  

    os.makedirs(out_train_dir, exist_ok=True)
    os.makedirs(out_labels_dir, exist_ok=True)
    os.makedirs(out_test_dir, exist_ok=True)
    os.makedirs(out_test_labels_dir, exist_ok=True)

    return out_dir, out_train_dir, out_labels_dir, out_test_dir, out_test_labels_dir 


def copy_cases(case_list, img_dir, label_dir):
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(label_dir, exist_ok=True)

    for case_id, img_path, label_path in case_list:
        new_img_name = f"{case_id}_0000.nii.gz"
        new_label_name = f"{case_id}.nii.gz"

        shutil.copy(img_path, os.path.join(img_dir, new_img_name))
        shutil.copy(label_path, os.path.join(label_dir, new_label_name))


def copy_cases_unlabeled(case_list, img_dir):
    os.makedirs(img_dir, exist_ok=True)

    for case_id, img_path in case_list:
        new_img_name = f"{case_id}_0000.nii.gz"

        shutil.copy(img_path, os.path.join(img_dir, new_img_name))



def collect_cases(input_root):
    #cases = []
    labeled_cases = []
    unlabeled_cases = []

    for folder in os.listdir(input_root):
        folder_path = os.path.join(input_root, folder)

        if not os.path.isdir(folder_path):
            continue

        for f in os.listdir(folder_path):
            if f.endswith(".nii.gz") and not f.startswith("label_"):
                case_id = f.replace(".nii.gz", "")
                img_path = os.path.join(folder_path, f)
                label_path = os.path.join(folder_path, f"label_{case_id}.nii.gz")

                if os.path.exists(label_path):
                    #cases.append((case_id, img_path, label_path))
                    labeled_cases.append((case_id, img_path, label_path))
                else:
                    unlabeled_cases.append((case_id, img_path))
                    #print(f"Missing label for {case_id}")

    print(f"Labeled cases: {len(labeled_cases)}")
    print(f"Unlabeled cases: {len(unlabeled_cases)}")

    #print(f"Total cases: {len(cases)}")
    #return cases
    return labeled_cases, unlabeled_cases

test_ID = ['0002', '0013', '0018', '0024', '0027', 
           '0030', '0032', '0033', '0036', '0050']

#test_ID = []



def prepare_dataset(input_root, output_root, dataset_id, pseudo_label_dir,task_name):
    """
    input_root: original dataset root containing labeled + unlabeled cases
    output_root: nnUNet_raw path
    dataset_id: new dataset id, e.g. 001
    pseudo_label_dir: folder containing selected GOOD pseudo labels
    pseudo_good_ids: list of case ids, e.g. ["0101", "0105", "0120"]
    """
    out_dir, train_dir, labels_dir, test_dir, test_labels_dir= make_out_dirs(
        output_root=output_root,
        dataset_id=dataset_id,
        task_name=task_name
    )

    print("out_dir:", out_dir)
    print("train_dir:", train_dir)
    print("labels_dir:", labels_dir)
    print("test_dir:", test_dir)
    print("test_labels_dir:", test_labels_dir)

    labeled_cases, unlabeled_cases = collect_cases(input_root)

    pseudo_good_ids = []
    for f in os.listdir(pseudo_label_dir):
        if f.endswith(".nii.gz"):
            case_id = f.replace(".nii.gz", "")
            pseudo_good_ids.append(case_id)

    print("Good pseudo-label cases:", pseudo_good_ids)
    print("Total good pseudo-label cases:", len(pseudo_good_ids))

    pseudo_cases = []
    remaining_unlabeled_cases = []

    for case_id, img_path in unlabeled_cases:
        if case_id in pseudo_good_ids:
            pseudo_label_path = os.path.join(pseudo_label_dir, f"{case_id}.nii.gz")

            if not os.path.exists(pseudo_label_path):
                raise FileNotFoundError(f"Missing pseudo-label: {pseudo_label_path}")

            pseudo_cases.append((case_id, img_path, pseudo_label_path))
        else:
            remaining_unlabeled_cases.append((case_id, img_path))

    test_ID_set = set(test_ID)
    train_labeled_cases = []
    heldout_test_cases = []

    for case_id, img_path, label_path in labeled_cases:
        if case_id in test_ID_set:
            heldout_test_cases.append((case_id, img_path, label_path))
        else:
            train_labeled_cases.append((case_id, img_path, label_path))

    all_training_cases = train_labeled_cases + pseudo_cases

    # training images + labels
    copy_cases(all_training_cases, train_dir, labels_dir)

    # unlabeled competition/test images
    copy_cases_unlabeled(remaining_unlabeled_cases, test_dir)

    # labeled held-out test images + labels
    copy_cases(heldout_test_cases, test_dir, test_labels_dir)

    
    num_training_cases = len(all_training_cases)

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

    print("✅ Done.")
    print(f"Real labeled training cases: {len(train_labeled_cases)}")
    print(f"Held-out labeled test cases: {len(heldout_test_cases)}")
    print(f"Pseudo-labeled training cases: {len(pseudo_cases)}")
    print(f"Total training cases: {num_training_cases}")
    print(f"Remaining unlabeled test cases: {len(remaining_unlabeled_cases)}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-i",
        "--input_root",
        type=str,
        help="The downloaded CARE dataset dir.",
    )
    parser.add_argument(
        "-o",
        "--output_root",
        type=str,
        help="The dataset dir.that split into training and testing folders and generate dataset.json file.",
    )
    parser.add_argument(
        "-d", "--dataset_id", required=False, type=int, default=00, help="nnU-Net Dataset ID, default: 27"
    )
    parser.add_argument(
        '--pseudo_label_dir', 
        type = str, required = True,
        help = 'The output selected pseudo label data path')
    
    parser.add_argument(
        '--task_name', 
        type = str, required = True,
        help = 'Name of data set')
    
    args = parser.parse_args()
    
    print("Converting...")
    prepare_dataset(args.input_root, args.output_root, args.dataset_id, args.pseudo_label_dir, args.task_name)
    print("Done!")


