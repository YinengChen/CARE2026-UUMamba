import os
import shutil
from pathlib import Path
from statistics import mode

from nnunetv2.dataset_conversion.generate_dataset_json import generate_dataset_json
from nnunetv2.paths import nnUNet_raw

import os
import random
import shutil



def make_out_dirs(output_root, dataset_id: int, task_name, clean=True):
    dataset_name = f"Dataset{dataset_id:03d}_{task_name}"
    out_dir = Path(output_root) / dataset_name

    if clean and out_dir.exists():
        shutil.rmtree(out_dir)

    out_train_dir = out_dir / "imagesTr"
    out_labels_dir = out_dir / "labelsTr"
    out_test_dir = out_dir / "imagesTs"
    out_testlabels_dir = out_dir / "labelsTs"
    out_validation_dir = out_dir / "imagesVal"

    for d in [out_train_dir, out_labels_dir, out_test_dir, out_testlabels_dir, out_validation_dir]:
        os.makedirs(d, exist_ok=True)

    return out_dir, out_train_dir, out_labels_dir, out_test_dir, out_testlabels_dir, out_validation_dir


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

def split_cases(cases, val_num=10, seed=42):
    random.seed(seed)

    cases = cases.copy()
    random.shuffle(cases)

    val_cases = cases[:val_num]
    train_cases = cases[val_num:]

    print(f"Train: {len(train_cases)}, Val: {len(val_cases)}")

    return train_cases, val_cases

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

import os
import glob

def collect_validation_cases(input_root):
    cases = []

    for folder in sorted(os.listdir(input_root)):
        folder_path = os.path.join(input_root, folder)

        if not os.path.isdir(folder_path):
            continue
        if not folder.startswith("val_"):
            continue

        case_num = int(folder.replace("val_", ""))
        case_id = f"{case_num:04d}"

        nii_files = glob.glob(os.path.join(folder_path, "*.nii.gz"))

        if len(nii_files) == 1:
            cases.append((case_id, nii_files[0]))
        elif len(nii_files) == 0:
            print(f"No .nii.gz found in {folder_path}")
        else:
            print(f"Multiple .nii.gz files found in {folder_path}")

    print(f"Validation cases found: {len(cases)}")
    return cases

def prepare_dataset(input_root, output_root, dataset_id, task_name, mode="train", val_num=10, seed=42):
    
    clean = mode in ["train", "split"]
    
    out_dir, train_dir, labels_dir, test_dir, testlabels_dir, validation_dir = make_out_dirs(
        output_root=output_root,
        dataset_id=dataset_id,
        task_name=task_name,
        clean=clean
    )

    print("out_dir:", out_dir)
    print("train_dir:", train_dir)
    print("labels_dir:", labels_dir)
    print("test_dir:", test_dir)
    print("testlabels_dir:", testlabels_dir)
    print("validation_dir:", validation_dir)

    if mode == "validation":
        val_cases = collect_validation_cases(input_root)
        copy_cases_unlabeled(val_cases, validation_dir)
        print("✅ Validation dataset ready.")
        return
    #cases = collect_cases(input_root)
    labeled_cases, unlabeled_cases = collect_cases(input_root)

    if mode == "split":
        train_cases, val_cases = split_cases(labeled_cases, val_num, seed)

        copy_cases(train_cases,train_dir, labels_dir)

        copy_cases(val_cases,test_dir, testlabels_dir)

        num_training_cases = len(train_cases)
    elif mode == "train":
        # use all data as training
        copy_cases(labeled_cases,train_dir, labels_dir)
        copy_cases_unlabeled(unlabeled_cases,test_dir)
        num_training_cases = len(labeled_cases)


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



if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--train_root", type=str, required=False)
    parser.add_argument("--val_root", type=str, required=False)
    parser.add_argument(
        "--mode",
        type=str,
        choices=["train", "split", "validation"],
        required=True,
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
        '--task_name', 
        type = str, required = True,
        help = 'Name of data set')
    
    parser.add_argument(
        '--validation',
        action='store_true',
        help='Use validation split')
    
    parser.add_argument("--val_num", type=int, default=10)

    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.mode in ["train", "split"] and args.train_root is None:
        raise ValueError("--train_root is required for train/split mode")

    if args.mode == "validation" and args.val_root is None:
        raise ValueError("--val_root is required for validation mode")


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
        seed=args.seed
    )
    print("Done!")
