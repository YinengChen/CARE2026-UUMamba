import os
import shutil
from pathlib import Path

from nnunetv2.dataset_conversion.generate_dataset_json import generate_dataset_json
from nnunetv2.paths import nnUNet_raw

import os
import random
import shutil
import nibabel as nib
import numpy as np
import SimpleITK as sitk


def make_out_dirs(output_root, dataset_id: int, task_name):
    dataset_name = f"Dataset{dataset_id:03d}_{task_name}"
    out_dir = Path(output_root) / dataset_name

    if out_dir.exists():
        shutil.rmtree(out_dir)  # clear old files

    out_train_dir = out_dir / "imagesTr"
    out_labels_dir = out_dir / "labelsTr"
    out_test_dir = out_dir / "imagesTs"
    out_testlabels_dir = out_dir / "labelsTs"

    os.makedirs(out_train_dir, exist_ok=True)
    os.makedirs(out_labels_dir, exist_ok=True)
    os.makedirs(out_test_dir, exist_ok=True)
    os.makedirs(out_testlabels_dir, exist_ok=True)

    return out_dir, out_train_dir, out_labels_dir, out_test_dir, out_testlabels_dir

def collect_cases(input_root):
    labeled_cases = []
    unlabeled_cases = []

    for folder in sorted(os.listdir(input_root)):
        folder_path = os.path.join(input_root, folder)

        if not os.path.isdir(folder_path):
            continue

        img_path = os.path.join(folder_path, "enhanced.nii.gz")
        label_path = os.path.join(folder_path, "atriumSegImgMO.nii.gz")

        if not os.path.exists(img_path):
            print(f"Missing image: {img_path}")
            continue

        id_num = int(folder.split("_")[-1])
        case_id = f"{id_num:04d}"

        if os.path.exists(label_path):
            labeled_cases.append((case_id, img_path, label_path))
        else:
            unlabeled_cases.append((case_id, img_path))

    print(f"Labeled cases: {len(labeled_cases)}")
    print(f"Unlabeled cases: {len(unlabeled_cases)}")

    return labeled_cases, unlabeled_cases 


def split_cases(cases, val_num=10, seed=42):
    random.seed(seed)
    cases = cases.copy()
    random.shuffle(cases)

    val_cases = cases[:val_num]
    train_cases = cases[val_num:]

    print("Validation cases:")
    for case_id, _, _ in val_cases:
        print(case_id)

    print(f"Train: {len(train_cases)}, Val: {len(val_cases)}")
    return train_cases, val_cases

def copy_cases(case_list, img_dir, label_dir):
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(label_dir, exist_ok=True)

    for case_id, img_path, label_path in case_list:
        new_img_name = f"{case_id}_0000.nii.gz"
        new_label_name = f"{case_id}.nii.gz"

        shutil.copy(img_path, os.path.join(img_dir, new_img_name))

        # label: convert 255 -> 1
        seg = nib.load(label_path)
        seg_data = np.asanyarray(seg.dataobj)
        seg_data = (seg_data > 0).astype(np.uint8) # Convert any nonzero label, e.g. 420, to 1
        new_seg = nib.Nifti1Image(seg_data, affine=seg.affine)
        new_seg.set_data_dtype(np.uint8)
        nib.save(new_seg, os.path.join(label_dir, new_label_name))



def copy_cases_unlabeled(case_list, img_dir):
    os.makedirs(img_dir, exist_ok=True)

    for case_id, img_path in case_list:
        new_img_name = f"{case_id}_0000.nii.gz"

        shutil.copy(img_path, os.path.join(img_dir, new_img_name))


def prepare_dataset(input_root, output_root, dataset_id, task_name, do_split=True, val_num=10, seed=42):
    
    out_dir, train_dir, labels_dir, test_dir, testlabels_dir = make_out_dirs(
        output_root=output_root,
        dataset_id=dataset_id,
        task_name=task_name
    )

    print("out_dir:", out_dir)
    print("train_dir:", train_dir)
    print("labels_dir:", labels_dir)
    print("test_dir:", test_dir)
    print("testlabels_dir:", testlabels_dir)

    labeled_cases, unlabeled_cases = collect_cases(input_root)

    if do_split:
        train_cases, val_cases = split_cases(labeled_cases, val_num, seed)

        copy_cases(train_cases,train_dir, labels_dir)

        copy_cases(val_cases,test_dir, testlabels_dir)

        num_training_cases = len(train_cases)
    else:
        # use all data as training
        copy_cases(labeled_cases,train_dir, labels_dir)
        num_training_cases = len(labeled_cases)

    generate_dataset_json(
        str(out_dir),
        channel_names={
            0: "MRI",
        },
        labels={
            "background": 0,
            "LA": 1
        },
        file_ending=".nii.gz",
        num_training_cases=num_training_cases,
    )

    print("✅ Done.")


def prepare_dataset_validation(input_root, output_root, dataset_id,task_name):
    
    out_dir, train_dir, labels_dir, test_dir, testlabels_dir = make_out_dirs(
        output_root=output_root,
        dataset_id=dataset_id,
        task_name=task_name
    )

    print("out_dir:", out_dir)
    print("train_dir:", train_dir)
    print("labels_dir:", labels_dir)
    print("test_dir:", test_dir)
    print("testlabels_dir:", testlabels_dir)

    
    test_dir = os.path.join(test_dir , "validation")
    print("validation test_dir:", test_dir)

    #cases = collect_cases(input_root)
    _, unlabeled_cases = collect_cases(input_root)

    # use all data as training
    copy_cases_unlabeled(unlabeled_cases,test_dir)

    print("✅ Done.")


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
        '--task_name', 
        type = str, required = True,
        help = 'Name of data set')
    
    parser.add_argument("--val_num", type=int, default=10)

    parser.add_argument("--seed", type=int, default=42)
    
    parser.add_argument(
        "--no_split",
        action="store_true",
        help="Use all labeled cases for training.",
    )

    args = parser.parse_args()

    print("Converting...")
    prepare_dataset(
        input_root=args.input_root,
        output_root=args.output_root,
        dataset_id=args.dataset_id,
        task_name=args.task_name,
        do_split=not args.no_split,
        val_num=args.val_num,
        seed=args.seed,
    )
    
    print("Done!")
