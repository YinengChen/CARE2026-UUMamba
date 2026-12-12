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

def get_bbox_from_mask(mask, margin=(40, 40, 20)):
    """
    mask shape is z, y, x in SimpleITK numpy array.
    margin is also z, y, x.
    """
    coords = np.argwhere(mask > 0)

    zmin, ymin, xmin = coords.min(axis=0)
    zmax, ymax, xmax = coords.max(axis=0) + 1

    mz, my, mx = margin
    shape = mask.shape

    zmin = max(0, zmin - mz)
    ymin = max(0, ymin - my)
    xmin = max(0, xmin - mx)

    zmax = min(shape[0], zmax + mz)
    ymax = min(shape[1], ymax + my)
    xmax = min(shape[2], xmax + mx)

    return zmin, zmax, ymin, ymax, xmin, xmax


def crop_sitk_image(img, bbox):
    zmin, zmax, ymin, ymax, xmin, xmax = bbox

    # SimpleITK uses x, y, z order for index and size
    index = [int(xmin), int(ymin), int(zmin)]
    size = [
        int(xmax - xmin),
        int(ymax - ymin),
        int(zmax - zmin),
    ]

    roi = sitk.RegionOfInterest(img, size=size, index=index)
    return roi


def crop_case(mri_path, la_path, scar_path, out_img0, out_img1, out_label):
    mri = sitk.ReadImage(mri_path)
    la = sitk.ReadImage(la_path)
    scar = sitk.ReadImage(scar_path)

    la_arr = sitk.GetArrayFromImage(la)
    la_arr = la_arr > 0

    bbox = get_bbox_from_mask(la_arr, margin=(20, 40, 40))  # z,y,x

    mri_crop = crop_sitk_image(mri, bbox)
    la_crop = crop_sitk_image(la, bbox)
    scar_crop = crop_sitk_image(scar, bbox)

    # convert labels to 0/1
    la_arr_crop = (sitk.GetArrayFromImage(la_crop) > 0).astype(np.uint8)
    scar_arr_crop = (sitk.GetArrayFromImage(scar_crop) > 0).astype(np.uint8)

    la_crop_out = sitk.GetImageFromArray(la_arr_crop)
    la_crop_out.CopyInformation(la_crop)

    scar_crop_out = sitk.GetImageFromArray(scar_arr_crop)
    scar_crop_out.CopyInformation(scar_crop)

    sitk.WriteImage(mri_crop, out_img0)
    sitk.WriteImage(la_crop_out, out_img1)
    sitk.WriteImage(scar_crop_out, out_label)


def make_out_dirs(output_root, dataset_id: int, task_name, clean=True):
    dataset_name = f"Dataset{dataset_id:03d}_{task_name}"
    out_dir = Path(output_root) / dataset_name

    if clean and out_dir.exists():
        shutil.rmtree(out_dir)

    out_train_dir = out_dir / "imagesTr"
    out_labels_dir = out_dir / "labelsTr"
    out_test_dir = out_dir / "imagesTs"
    out_testlabels_dir = out_dir / "labelsTs"

    for d in [out_train_dir, out_labels_dir, out_test_dir, out_testlabels_dir]:
        os.makedirs(d, exist_ok=True)

    return out_dir, out_train_dir, out_labels_dir, out_test_dir, out_testlabels_dir 

def collect_cases(input_root):
    labeled_cases = []
    unlabeled_cases = []

    for folder in sorted(os.listdir(input_root)):
        folder_path = os.path.join(input_root, folder)

        if not os.path.isdir(folder_path):
            continue

        img_path = os.path.join(folder_path, "enhanced.nii.gz")
        la_path = os.path.join(folder_path, "atriumSegImgMO.nii.gz")
        label_path = os.path.join(folder_path, "scarSegImgM.nii.gz")

        if not os.path.exists(img_path):
            print(f"Missing image: {img_path}")
            continue

        id_num = int(folder.split("_")[-1])
        case_id = f"{id_num:04d}"

        if os.path.exists(label_path):
            labeled_cases.append((case_id, img_path, la_path, label_path))
        else:
            unlabeled_cases.append((case_id, img_path))

    print(f"Labeled cases: {len(labeled_cases)}")
    print(f"Unlabeled cases: {len(unlabeled_cases)}")

    return labeled_cases, unlabeled_cases 

def collect_validation_cases(input_root):
    cases = []

    for folder in sorted(os.listdir(input_root)):
        folder_path = os.path.join(input_root, folder)

        if not os.path.isdir(folder_path):
            continue

        img_path = os.path.join(folder_path, "enhanced.nii.gz")

        if os.path.exists(img_path):
            case_id = folder.replace("val_", "").replace("train_", "")
            case_id = f"{int(case_id):04d}"
            cases.append((case_id, img_path))
        else:
            print("Missing enhanced.nii.gz in:", folder_path)

    print(f"Validation cases found: {len(cases)}")
    return cases

def split_cases(cases, val_num=10, seed=42):
    random.seed(seed)
    cases = cases.copy()
    random.shuffle(cases)

    val_cases = cases[:val_num]
    train_cases = cases[val_num:]

    print("Validation cases:")
    for case_id, _, _, _ in val_cases:
        print(case_id)

    print(f"Train: {len(train_cases)}, Val: {len(val_cases)}")
    return train_cases, val_cases

def copy_cases(case_list, img_dir, label_dir):
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(label_dir, exist_ok=True)

    for case_id, img_path, la_path, label_path in case_list:
        new_img_name = f"{case_id}_0000.nii.gz"
        new_la_name = f"{case_id}_0001.nii.gz"
        new_label_name_mid = f"{case_id}_0002.nii.gz"
        new_label_name = f"{case_id}.nii.gz"
        
        label_dir_mid= os.path.join(label_dir, "mid")
        os.makedirs(label_dir_mid, exist_ok=True)
        #shutil.copy(img_path, os.path.join(img_dir, new_img_name))
        #shutil.copy(la_path, os.path.join(img_dir, new_la_name))

        # label: convert 255 -> 1
        seg = nib.load(label_path)
        seg_data = np.asanyarray(seg.dataobj)
        seg_data = (seg_data > 0).astype(np.uint8) # Convert any nonzero label, e.g. 420, to 1
        new_seg = nib.Nifti1Image(seg_data, affine=seg.affine)
        new_seg.set_data_dtype(np.uint8)
        nib.save(new_seg, os.path.join(label_dir_mid, new_label_name_mid))
        label_path_mid = os.path.join(label_dir_mid, new_label_name_mid)

        crop_case(mri_path = img_path, 
                  la_path = la_path, 
                  scar_path = label_path_mid, 
                  out_img0 = os.path.join(img_dir, new_img_name), 
                  out_img1 = os.path.join(img_dir, new_la_name), 
                  out_label = os.path.join(label_dir, new_label_name))

        #



def copy_cases_unlabeled(case_list, img_dir):
    os.makedirs(img_dir, exist_ok=True)

    for case_id, img_path in case_list:
        new_img_name = f"{case_id}_0000.nii.gz"

        shutil.copy(img_path, os.path.join(img_dir, new_img_name))


def prepare_dataset(input_root, output_root, dataset_id, task_name, mode="train", val_num=10, seed=42):

    clean = mode in ["train", "split"]

    out_dir, train_dir, labels_dir, test_dir, testlabels_dir = make_out_dirs(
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

    if mode == "validation":
        val_cases = collect_validation_cases(input_root)
        copy_cases_unlabeled(val_cases, test_dir)
        print("✅ Validation dataset ready.")
        return

    labeled_cases, unlabeled_cases = collect_cases(input_root)

    if mode == "split":
        train_cases, val_cases = split_cases(labeled_cases, val_num, seed)
        copy_cases(train_cases, train_dir, labels_dir)
        copy_cases(val_cases, test_dir, testlabels_dir)
        num_training_cases = len(train_cases)

    elif mode == "train":
        copy_cases(labeled_cases, train_dir, labels_dir)
        num_training_cases = len(labeled_cases)

    generate_dataset_json(
        str(out_dir),
        channel_names={
            0: "MRI",
            1: "LA_mask",
        },
        labels={
            "background": 0,
            "scar": 1,
        },
        file_ending=".nii.gz",
        num_training_cases=num_training_cases,
    )

    print("✅ Data Prepare Done.")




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
