import os
import json
import numpy as np
import SimpleITK as sitk
import argparse


def restore_one_case(case_id, crop_pred_path, original_mri_path, bbox, out_path):
    # cropped scar prediction
    pred_crop_img = sitk.ReadImage(crop_pred_path)
    pred_crop = sitk.GetArrayFromImage(pred_crop_img)
    pred_crop = (pred_crop > 0).astype(np.uint8)

    # original MRI for shape + spacing/origin/direction
    orig_img = sitk.ReadImage(original_mri_path)
    orig_arr = sitk.GetArrayFromImage(orig_img)
    full_pred = np.zeros(orig_arr.shape, dtype=np.uint8)  # z, y, x

    zmin, zmax = bbox["zmin"], bbox["zmax"]
    ymin, ymax = bbox["ymin"], bbox["ymax"]
    xmin, xmax = bbox["xmin"], bbox["xmax"]

    full_pred[zmin:zmax, ymin:ymax, xmin:xmax] = pred_crop

    out_img = sitk.GetImageFromArray(full_pred)
    out_img.CopyInformation(orig_img)
    sitk.WriteImage(out_img, out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--crop_pred_dir", required=True)
    parser.add_argument("--original_val_root", required=True)
    parser.add_argument("--crop_json", required=True)
    parser.add_argument("--out_root", required=True)
    args = parser.parse_args()

    with open(args.crop_json, "r") as f:
        crop_boxes = json.load(f)

    os.makedirs(args.out_root, exist_ok=True)

    pred_files = sorted([
        f for f in os.listdir(args.crop_pred_dir)
        if f.endswith(".nii.gz")
    ])

    for f in pred_files:
        case_id = f.replace(".nii.gz", "")  # e.g. 01 or 0001

        # adjust depending on your validation folder naming
        case_num = int(case_id) # r.g. 1 -> 1, 01 -> 1, 001 -> 1, 0001 -> 1
        val_case_folder = f"val_{case_num}"
        pred_case_folder = f"test_{case_num:02d}"

        original_mri_path = os.path.join(
            args.original_val_root,
            val_case_folder,
            "enhanced.nii.gz"
        )

        crop_pred_path = os.path.join(args.crop_pred_dir, f)

        out_case_dir = os.path.join(args.out_root, "task1", pred_case_folder)
        os.makedirs(out_case_dir, exist_ok=True)

        out_name = f"{case_num:02d}_pred.nii.gz"
        out_path = os.path.join(out_case_dir, out_name)

        restore_one_case(
            case_id=case_id,
            crop_pred_path=crop_pred_path,
            original_mri_path=original_mri_path,
            bbox=crop_boxes[case_id],
            out_path=out_path,
        )

        print("Saved:", out_path)


if __name__ == "__main__":
    main()