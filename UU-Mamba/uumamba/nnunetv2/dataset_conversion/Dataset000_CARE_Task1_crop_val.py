import os
import numpy as np
import SimpleITK as sitk
from pathlib import Path
import argparse


def get_bbox_from_mask(mask, margin=(20, 40, 40)):
    # mask is z, y, x
    coords = np.argwhere(mask > 0)

    if coords.shape[0] == 0:
        raise ValueError("Empty predicted LA mask")

    zmin, ymin, xmin = coords.min(axis=0)
    zmax, ymax, xmax = coords.max(axis=0) + 1

    mz, my, mx = margin
    zdim, ydim, xdim = mask.shape

    zmin = max(0, zmin - mz)
    ymin = max(0, ymin - my)
    xmin = max(0, xmin - mx)

    zmax = min(zdim, zmax + mz)
    ymax = min(ydim, ymax + my)
    xmax = min(xdim, xmax + mx)

    return zmin, zmax, ymin, ymax, xmin, xmax


def crop_img(img, bbox):
    zmin, zmax, ymin, ymax, xmin, xmax = bbox

    index = [int(xmin), int(ymin), int(zmin)]
    size = [
        int(xmax - xmin),
        int(ymax - ymin),
        int(zmax - zmin),
    ]

    return sitk.RegionOfInterest(img, size=size, index=index)


def crop_one_case(case_id, full_data_root, pred_la_dir, out_imagesTs, out_labelsTs):
    # full raw data case folder
    case_folder = os.path.join(full_data_root, f"val_{int(case_id)}")

    mri_path = os.path.join(case_folder, "enhanced.nii.gz")
    #scar_path = os.path.join(case_folder, "scarSegImgM.nii.gz")
    pred_la_path = os.path.join(pred_la_dir, f"{case_id}.nii.gz")

    if not os.path.exists(mri_path):
        raise FileNotFoundError(mri_path)
    #if not os.path.exists(scar_path):
    #    raise FileNotFoundError(scar_path)
    if not os.path.exists(pred_la_path):
        raise FileNotFoundError(pred_la_path)

    mri = sitk.ReadImage(mri_path)
    #scar = sitk.ReadImage(scar_path)
    pred_la = sitk.ReadImage(pred_la_path)

    pred_la_arr = sitk.GetArrayFromImage(pred_la)
    pred_la_arr = pred_la_arr > 0

    bbox = get_bbox_from_mask(pred_la_arr, margin=(20, 40, 40))

    mri_crop = crop_img(mri, bbox)
    la_crop = crop_img(pred_la, bbox)
    #scar_crop = crop_img(scar, bbox)

    # convert predicted LA and scar label to 0/1 uint8
    la_arr = (sitk.GetArrayFromImage(la_crop) > 0).astype(np.uint8)
    #scar_arr = (sitk.GetArrayFromImage(scar_crop) > 0).astype(np.uint8)

    la_out = sitk.GetImageFromArray(la_arr)
    la_out.CopyInformation(la_crop)

    #scar_out = sitk.GetImageFromArray(scar_arr)
    #scar_out.CopyInformation(scar_crop)

    sitk.WriteImage(mri_crop, os.path.join(out_imagesTs, f"{case_id}_0000.nii.gz"))
    sitk.WriteImage(la_out, os.path.join(out_imagesTs, f"{case_id}_0001.nii.gz"))
    #sitk.WriteImage(scar_out, os.path.join(out_labelsTs, f"{case_id}.nii.gz"))

    print(f"Saved case {case_id}, bbox={bbox}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full_data_root", required=True)
    parser.add_argument("--pred_la_dir", required=True)
    parser.add_argument("--out_root", required=True)
    args = parser.parse_args()

    out_imagesTs = os.path.join(args.out_root, "imagesTs")
    out_labelsTs = os.path.join(args.out_root, "labelsTs")

    os.makedirs(out_imagesTs, exist_ok=True)
    os.makedirs(out_labelsTs, exist_ok=True)

    pred_files = sorted([
        f for f in os.listdir(args.pred_la_dir)
        if f.endswith(".nii.gz")
    ])

    for f in pred_files:
        case_id = f.replace(".nii.gz", "")
        crop_one_case(
            case_id=case_id,
            full_data_root=args.full_data_root,
            pred_la_dir=args.pred_la_dir,
            out_imagesTs=out_imagesTs,
            out_labelsTs=out_labelsTs
        )


if __name__ == "__main__":
    main()