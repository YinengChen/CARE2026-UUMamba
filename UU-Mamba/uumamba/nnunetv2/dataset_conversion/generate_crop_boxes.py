import os
import json
import numpy as np
import SimpleITK as sitk
import argparse


def get_bbox_from_mask(mask, margin=(20, 40, 40)):
    """
    mask and margin order: z, y, x
    """
    coords = np.argwhere(mask > 0)

    if coords.shape[0] == 0:
        raise ValueError("Empty predicted LA mask")

    zmin, ymin, xmin = coords.min(axis=0)
    zmax, ymax, xmax = coords.max(axis=0) + 1

    mz, my, mx = margin
    zdim, ydim, xdim = mask.shape

    zmin = max(0, int(zmin - mz))
    ymin = max(0, int(ymin - my))
    xmin = max(0, int(xmin - mx))

    zmax = min(zdim, int(zmax + mz))
    ymax = min(ydim, int(ymax + my))
    xmax = min(xdim, int(xmax + mx))

    return zmin, zmax, ymin, ymax, xmin, xmax


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_la_dir", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--margin_z", type=int, default=20)
    parser.add_argument("--margin_y", type=int, default=40)
    parser.add_argument("--margin_x", type=int, default=40)
    args = parser.parse_args()

    crop_boxes = {}

    pred_files = sorted([
        f for f in os.listdir(args.pred_la_dir)
        if f.endswith(".nii.gz")
    ])

    for filename in pred_files:
        case_id = filename.replace(".nii.gz", "")
        pred_path = os.path.join(args.pred_la_dir, filename)

        pred_img = sitk.ReadImage(pred_path)
        pred_arr = sitk.GetArrayFromImage(pred_img) > 0

        bbox = get_bbox_from_mask(
            pred_arr,
            margin=(args.margin_z, args.margin_y, args.margin_x)
        )

        zmin, zmax, ymin, ymax, xmin, xmax = bbox

        crop_boxes[case_id] = {
            "zmin": int(zmin),
            "zmax": int(zmax),
            "ymin": int(ymin),
            "ymax": int(ymax),
            "xmin": int(xmin),
            "xmax": int(xmax),
        }

        expected_shape = (
            zmax - zmin,
            ymax - ymin,
            xmax - xmin,
        )

        print(
            f"{case_id}: bbox={bbox}, "
            f"expected crop shape={expected_shape}"
        )

    with open(args.output_json, "w") as f:
        json.dump(crop_boxes, f, indent=4)

    print(f"Saved crop boxes to: {args.output_json}")


if __name__ == "__main__":
    main()