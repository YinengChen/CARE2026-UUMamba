import os
import numpy as np
import SimpleITK as sitk
import nibabel as nib
from scipy import ndimage
import argparse


parser = argparse.ArgumentParser()
parser.add_argument('--pred_dir', type = str, required = True,
                    help = 'path to the folder containing nnUNet predicted segmentations (nii.gz files)')
parser.add_argument('--out_dir', type = str, required = True,
                    help = 'path to the output folder for post-processed segmentations')
parser.add_argument( '--add_pred_suffix', action='store_true', help='Rename output to *_pred.nii.gz')
parser.add_argument('--split_into_case_folders',action='store_true',help='Create val_xxxx folders for each case')
args = parser.parse_args()

pred_dir = args.pred_dir
out_dir = args.out_dir

print(f"Post-processing predictions in: {pred_dir}")
print(f"Saving post-processed predictions to: {out_dir}")

def print_component_info(mask):
    labeled, n = ndimage.label(mask)
    print(f"Number of components: {n}")

    for lab in range(1, n + 1):
        comp = labeled == lab
        volume = comp.sum()
        coords = np.argwhere(comp)
        centroid = coords.mean(axis=0)

        print(
            f"Component {lab}: volume={volume}, "
            f"centroid zyx={centroid}"
        )

def keep_best_component(mask, min_size=1000, center_weight=0.5):
    """
    Keep the connected component that is large and close to image center.
    This avoids keeping a huge false-positive component far away.
    """
    labeled, n = ndimage.label(mask)

    if n == 0:
        return mask.astype(bool)

    shape = np.array(mask.shape)
    image_center = shape / 2.0

    best_score = -np.inf
    best_label = None

    for lab in range(1, n + 1):
        comp = labeled == lab
        volume = comp.sum()

        if volume < min_size:
            continue

        coords = np.argwhere(comp)
        centroid = coords.mean(axis=0)

        dist_to_center = np.linalg.norm(centroid - image_center)

        # large component is good, far-from-center is penalized
        score = np.log(volume + 1) - center_weight * np.log(dist_to_center + 1)

        if score > best_score:
            best_score = score
            best_label = lab

    if best_label is None:
        return np.zeros_like(mask, dtype=bool)

    return labeled == best_label

def break_bridge(mask, iterations=2):
    """
    Break thin connections between objects.

    Parameters
    ----------
    mask : bool array
        Binary mask.
    iterations : int
        Number of erosion/dilation iterations.

    Returns
    -------
    clean : bool array
    """

    eroded = ndimage.binary_erosion(mask, iterations=iterations)

    labeled, n = ndimage.label(eroded)

    if n == 0:
        return mask

    sizes = ndimage.sum(
        eroded,
        labeled,
        index=np.arange(1, n + 1)
    )

    keep = np.argmax(sizes) + 1

    clean = labeled == keep

    clean = ndimage.binary_dilation(
        clean,
        iterations=iterations
    )

    clean = clean & mask

    return clean

def postprocess_seg(seg):
    """
    seg labels:
    0 = background
    1 = LA
    """
    la = seg == 1

    # use location-aware component selection instead of largest component
    la_clean = keep_best_component(
        la,
        min_size=1000,
        center_weight=0.5
    )

    out = np.zeros_like(seg, dtype=np.uint8)
    out[la_clean] = 1

    return out

def postprocess_folder(
    pred_dir,
    out_dir,
    add_pred_suffix=False,
    split_into_case_folders=False
):

    os.makedirs(out_dir, exist_ok=True)

    files = sorted([
        f for f in os.listdir(pred_dir)
        if f.endswith(".nii.gz")
    ])

    print(f"Found {len(files)} prediction files.")

    for f in files:

        in_path = os.path.join(pred_dir, f)

        # case id
        case_id = f.replace(".nii.gz", "")

        # output filename
        if add_pred_suffix:
            out_name = f"{case_id}_pred.nii.gz"
        else:
            out_name = f

        # create val_xxxx folder
        if split_into_case_folders:
            case_folder = os.path.join(out_dir, f"val_{case_id}")
            os.makedirs(case_folder, exist_ok=True)
            out_path = os.path.join(case_folder, out_name)
        else:
            out_path = os.path.join(out_dir, out_name)

        img = sitk.ReadImage(in_path)
        seg = sitk.GetArrayFromImage(img)

        seg_pp = postprocess_seg(seg)

        out_img = sitk.GetImageFromArray(seg_pp)
        out_img.CopyInformation(img)

        sitk.WriteImage(out_img, out_path)

        

        print(f"Saved: {out_path}")

postprocess_folder(pred_dir, out_dir, add_pred_suffix=args.add_pred_suffix,split_into_case_folders=args.split_into_case_folders)

