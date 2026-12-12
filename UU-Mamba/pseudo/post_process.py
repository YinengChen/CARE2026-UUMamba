import os
import numpy as np
import SimpleITK as sitk
from scipy import ndimage


def keep_largest_components(mask, num_keep=1, min_size=0):
    """
    mask: binary numpy array
    num_keep: number of largest connected components to keep
    min_size: remove components smaller than this
    """
    labeled, n = ndimage.label(mask)

    if n == 0:
        return mask.astype(bool)

    sizes = ndimage.sum(mask, labeled, index=np.arange(1, n + 1))
    sizes = np.asarray(sizes)

    keep_labels = np.argsort(sizes)[::-1][:num_keep] + 1

    if min_size > 0:
        keep_labels = [
            lab for lab in keep_labels
            if sizes[lab - 1] >= min_size
        ]

    cleaned = np.isin(labeled, keep_labels)
    return cleaned


def remove_small_components(mask, min_size=50):
    """
    Keep all connected components larger than min_size.
    """
    labeled, n = ndimage.label(mask)

    if n == 0:
        return mask.astype(bool)

    sizes = ndimage.sum(mask, labeled, index=np.arange(1, n + 1))
    sizes = np.asarray(sizes)

    keep_labels = np.where(sizes >= min_size)[0] + 1
    cleaned = np.isin(labeled, keep_labels)

    return cleaned




def connected_component_stats(binary_mask):
    """
    Returns:
        n_comp: number of connected components
        largest_ratio: largest component volume / total volume
        smallest_ratio: smallest component volume / total volume
    """

    struct = np.ones((3, 3, 3), dtype=np.int8)

    labeled, n_comp = label(binary_mask, structure=struct)

    if n_comp == 0:
        return 0, 0.0, 0.0

    counts = np.bincount(labeled.ravel())
    counts = counts[1:]  # remove background

    largest = counts.max()
    smallest = counts.min()
    total = binary_mask.sum()

    return (
        int(n_comp),
        float(largest / total),
        float(smallest / total),
    )

def postprocess_seg(seg):
    """
    seg labels:
    0 = background
    1 = LA
    2 = LAA
    3 = PV
    """

    out = np.zeros_like(seg, dtype=np.uint8)

    # LA: usually one main component
    la = seg == 1
    la_clean = keep_largest_components(la, num_keep=1, min_size=1000)
    out[la_clean] = 1

    # LAA: usually one component, but can be small
    laa = seg == 2
    laa_clean = keep_largest_components(laa, num_keep=1, min_size=50)
    out[laa_clean] = 2

    # PV: can have multiple branches/components
    # Do NOT keep only largest one.
    pv = seg == 3
    pv_clean = remove_small_components(pv, min_size=100)
    out[pv_clean] = 3

    return out


def postprocess_folder(pred_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    files = sorted([
        f for f in os.listdir(pred_dir)
        if f.endswith(".nii.gz")
    ])

    print(f"Found {len(files)} prediction files.")

    for f in files:
        in_path = os.path.join(pred_dir, f)
        out_path = os.path.join(out_dir, f)

        img = sitk.ReadImage(in_path)
        seg = sitk.GetArrayFromImage(img)

        seg_pp = postprocess_seg(seg)

        out_img = sitk.GetImageFromArray(seg_pp)
        out_img.CopyInformation(img)

        sitk.WriteImage(out_img, out_path)

        print(f"Saved: {out_path}")


# Example usage
pred_dir = "/path/to/nnunet_predictions"
out_dir = "/path/to/postprocessed_predictions"

postprocess_folder(pred_dir, out_dir)