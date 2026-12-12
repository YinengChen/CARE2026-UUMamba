import numpy as np
import nibabel as nb
import os
from collections import OrderedDict
import pandas as pd
from SurfaceDice import compute_surface_distances, compute_dice_coefficient, compute_robust_hausdorff
from tqdm import tqdm
import argparse

join = os.path.join
basename = os.path.basename

parser = argparse.ArgumentParser()
parser.add_argument('--gt_path', type = str, required = True,
                    help = 'testing ground truth data path')
parser.add_argument('--seg_path', type = str, required = True,
                    help = 'The output segmentation testing data path')
parser.add_argument('--save_path', type = str, required = True,
                    help = 'Result csv file output folder.')
args = parser.parse_args()

gt_path = args.gt_path
seg_path = args.seg_path
save_path = args.save_path

os.makedirs(save_path, exist_ok=True)

filenames = os.listdir(seg_path)
filenames = [x for x in filenames if x.endswith('.nii.gz')]
filenames = [x for x in filenames if os.path.exists(join(seg_path, x))]
filenames.sort()

seg_metrics = OrderedDict()
seg_metrics['Name'] = list()

label_dict = OrderedDict({'LA': 1, 'LAA': 2, 'PV': 3})

seg_metrics = OrderedDict()
seg_metrics['Name'] = []

for organ in label_dict.keys():
    seg_metrics[f'{organ}_DSC'] = []
    seg_metrics[f'{organ}_HD95'] = []


for name in tqdm(filenames):
    seg_metrics['Name'].append(name)

    # load grond truth and segmentation
    gt_nii = nb.load(join(gt_path, name))
    seg_nii = nb.load(join(seg_path, name))

    spacing_mm = gt_nii.header.get_zooms()[:3]

    gt_data = np.uint8(gt_nii.get_fdata())
    seg_data = np.uint8(seg_nii.get_fdata())

    print("Loading file:", name)
    print("spacing:", spacing_mm)
    print("gt shape:", gt_data.shape)
    print("seg shape:", seg_data.shape)
    print("gt unique:", np.unique(gt_data))
    print("seg unique:", np.unique(seg_data))

    assert gt_data.shape == seg_data.shape, f"Shape mismatch: {name}"
    
    for organ, label in label_dict.items():
        organ_gt = gt_data == label
        organ_seg = seg_data == label

        gt_empty = np.sum(organ_gt) == 0
        seg_empty = np.sum(organ_seg) == 0

        if gt_empty and seg_empty:
            dsc = 1.0
            hd95 = 0.0
        elif gt_empty or seg_empty:
            dsc = 0.0
            hd95 = np.inf
        else:
            dsc = compute_dice_coefficient(organ_gt, organ_seg)
            surface_distances = compute_surface_distances(organ_gt, organ_seg, spacing_mm)
            hd95 = compute_robust_hausdorff(surface_distances, 95)
        
        seg_metrics[f'{organ}_DSC'].append(round(float(dsc), 4))
        seg_metrics[f'{organ}_HD95'].append(round(float(hd95), 4) if np.isfinite(hd95) else np.inf)

dataframe = pd.DataFrame(seg_metrics)
out_csv = join(save_path, 'result_DSC_HD95.csv')
dataframe.to_csv(out_csv, index=False)

case_avg = dataframe.mean(axis=0, numeric_only=True)


print(20 * '>')
print(f'Results saved to: {out_csv}')
print(f'Average DSC for {basename(seg_path)}:')
print(case_avg[[c for c in case_avg.index if c.endswith("_DSC")]])
print(f'Average HD95 for {basename(seg_path)}:')
print(case_avg[[c for c in case_avg.index if c.endswith("_HD95")]])
print(20 * '<')
