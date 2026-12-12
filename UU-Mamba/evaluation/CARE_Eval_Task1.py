import numpy as np
import nibabel as nb
import os
from collections import OrderedDict
import pandas as pd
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

filenames = sorted([
    x for x in os.listdir(seg_path)
    if x.endswith('.nii.gz') and os.path.exists(join(gt_path, x))
])


seg_metrics = OrderedDict()
seg_metrics['Name'] = []
seg_metrics['scar_gdsc'] = []
seg_metrics['scar_acc'] = []
seg_metrics['scar_sen'] = []




def generalized_dice(pred, gt):

    pred = (pred > 0).astype(np.int32)
    gt = (gt > 0).astype(np.int32)


    classes = [0,1]
    numerator = 0
    denominator = 0

    for c in classes:

        pred_c = (pred == c)
        gt_c = (gt == c)

        gt_sum = gt_c.sum()
        if gt_sum == 0:
            continue

        w = 1.0 / (gt_sum ** 2)

        numerator += 2 * w * np.sum(pred_c & gt_c)
        denominator += w * (pred_c.sum() + gt_c.sum())

    if denominator == 0:
        return np.nan

    return numerator / denominator


for name in tqdm(filenames):
    # load grond truth and segmentation
    gt_nii = nb.load(join(gt_path, name))
    pred_nii = nb.load(join(seg_path, name))

    gt = gt_nii.get_fdata()
    pred = pred_nii.get_fdata()

    gt = (gt > 0).astype(np.uint8)
    pred = (pred > 0).astype(np.uint8)

    if gt.shape != pred.shape:
        print(f"Shape mismatch: {name}, gt={gt.shape}, pred={pred.shape}")
        continue

    gdsc = generalized_dice(pred, gt)

    tp = np.sum((pred==1)&(gt==1))
    tn = np.sum((pred==0)&(gt==0))
    fp = np.sum((pred==1)&(gt==0))
    fn = np.sum((pred==0)&(gt==1))

    acc = (tp+tn)/(tp+tn+fp+fn+ 1e-8)
    sen = tp/(tp+fn+1e-8)

    print("Loading file:", name)
    print("gt shape:", gt.shape)
    print("pred shape:", pred.shape)
    print("gt unique:", np.unique(gt))
    print("pred unique:", np.unique(pred))
    print("G-DSC:", gdsc, "ACC:", acc, "SEN:", sen)

    seg_metrics['Name'].append(name)
    seg_metrics['scar_gdsc'].append(round(float(gdsc), 4))
    seg_metrics['scar_acc'].append(round(float(acc), 4))
    seg_metrics['scar_sen'].append(round(float(sen), 4))
    
dataframe = pd.DataFrame(seg_metrics)

out_csv = join(save_path, 'result_Eval.csv')
dataframe.to_csv(out_csv, index=False)

case_avg = dataframe.mean(axis=0, numeric_only=True)


print(20 * '>')
print(f'Results saved to: {out_csv}')
print(f'Average G-DSC for {basename(seg_path)}:')
print(case_avg[[c for c in case_avg.index if c.endswith("_gdsc")]])
print(f'Average ACC for {basename(seg_path)}:')
print(case_avg[[c for c in case_avg.index if c.endswith("_acc")]])
print(f'Average SEN for {basename(seg_path)}:')
print(case_avg[[c for c in case_avg.index if c.endswith("_sen")]])
print(20 * '<')
