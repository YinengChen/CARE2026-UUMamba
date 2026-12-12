# Progressive Optimization of UU-Mamba for Left Atrial Multi-Structure Segmentation in CT

Our [CARE 2026 paper](https://papers.miccai.org/miccai-2026-sat/paper/CARE_028.pdf) (MICCAI 2026 workshop).

## Background

Atrial fibrillation is the most common heart rhythm disorder. Doctors often treat it with catheter ablation, and planning that procedure needs an accurate 3D model of the **left atrium (LA)** and its connected structures: the **left atrial appendage (LAA)** and the **pulmonary veins (PV)**. Drawing these by hand on cardiac CT is slow and needs an expert, so automatic segmentation is very useful.

Three things make it hard:
- **Class imbalance:** the LA is large, while the LAA and PVs are small.
- **Anatomical variation:** PV branches and LAA shape differ a lot between patients.
- **Few labels:** only part of the data is manually annotated.

This work was developed for **Task 3 (LA multi-structure segmentation in CT)** of the [CARE 2026 Left Atrium Challenge](https://zmic.org.cn/care_2026/) at MICCAI 2026. The training set has 50 labelled and 100 unlabelled contrast-enhanced CT scans.

## Method

![Qualitative results](script/qualitative_segmentation_comparison.png)

We build on [UU-Mamba](https://github.com/tiffany9056/UU-Mamba) and improve it step by step:

1. **Logit-adjusted loss:** the cross-entropy term in UU-Mamba's uncertainty-aware loss is replaced by a logit-adjusted CE, `z_i − τ·log(π_i)`, where `π_i` is the class prior. This helps the small structures.
2. **Post-processing:** connected-component filtering removes isolated false positives. It keeps the largest component for LA and LAA and all large enough components for PV. The size thresholds come from the training labels.
3. **Quality-controlled pseudo-labels:** the model predicts the unlabelled scans. Each prediction is checked for volume, number of components, size ratios and LA connectivity, and labelled **PASS** (used), **REVIEW** (checked by hand) or **FAIL** (discarded).
4. **Fine-tuning:** the model is fine-tuned on the labelled data plus the selected pseudo-labels.

## Results

Internal validation (10 labelled cases, DSC ↑ / HD95 mm ↓):

| Method | LA | LAA | PV | Mean |
|---|---|---|---|---|
| UU-Mamba baseline | 0.926 / 17.02 | 0.904 / 28.63 | 0.810 / 20.82 | 0.880 / 22.16 |
| + Post-processing | 0.951 / 5.10 | 0.917 / 2.66 | 0.833 / 11.84 | 0.900 / 6.52 |
| + Logit-adjusted loss | 0.967 / 2.08 | 0.917 / 2.35 | 0.870 / 11.55 | 0.918 / 5.32 |
| + QC pseudo-label fine-tuning | **0.969** / 2.10 | **0.936 / 1.99** | **0.884 / 8.43** | **0.930 / 4.17** |

Official CARE 2026 validation set: **Global DSC 0.922, Global HD95 15.14**.

## Repository structure

```
script/                 Slurm scripts for the full pipeline (preprocess, train, test, pseudo-labels)
UU-Mamba/uumamba/       modified nnU-Net v2 + UU-Mamba (installed as `nnunetv2`)
  └─ nnunetv2/training/nnUNetTrainer/nnUNetTrainerUMambaEnc_LA.py   trainer with logit-adjusted loss
  └─ nnunetv2/training/loss/logit_adjusted_ce.py                    the loss
UU-Mamba/pseudo/        post-processing, quality control, pseudo-label selection
UU-Mamba/evaluation/    DSC / HD95 evaluation
UU-Mamba/visualize/     figures
care-uumamba.yml        conda environment
```

The repo also contains our code for Task 1 (LA scar, MRI) and Task 2 (LA cavity, MRI). Those tasks are not covered in the paper.

## Getting started

```bash
# 1. Environment (Python 3.10, PyTorch 2.0.1, CUDA 11.8)
conda env create -f care-uumamba.yml
conda activate care-uumamba
cd UU-Mamba/uumamba && pip install -e . && cd ../..
```

2. **Data and paths:** download the CARE 2026 data from the [challenge site](https://zmic.org.cn/care_2026/), then set:

```bash
export CONDA_ROOT=$HOME/miniconda3          # your conda install
export DATA_ROOT=/path/to/Datasets          # folder with the downloaded CARE 2026 data
export UUMAMBA_DATA=/path/to/nnunet_data    # nnUNet_raw / _preprocessed / _results (default: UU-Mamba/train40)
```

3. **Run the pipeline:** the commands for each step are in `script/`. Submit them from inside `script/` (e.g. `cd script && sbatch 03_Train.sh`). The main steps are:

```bash
# convert + preprocess + class priors
python UU-Mamba/uumamba/nnunetv2/dataset_conversion/Dataset000_CARE.py -i <train_data> -o <nnUNet_raw> --dataset_id 000 --task_name CARE
nnUNetv2_plan_and_preprocess -d 000 --verify_dataset_integrity
python UU-Mamba/uumamba/nnunetv2/dataset_conversion/compute_base_probs.py --label_dir <labelsTr> --num_class 4 --output_json <nnUNet_raw>/Dataset000_CARE/class_stats.json

# train with the logit-adjusted loss
nnUNetv2_train 000 3d_fullres all -tr nnUNetTrainerUMambaEnc_LA

# pseudo-labels: predict → post-process → QC → select  (see script/run.sh)
# then fine-tune on labelled + selected pseudo-labels
nnUNetv2_train 305 3d_fullres all -tr nnUNetTrainerUMambaEnc_LA -pretrained_weights <checkpoint_best.pth>

# inference + post-processing + evaluation
nnUNetv2_predict -i <images> -o <pred> -d 305 -c 3d_fullres -f all -tr nnUNetTrainerUMambaEnc_LA -chk checkpoint_best.pth
python UU-Mamba/pseudo/post_process_v4.py --input_dir <pred> --output_dir <pred_pp> --config UU-Mamba/pseudo/postprocessing_thresholds.json
python UU-Mamba/evaluation/CARE_Eval.py --gt_path <labels> --seg_path <pred_pp> --save_path <out>
```

**Docker:** `docker pull yinengchen/care2026_task3:latest`

## Citation

```bibtex
@inproceedings{chen2026progressive,
  title     = {Progressive Optimization of UU-Mamba for Left Atrial Multi-Structure Segmentation in CT},
  author    = {Chen, Yineng and Gui, Liangqiao and Liu, Shucheng and Hu, Mingcheng and Huang, Peng and
               Guo, Hui and Hu, Shu and Li, Tengfei and Lin, Shao and Zhu, Hongtu and Wang, Xin},
  booktitle = {CARE 2026 Challenge, MICCAI 2026},
  year      = {2026},
  url       = {https://papers.miccai.org/miccai-2026-sat/paper/CARE_028.pdf}
}
```

## Acknowledgements

We thank the CARE 2026 organizers for the data. This code is built on [UU-Mamba](https://github.com/tiffany9056/UU-Mamba), [U-Mamba](https://github.com/bowang-lab/U-Mamba) and [nnU-Net](https://github.com/MIC-DKFZ/nnUNet). The modified nnU-Net code keeps its Apache-2.0 license (`UU-Mamba/uumamba/LICENSE`).
