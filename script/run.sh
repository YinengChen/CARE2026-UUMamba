#!/bin/bash

#SBATCH --job-name=check_labels
#SBATCH --partition=dgx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --propagate=NONE
#SBATCH --output=test_job_%j.out
#SBATCH --error=test_job_%j.err

#--partition=dgx
# --gres=gpu:1
# --cpus-per-task=8
# --mem=64G
# --time=24:00:00

# load conda environment
echo "Activating conda environment..."
source "${CONDA_ROOT:?Please set CONDA_ROOT to your conda install, e.g. export CONDA_ROOT=$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate care-uumamba

# Output the current node
echo "Running on $(hostname)"

# check CUDA
which pythonc
hostname
which nvidia-smi
nvidia-smi
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
##############################################################################
# Repo root: set PROJECT_ROOT, or submit this script from inside the script/ folder
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SLURM_SUBMIT_DIR:-$(pwd)}/.." && pwd)}"
# Folder that holds the downloaded CARE 2026 datasets
DATA_ROOT="${DATA_ROOT:-/path/to/Datasets}"
echo "Current dir: $(pwd)"
echo "Project root: $PROJECT_ROOT"

# Step 1: Set up environment variables
# Already set up path in UU-Mamba/umamba/nnunetv2/paths.py 
echo "Printing paths from paths.py..."
python -c "
from nnunetv2.paths import nnUNet_raw, nnUNet_preprocessed, nnUNet_results
print('nnUNet_raw:', nnUNet_raw)
print('nnUNet_preprocessed:', nnUNet_preprocessed)
print('nnUNet_results:', nnUNet_results)
"


###########################################################################
##    Scar task Step 1: LA cavity segmentation (MRI):                   ##
###########################################################################
#echo "Running dataset conversion..."
#python $PROJECT_ROOT/UU-Mamba/uumamba/nnunetv2/dataset_conversion/Dataset000_CARE_Task2.py \
#    -i "$DATA_ROOT/MICCAI/CARE-LeftAtrium 2026 training dataset/dataset/LA scar quantification（MRI）/train_data" \
#    -o "$PROJECT_ROOT/UU-Mamba/data/nnUNet_raw" \
#    -d 010 \
#    --task_name "CARE_Task1_LA"  \
#    --no_split

#echo "Running nnUNetv2_plan_and_preprocess..."
#nnUNetv2_plan_and_preprocess -d 010 --verify_dataset_integrity

#echo "calculating base probabilities..."
#python $PROJECT_ROOT/UU-Mamba/uumamba/nnunetv2/dataset_conversion/compute_base_probs.py \
#    --label_dir "$PROJECT_ROOT/UU-Mamba/data/nnUNet_raw/Dataset010_CARE_Task1_LA/labelsTr" \
#    --num_class 2 \
#    --output_json "$PROJECT_ROOT/UU-Mamba/data/nnUNet_raw/Dataset010_CARE_Task1_LA/class_stats.json"


# Trian LA cavity segmentation model (MRI)
#nnUNetv2_train 010 3d_fullres all -tr nnUNetTrainerUMambaEnc_LA

###########################################################################
##    Scar task Step 2: Scar segmentation Training ((cropped)):       ##
###########################################################################

# Preprocess dataset to create a cropped dataset for scar segmentation training 
#python $PROJECT_ROOT/UU-Mamba/uumamba/nnunetv2/dataset_conversion/Dataset000_CARE_Task1_crop.py \
#    --mode "train" \
#    --train_root "$DATA_ROOT/MICCAI/CARE-LeftAtrium 2026 training dataset/dataset/LA scar quantification（MRI）/train_data" \
#    -o "$PROJECT_ROOT/UU-Mamba/data/nnUNet_raw" \
#    -d 011 \
#    --task_name "CARE_Task1_crop"  \

#nnUNetv2_plan_and_preprocess -d 011 --verify_dataset_integrity

#echo "calculating base probabilities..."
#python $PROJECT_ROOT/UU-Mamba/uumamba/nnunetv2/dataset_conversion/compute_base_probs.py \
#    --label_dir "$PROJECT_ROOT/UU-Mamba/data/nnUNet_raw/Dataset011_CARE_Task1_crop/labelsTr" \
#    --num_class 2 \
#    --output_json "$PROJECT_ROOT/UU-Mamba/data/nnUNet_raw/Dataset011_CARE_Task1_crop/class_stats.json"

# Trian scar segmentation model (MRI)
#nnUNetv2_train 011 3d_fullres all -tr nnUNetTrainerUMambaEnc_LA

###########################################################################
##                         Prediction                                     ##
###########################################################################

### Spet 1:  Predict LA: validation data Full image ##########################
#echo "Running dataset conversion..."
#python $PROJECT_ROOT/UU-Mamba/uumamba/nnunetv2/dataset_conversion/Dataset000_CARE_Task1.py \
#    --mode validation \
#    --val_root "$DATA_ROOT/CARE2026-LA Val-data/task1/val_data" \
#    -o "$PROJECT_ROOT/UU-Mamba/data/nnUNet_raw" \
#    -d 010 \
#    --task_name "CARE_Task1_LA"

# Predict LA cavity on validation data (full images) using the trained LA cavity segmentation model
#nnUNetv2_predict \
#    -i $PROJECT_ROOT/UU-Mamba/data/nnUNet_raw/Dataset010_CARE_Task1_LA/imagesTs\
#    -o $PROJECT_ROOT/UU-Mamba/data/nnUNet_results/Dataset010_CARE_Task1_LA/predLA \
#    -d 010 -c 3d_fullres -f all  \
#    -tr nnUNetTrainerUMambaEnc_LA \
#    --disable_tta \
#    -chk checkpoint_best.pth 

#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process_Task2.py \
#  --pred_dir $PROJECT_ROOT/UU-Mamba/data/nnUNet_results/Dataset010_CARE_Task1_LA/predLA  \
#  --out_dir $PROJECT_ROOT/UU-Mamba/data/nnUNet_results/Dataset010_CARE_Task1_LA/predLA_postp \


## Step 2: Preprocess validation data Cropped images ##########################
# LA from full image prediction  + crop the validation data for scar segmentation prediction

# Prepare Data: PredLA + MRI crop for Task1
#python $PROJECT_ROOT/UU-Mamba/uumamba/nnunetv2/dataset_conversion/Dataset000_CARE_Task1_crop_val.py \
#  --full_data_root "$DATA_ROOT/CARE2026-LA Val-data/task1/val_data" \
#  --pred_la_dir "$PROJECT_ROOT/UU-Mamba/data/nnUNet_results/Dataset010_CARE_Task1_LA/predLA_postp" \
#  --out_root "$PROJECT_ROOT/UU-Mamba/data/nnUNet_raw/Dataset011_CARE_Task1_crop"

#python $PROJECT_ROOT/UU-Mamba/uumamba/nnunetv2/dataset_conversion/generate_crop_boxes.py \
#  --pred_la_dir "$PROJECT_ROOT/UU-Mamba/data/nnUNet_results/Dataset010_CARE_Task1_LA/predLA_postp" \
#  --output_json "$PROJECT_ROOT/UU-Mamba/data/nnUNet_raw/Dataset011_CARE_Task1_crop/crop_boxes.json" \
#  --margin_z 20 \
#  --margin_y 40 \
#  --margin_x 40

# Predict Scart, cropped
#nnUNetv2_predict \
#  -i $PROJECT_ROOT/UU-Mamba/data/nnUNet_raw/Dataset011_CARE_Task1_crop/imagesTs \
#  -o $PROJECT_ROOT/UU-Mamba/data/nnUNet_results/Dataset011_CARE_Task1_crop/pred_scar_predLA \
#  -d 011 \
#  -c 3d_fullres \
#  -tr nnUNetTrainerUMambaEnc_LA \
#  -f all \
#  -chk checkpoint_best.pth

#python $PROJECT_ROOT/UU-Mamba/pseudo/restore_crop_full_task1.py \
#  --crop_pred_dir $PROJECT_ROOT/UU-Mamba/data/nnUNet_results/Dataset011_CARE_Task1_crop/pred_scar_predLA \
#  --original_val_root "$DATA_ROOT/CARE2026-LA Val-data/task1/val_data" \
#  --crop_json "$PROJECT_ROOT/UU-Mamba/data/nnUNet_raw/Dataset011_CARE_Task1_crop/crop_boxes.json" \
#  --out_root "$PROJECT_ROOT/UU-Mamba/data/nnUNet_results/Dataset011_CARE_Task1_crop/submission"


###########################################################################
##    Predict Task 3                   ##
###########################################################################

#echo "Running dataset conversion..."
#python $PROJECT_ROOT/UU-Mamba/uumamba/nnunetv2/dataset_conversion/Dataset000_CARE.py \
#    --mode validation \
#    --val_root "$DATA_ROOT/CARE2026-LA Val-data/task3/val_data" \
#    -o "$PROJECT_ROOT/UU-Mamba/data/nnUNet_raw" \
#    --dataset_id 000 \
#    --task_name "CARE" 


# Inference on unlabled cases
#nnUNetv2_predict \
# -i $PROJECT_ROOT/UU-Mamba/data/nnUNet_raw/Dataset000_CARE/imagesVal \
# -o $PROJECT_ROOT/UU-Mamba/data/nnUNet_results/Dataset000_CARE/results_val\
# -d 000 -c 3d_fullres -f all \
# -tr nnUNetTrainerUMambaEnc_LA \
# --disable_tta \
# -chk checkpoint_best.pth


#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process.py \
#  --pred_dir $PROJECT_ROOT/UU-Mamba/data/nnUNet_results/Dataset000_CARE/results_val \
#  --out_dir $PROJECT_ROOT/UU-Mamba/data/nnUNet_results/Dataset000_CARE/results_val_postp \
#  --add_pred_suffix \
#  --split_into_case_folders 



#####==================================================
## the 10 labeled set （Raw prediction）
#nnUNetv2_predict \
#-i $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset003_CARE_Pseudo_newloss/imagesTs/labeled \
#-o $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_labeled/niigz \
#-d 003 -c 3d_fullres -f all \
#-tr nnUNetTrainerUMambaEnc_LA \
#--disable_tta \
#-chk checkpoint_best.pth

# ground_truth Summary：
#python $PROJECT_ROOT/UU-Mamba/pseudo/QC_segmentation.py \
#    --input_dir   "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset003_CARE_Pseudo_newloss/labelsTs" \
#    --source_type ground_truth \
#    --output_csv "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset003_CARE_Pseudo_newloss/labelsTs/ground_truth_qc_metrics.csv" \
#    --summary_csv "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset003_CARE_Pseudo_newloss/labelsTs/ground_truth_qc_summary.csv"


# create qc thresholds based on the ground_truth
#python $PROJECT_ROOT/UU-Mamba/pseudo/generate_qc_thresholds.py \
#    --summary_csv "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset003_CARE_Pseudo_newloss/labelsTs/ground_truth_qc_summary.csv" \
#    --postprocessing_json "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/postprocessing_thresholds.json" \
#    --qc_json             "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/qc_thresholds.json"


# =============== labeled predictions =========================
# Raw QC of 
#python $PROJECT_ROOT/UU-Mamba/pseudo/QC_segmentation.py \
#    --input_dir   "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_labeled/niigz" \
#    --source_type raw_prediction \
#    --output_csv  "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_labeled/raw_prediction_qc_metrics.csv" \
#    --summary_csv "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_labeled/raw_prediction_qc_summary.csv"

# postprocess
#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process.py \
#    --input_dir  "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_labeled/niigz" \
#    --output_dir "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_labeled/postprocessed" \
#    --config "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/postprocessing_thresholds.json"


#python $PROJECT_ROOT/UU-Mamba/pseudo/QC_segmentation.py \
#    --input_dir   "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_labeled/postprocessed" \
#    --source_type  postprocessed_prediction \
#    --output_csv  "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_labeled/postprocessed_qc_metrics.csv" \
#    --summary_csv "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_labeled/postprocessed_qc_summary.csv"

# =============== Unlabeled predictions =========================
# Raw QC of 
#python $PROJECT_ROOT/UU-Mamba/pseudo/QC_segmentation.py \
#    --input_dir   "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_unlabeled/niigz" \
#    --source_type raw_prediction \
#    --output_csv  "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_unlabeled/raw_prediction_qc_metrics.csv" \
#    --summary_csv "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_unlabeled/raw_prediction_qc_summary.csv"

# postprocess
##python $PROJECT_ROOT/UU-Mamba/pseudo/post_process.py \
#    --input_dir  "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_unlabeled/niigz" \
#    --output_dir "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_unlabeled/postprocessed" \
#    --config "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/postprocessing_thresholds.json"

# postprocess QC
#python $PROJECT_ROOT/UU-Mamba/pseudo/QC_segmentation.py \
#    --input_dir   "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_unlabeled/postprocessed" \
#    --source_type  postprocessed_prediction \
#    --output_csv  "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_unlabeled/postprocessed_qc_metrics.csv" \
#    --summary_csv "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_unlabeled/postprocessed_qc_summary.csv"


# Compare the raw and postprocessed QC metrics
#python $PROJECT_ROOT/UU-Mamba/pseudo/QC_segmentation.py \
#    --postprocessed_dir   "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_unlabeled/postprocessed" \
#    --raw_dir             "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_unlabeled/niigz" \
#    --comparison_csv  "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_unlabeled/raw_vs_postprocessed_qc.csv"

#python $PROJECT_ROOT/UU-Mamba/pseudo/QC_segmentation.py \
#    --postprocessed_dir   "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_labeled/postprocessed" \
#    --raw_dir             "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_labeled/niigz" \
#    --comparison_csv  "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_labeled/raw_vs_postprocessed_qc.csv"


# ================== Filter pseudo labels based on QC results =========================
#python $PROJECT_ROOT/UU-Mamba/pseudo/select_pseudo_labels.py \
#    --postprocessed_qc_csv "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_unlabeled/postprocessed_qc_metrics.csv"  \
#    --qc_json             "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/qc_thresholds.json"  \
#    --postprocessing_json "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/postprocessing_thresholds.json"  \
#    --comparison_csv "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_unlabeled/raw_vs_postprocessed_qc.csv"  \
#    --output_dir "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_unlabeled/pseudo_label_selection"

#python $PROJECT_ROOT/UU-Mamba/pseudo/check_failure.py

#python $PROJECT_ROOT/UU-Mamba/uumamba/nnunetv2/dataset_conversion/copy_selected_pseudo_labels.py --task_dir Dataset003_CARE_Pseudo_newloss


#python $PROJECT_ROOT/UU-Mamba/pseudo/create_pseudo_dataset.py \
#    -i "$DATA_ROOT/MICCAI/CARE-LeftAtrium 2026 training dataset/dataset/cardiac anatomy segmentation（CT）/train_data" \
#    -o "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw" \
#    -d 305 \
#    --pseudo_label_dir "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_unlabeled/pseudo_label_selection/selected" \
#    --task_name "LA_GT_Pseudo44"

# nnUNetv2_plan_and_preprocess -d 305 --verify_dataset_integrity

#python $PROJECT_ROOT/UU-Mamba/uumamba/nnunetv2/dataset_conversion/compute_base_probs.py \
#    --label_dir   "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset305_LA_GT_Pseudo44/labelsTr" \
#    --num_class 4 \
#    --output_json "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset305_LA_GT_Pseudo44/class_stats.json"


#echo "Running nnUNetv2_train..."
#nnUNetv2_train 305 3d_fullres all -tr nnUNetTrainerUMambaEnc_LA  -pretrained_weights $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/nnUNetTrainerUMambaEnc_LA__nnUNetPlans__3d_fullres/fold_all/checkpoint_best.pth

## Inference on labeled cases
#nnUNetv2_predict \
#  -i $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset305_LA_GT_Pseudo44/imagesTs \
#  -o $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset305_LA_GT_Pseudo44/results/seg \
#  -d 305 \
#  -c 3d_fullres \
#  -tr nnUNetTrainerUMambaEnc_LA \
#  -f all \
#  -chk checkpoint_best.pth


#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process.py  \
#    --input_dir  "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset305_LA_GT_Pseudo44/results/seg_labeled/niigz" \
#    --output_dir "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset305_LA_GT_Pseudo44/results/seg_labeled/postprocessed" \
#    --config     "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/postprocessing_thresholds.json"


#python $PROJECT_ROOT/UU-Mamba/evaluation/CARE_Eval.py \
#  --gt_path   $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset305_LA_GT_Pseudo44/labelsTs \
#  --seg_path  $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset305_LA_GT_Pseudo44/results/seg_labeled/postprocessed \
#  --save_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset305_LA_GT_Pseudo44/results/seg_labeled/postprocessed \


#nnUNetv2_predict \
#    -i  $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset305_LA_GT_Pseudo44/imagesTs/validation \
#    -o  $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset305_LA_GT_Pseudo44/results/seg_validation/niigz \
#    -d  305 -c 3d_fullres -f all \
#    -tr nnUNetTrainerUMambaEnc_LA \
#    -chk checkpoint_best.pth \
#    --disable_tta


#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process_v4.py \
#  --input_dir  $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset305_LA_GT_Pseudo44/results/seg_validation/niigz \
#  --output_dir   $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset305_LA_GT_Pseudo44/results/seg_validation/postprocessed \
#  --config     "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/postprocessing_thresholds.json" \
#  --add_pred_suffix \
#  --split_into_case_folders 



# Paper Table
# Line 1 Baseline UU-Mamba (40 labeled)
# Line 2 Baseline UU-Mamba + LA Loss (40 labeled) 
 
#python $PROJECT_ROOT/UU-Mamba/evaluation/CARE_Eval.py \
#  --gt_path   $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset305_LA_GT_Pseudo44/labelsTs \
#  --seg_path  $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset305_LA_GT_Pseudo44/results/seg_labeled/niigz \
#  --save_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset305_LA_GT_Pseudo44/results/seg_labeled

# Line 3 Baseline UU-Mamba + LA Loss + PP (仅删除<50 mm³ component) (40 labeled)
#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process_v4.py \
#  --input_dir  $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset305_LA_GT_Pseudo44/results/seg_labeled/niigz \
#  --output_dir   $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset305_LA_GT_Pseudo44/results/seg_labeled/postprocessed_pvdis26 \
#  --config     "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/postprocessing_thresholds.json" \

#python $PROJECT_ROOT/UU-Mamba/evaluation/CARE_Eval.py \
#  --gt_path   $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset305_LA_GT_Pseudo44/labelsTs \
#  --seg_path  $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset305_LA_GT_Pseudo44/results/seg_labeled/postprocessed_pvdis26 \
#  --save_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset305_LA_GT_Pseudo44/results/seg_labeled/postprocessed_pvdis26

#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process_v4.py \
#  --input_dir  $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset305_LA_GT_Pseudo44/results/seg_validation/niigz \
#  --output_dir   $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset305_LA_GT_Pseudo44/results/seg_validation/submit \
#  --config     "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/postprocessing_thresholds.json" \
#  --add_pred_suffix \
#  --split_into_case_folders 


# Final Model Fine Tune

#echo "Running nnUNetv2_plan_and_preprocess..."
#which nnUNetv2_plan_and_preprocess
#python -c "import nnunetv2; print(nnunetv2.__file__)"
#nnUNetv2_plan_and_preprocess -d 305 --verify_dataset_integrity


#echo "calculating base probabilities..."
#python $PROJECT_ROOT/UU-Mamba/uumamba/nnunetv2/dataset_conversion/compute_base_probs.py \
#    --label_dir "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset305_LA_GT_Pseudo44/labelsTr"


# fine-tune
#nnUNetv2_train 305 3d_fullres all -tr nnUNetTrainerUMambaEnc_LA -pretrained_weights $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/nnUNetTrainerUMambaEnc_LA__nnUNetPlans__3d_fullres/fold_all/checkpoint_best.pth

#nnUNetv2_predict \
#-i $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset305_LA_GT_Pseudo44/imagesTs/validation  \
#-o $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset305_LA_GT_Pseudo44/results/seg_validation/niigz \
#-d 305 -c 3d_fullres -f all \
#-tr nnUNetTrainerUMambaEnc_LA \
#--disable_tta \
#-chk checkpoint_best.pth

#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process_v4.py \
#  --input_dir  $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset305_LA_GT_Pseudo44/results/seg_validation/niigz \
#  --output_dir   $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset305_LA_GT_Pseudo44/results/seg_validation/postprocessed \
#  --config     "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/postprocessing_thresholds.json" \
#  --add_pred_suffix \
#  --split_into_case_folders 


#python $PROJECT_ROOT/UU-Mamba/visualize/visual_CARE.py \
#    --image $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset305_LA_GT_Pseudo44/imagesTr/0001_0000.nii.gz \
#    --label $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset305_LA_GT_Pseudo44/labelsTr/0001.nii.gz \
#    --output_dir $PROJECT_ROOT/UU-Mamba/figures/

# Experiemt all pseudo labels
#echo "Running nnUNetv2_plan_and_preprocess..."
#which nnUNetv2_plan_and_preprocess
#python -c "import nnunetv2; print(nnunetv2.__file__)"
#nnUNetv2_plan_and_preprocess -d 306 --verify_dataset_integrity

#echo "calculating base probabilities..."
#python $PROJECT_ROOT/UU-Mamba/uumamba/nnunetv2/dataset_conversion/compute_base_probs.py \
#    --label_dir "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset306_LA_GT_Pseudo/labelsTr" \
#    --num_class 4 \
#    --output_json "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset306_LA_GT_Pseudo/class_stats.json"

# fine-tune
#nnUNetv2_train 306 3d_fullres all -tr nnUNetTrainerUMambaEnc_LA -pretrained_weights $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/nnUNetTrainerUMambaEnc_LA__nnUNetPlans__3d_fullres/fold_all/checkpoint_best.pth


#nnUNetv2_predict \
#    -i  $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset306_LA_GT_Pseudo/imagesTs/labeled \
#    -o  $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset306_LA_GT_Pseudo/results/seg_labeled/niigz \
#    -d  306 -c 3d_fullres -f all \
#    -tr nnUNetTrainerUMambaEnc_LA \
#    -chk checkpoint_best.pth \
#    --disable_tta


#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process_v4.py \
#  --input_dir  $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset306_LA_GT_Pseudo/results/seg_labeled/niigz \
#  --output_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset306_LA_GT_Pseudo/results/seg_labeled/postprocessed \
 # --config     "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/postprocessing_thresholds.json" 

#python $PROJECT_ROOT/UU-Mamba/evaluation/CARE_Eval.py \
 # --gt_path   $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset306_LA_GT_Pseudo/labelsTs \
 # --seg_path  $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset306_LA_GT_Pseudo/results/seg_labeled/postprocessed \
 # --save_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset306_LA_GT_Pseudo/results/seg_labeled/postprocessed


#python  $PROJECT_ROOT/UU-Mamba/visualize/visual_compare.py

# Run nn-UNetv2_train for Task 3
#nnUNetv2_train 000 3d_fullres all -tr nnUNetTrainerBaseline  

nnUNetv2_predict \
-i $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset000_CARE/imagesTs/labeled  \
-o $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_unet/seg_labeled/niigz \
-d 000 -c 3d_fullres -f all \
-tr nnUNetTrainerBaseline \
--disable_tta \
-chk checkpoint_best.pth

# Evaluate raw results on the 10 labeled set
python $PROJECT_ROOT/UU-Mamba/evaluation/CARE_Eval.py \
  --gt_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset000_CARE/labelsTs \
  --seg_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_unet/seg_labeled/niigz \
  --save_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_unet/seg_labeled


python $PROJECT_ROOT/UU-Mamba/pseudo/post_process_v4.py \
  --input_dir  $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_unet/seg_labeled/niigz  \
  --output_dir   $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_unet/postprocessed/seg_labeled \
  --config     "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/postprocessing_thresholds.json" 

# Evaluate post-processed results on the 10 labeled set
python $PROJECT_ROOT/UU-Mamba/evaluation/CARE_Eval.py \
  --gt_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset000_CARE/labelsTs \
  --seg_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_unet/postprocessed/seg_labeled \
  --save_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_unet/postprocessed/

