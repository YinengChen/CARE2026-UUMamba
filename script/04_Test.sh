#!/bin/bash

#SBATCH --time=48:00:00
#SBATCH --job-name=run
#SBATCH --gpus=1
#SBATCH --output=test_job_%j.out
#SBATCH --error=test_job_%j.err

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

# Inference on unlabled cases
# nnUNetv2_predict \
# -i $PROJECT_ROOT/UU-Mamba/data/nnUNet_raw/Dataset000_CARE/imagesTs \
# -o $PROJECT_ROOT/UU-Mamba/data/nnUNet_results/Dataset000_CARE/results/niigz \
# -d 000 -c 3d_fullres -f all \
# -tr nnUNetTrainerUMambaEnc_LA \
# --disable_tta \
# -chk checkpoint_best.pth


#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process.py \
#  --pred_dir $PROJECT_ROOT/UU-Mamba/data/nnUNet_results/Dataset000_CARE/results/niigz \
#  --out_dir $PROJECT_ROOT/UU-Mamba/data/nnUNet_results/Dataset000_CARE/results/postprocessed

# Test on the validation data ( All Datasets) #######################################
#nnUNetv2_predict \
#-i $PROJECT_ROOT/UU-Mamba/data/nnUNet_raw/Dataset001_CARE_Pseudo/imagesTs/validation \
#-o $PROJECT_ROOT/UU-Mamba/data/nnUNet_results/Dataset001_CARE_Pseudo/results/seg_validation/niigz \
#-d 001 -c 3d_fullres -f all \
#-tr nnUNetTrainerUMambaEnc_LA \
#--disable_tta \
#-chk checkpoint_best.pth

#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process.py \
#  --pred_dir $PROJECT_ROOT/UU-Mamba/data/nnUNet_results/Dataset001_CARE_Pseudo/results/seg_validation/niigz \
#  --out_dir $PROJECT_ROOT/UU-Mamba/data/nnUNet_results/Dataset001_CARE_Pseudo/results/postprocessed/seg_validation \
#  --add_pred_suffix \
#  --split_into_case_folders 
#####################################################################################################################

# Train 1: Trained on 50 labeled cases + Run the Inference on the 10 labeled set
# Predict testing cases with model
#nnUNetv2_predict \
#-i $PROJECT_ROOT/UU-Mamba/data/nnUNet_raw/Dataset000_CARE/imagesTs/labeled \
#-o $PROJECT_ROOT/UU-Mamba/data/nnUNet_results/Dataset000_CARE/results/seg_labeled/niigz \
#-d 00 -c 3d_fullres -f all \
#-tr nnUNetTrainerUMambaEnc \
#--disable_tta \
#-chk checkpoint_best.pth

# Evaluate raw results on the 10 labeled set
#python $PROJECT_ROOT/UU-Mamba/evaluation/CARE_Eval.py \
#  --gt_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset000_CARE/labelsTs \
#  --seg_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results/seg_labeled/niigz \
#  --save_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results

#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process.py \
#  --pred_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results/seg_labeled/niigz \
#  --out_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results/postprocessed/seg_labeled


# Evaluate post-processed results on the 10 labeled set
#python $PROJECT_ROOT/UU-Mamba/evaluation/CARE_Eval.py \
#  --gt_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset000_CARE/labelsTs \
#  --seg_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results/postprocessed/seg_labeled \
#  --save_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results/postprocessed/


# Run the Inference on the 100 unlabeled set
# Predict testing cases with model
#nnUNetv2_predict \
#-i $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset000_CARE/imagesTs/unlabeled \
#-o $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results/seg_unlabeled/niigz \
#-d 00 -c 3d_fullres -f all \
#-tr nnUNetTrainerUMambaEnc \
#--disable_tta \
#-chk checkpoint_best.pth

#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process.py \
#  --pred_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results/seg_unlabeled/niigz \
#  --out_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results/postprocessed/seg_unlabeled


# Step 2: Run the Inference using pseudo-labeled trained model on 
## the 10 labeled set
#nnUNetv2_predict \
#-i $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset001_CARE_Pseudo/imagesTs/labeled \
#-o $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset001_CARE_Pseudo/results/seg_labeled/niigz \
#-d 001 -c 3d_fullres -f all \
#-tr nnUNetTrainerUMambaEnc \
#--disable_tta \
#-chk checkpoint_best.pth

#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process.py \
#  --pred_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset001_CARE_Pseudo/results/seg_labeled/niigz \
#  --out_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset001_CARE_Pseudo/results/postprocessed/seg_labeled


#python $PROJECT_ROOT/UU-Mamba/evaluation/CARE_Eval.py \
#  --gt_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset001_CARE_Pseudo/labelsTs \
#  --seg_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset001_CARE_Pseudo/results/postprocessed/seg_labeled \
#  --save_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset001_CARE_Pseudo/results/postprocessed

# inference the unlabeled set
#nnUNetv2_predict \
#-i $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset001_CARE_Pseudo/imagesTs/unlabeled \
#-o $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset001_CARE_Pseudo/results/seg_unlabeled/niigz \
#-d 001 -c 3d_fullres -f all \
#-tr nnUNetTrainerUMambaEnc \
#--disable_tta \
#-chk checkpoint_best.pth

#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process.py \
#  --pred_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset001_CARE_Pseudo/results/seg_unlabeled/niigz \
#  --out_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset001_CARE_Pseudo/results/postprocessed/seg_unlabeled




# Step 2.2: Run the Inference using pseudo-labeled fine-tuned model on 
## the 10 labeled set
#nnUNetv2_predict \
#-i $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset002_CARE_Pseudo_v2/imagesTs/labeled \
#-o $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset002_CARE_Pseudo_v2/results/seg_labeled/niigz \
#-d 002 -c 3d_fullres -f all \
#-tr nnUNetTrainerUMambaEnc \
#--disable_tta \
#-chk checkpoint_best.pth

#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process.py \
#  --pred_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset002_CARE_Pseudo_v2/results/seg_labeled/niigz \
#  --out_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset002_CARE_Pseudo_v2/results/postprocessed/seg_labeled


#python $PROJECT_ROOT/UU-Mamba/evaluation/CARE_Eval.py \
#  --gt_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset002_CARE_Pseudo_v2/labelsTs \
#  --seg_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset002_CARE_Pseudo_v2/results/postprocessed/seg_labeled \
#  --save_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset002_CARE_Pseudo_v2/results/postprocessed

# inference the unlabeled set
#nnUNetv2_predict \
#-i $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset002_CARE_Pseudo_v2/imagesTs/unlabeled \
#-o $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset002_CARE_Pseudo_v2/results/seg_unlabeled/niigz \
#-d 002 -c 3d_fullres -f all \
#-tr nnUNetTrainerUMambaEnc \
#--disable_tta \
#-chk checkpoint_best.pth

#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process.py \
#  --pred_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset002_CARE_Pseudo_v2/results/seg_unlabeled/niigz \
#  --out_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset002_CARE_Pseudo_v2/results/postprocessed/seg_unlabeled


# Test on the validation data
#nnUNetv2_predict \
#-i $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset002_CARE_Pseudo_v2/imagesTs/validation \
#-o $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset002_CARE_Pseudo_v2/results/seg_validation/niigz \
#-d 002 -c 3d_fullres -f all \
#-tr nnUNetTrainerUMambaEnc \
#--disable_tta \
#-chk checkpoint_best.pth

#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process.py \
#  --pred_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset002_CARE_Pseudo_v2/results/seg_validation/niigz \
#  --out_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset002_CARE_Pseudo_v2s/results/postprocessed/seg_validation \


# Experiment with new loss function
## the 10 labeled set
#nnUNetv2_predict \
#-i $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset000_CARE/imagesTs/labeled \
#-o $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_newloss/seg_labeled/niigz \
#-d 000 -c 3d_fullres -f all \
#-tr nnUNetTrainerUMambaEnc_LA \
#--disable_tta \
#-chk checkpoint_best.pth

#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process.py \
#  --pred_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_newloss/seg_labeled/niigz \
#  --out_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_newloss/postprocessed/seg_labeled


#python $PROJECT_ROOT/UU-Mamba/evaluation/CARE_Eval.py \
#  --gt_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset000_CARE/labelsTs \
#  --seg_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_newloss/postprocessed/seg_labeled \
#  --save_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_newloss/postprocessed

# inference the unlabeled set
#nnUNetv2_predict \
#-i $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset000_CARE/imagesTs/unlabeled \
#-o $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_newloss/seg_unlabeled/niigz \
#-d 000 -c 3d_fullres -f all \
#-tr nnUNetTrainerUMambaEnc_LA \
#--disable_tta \
#-chk checkpoint_best.pth

#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process.py \
#  --pred_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_newloss/seg_unlabeled/niigz \
#  --out_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_newloss/postprocessed/seg_unlabeled


# Experiment with new loss function + pseudo-labels
## the 10 labeled set
#nnUNetv2_predict \
#-i $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset003_CARE_Pseudo_newloss/imagesTs/labeled \
#-o $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_labeled/niigz \
#-d 003 -c 3d_fullres -f all \
#-tr nnUNetTrainerUMambaEnc_LA \
#--disable_tta \
#-chk checkpoint_best.pth

#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process.py \
#  --pred_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_labeled/niigz \
#  --out_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/postprocessed/seg_labeled


#python $PROJECT_ROOT/UU-Mamba/evaluation/CARE_Eval.py \
#  --gt_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset003_CARE_Pseudo_newloss/labelsTs \
#  --seg_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/postprocessed/seg_labeled \
#  --save_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/postprocessed

# inference the unlabeled set
#nnUNetv2_predict \
#-i $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset003_CARE_Pseudo_newloss/imagesTs/unlabeled \
#-o $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_unlabeled/niigz \
#-d 003 -c 3d_fullres -f all \
#-tr nnUNetTrainerUMambaEnc_LA \
#--disable_tta \
#-chk checkpoint_best.pth

#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process.py \
#  --pred_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_unlabeled/niigz \
#  --out_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/postprocessed/seg_unlabeled

# Test on the validation data
#nnUNetv2_predict \
#-i $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset003_CARE_Pseudo_newloss/imagesTs/validation \
#-o $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_validation/niigz \
#-d 003 -c 3d_fullres -f all \
#-tr nnUNetTrainerUMambaEnc_LA \
#--disable_tta \
#-chk checkpoint_best.pth

#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process.py \
#  --pred_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_validation/niigz \
#  --out_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/postprocessed/seg_validation \
#  --add_pred_suffix \
#  --split_into_case_folders 

# Experiment B: 0.3 original + 0.7 LA-loss ensemble 
## the 10 labeled set
#nnUNetv2_predict_testB \
#-i $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset003_CARE_Pseudo_newloss/imagesTs/labeled \
#-o $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_labeled_03ori_07la/niigz \
#-chk1 $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset002_CARE_Pseudo_v2/nnUNetTrainerUMambaEnc__nnUNetPlans__3d_fullres \
#-chk2 $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/nnUNetTrainerUMambaEnc_LA__nnUNetPlans__3d_fullres \
#-d 003 -c 3d_fullres \ 
#-tr nnUNetTrainerUMambaEnc_LA \
#--disable_tta \
#-chk checkpoint_best.pth

#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process.py \
#  --pred_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_labeled_03ori_07la/niigz \
#  --out_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/postprocessed/seg_labeled_03ori_07la


#python $PROJECT_ROOT/UU-Mamba/evaluation/CARE_Eval.py \
#  --gt_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset003_CARE_Pseudo_newloss/labelsTs \
#  --seg_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/postprocessed/seg_labeled_03ori_07la \
#  --save_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/postprocessed/seg_labeled_03ori_07la


# Experiment A: LA-loss tau = 0.25, _02w _01w
## the 10 labeled set
#nnUNetv2_predict \
#-i $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset003_CARE_Pseudo_newloss/imagesTs/labeled \
#-o $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_labeled_025tau_02w_01w/niigz \
#-d 003 -c 3d_fullres -f all \
#-tr nnUNetTrainerUMambaEnc_LA \
#--disable_tta \
#-chk checkpoint_best.pth

#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process.py \
#  --pred_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/seg_labeled_025tau_02w_01w/niigz \
#  --out_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/postprocessed/seg_labeled_025tau_02w_01w


#python $PROJECT_ROOT/UU-Mamba/evaluation/CARE_Eval.py \
#  --gt_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset003_CARE_Pseudo_newloss/labelsTs \
#  --seg_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/postprocessed/seg_labeled_025tau_02w_01w \
#  --save_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset003_CARE_Pseudo_newloss/results/postprocessed/seg_labeled_025tau_02w_01w


# EXPERIMENT C: Train model (40 labels  + new loss function + tau 0.5 w 0.2)
## the 10 labeled set
#nnUNetv2_predict \
#-i $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset000_CARE/imagesTs/labeled \
#-o $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_newloss_w02/seg_labled \
#-d 000 -c 3d_fullres -f all \
#-tr nnUNetTrainerUMambaEnc_LA_w02 \
#--disable_tta \
#-chk checkpoint_best.pth

#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process.py \
#  --pred_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_newloss_w02/seg_labled \
#  --out_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_newloss_w02/postprocessed/seg_labled 


#python $PROJECT_ROOT/UU-Mamba/evaluation/CARE_Eval.py \
#  --gt_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset000_CARE/labelsTs \
#  --seg_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_newloss_w02/postprocessed/seg_labled \
#  --save_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_newloss_w02/postprocessed/seg_labled

# inference the unlabeled set
#nnUNetv2_predict \
#-i $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset000_CARE/imagesTs/unlabeled \
#-o $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_newloss_w02/seg_unlabeled \
#-d 000 -c 3d_fullres -f all \
#-tr nnUNetTrainerUMambaEnc_LA_w02 \
#--disable_tta \
#-chk checkpoint_best.pth

#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process.py \
#  --pred_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_newloss_w02/seg_unlabeled \
#  --out_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_newloss_w02/postprocessed/seg_unlabeled


# EXPERIMENT C: Train model (40 labels + Pseudo + new loss function + tau 0.5 w 0.2)
## the 10 labeled set
#nnUNetv2_predict \
#-i $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset004_CARE_Pseudo_newloss_w02/imagesTs/labeled \
#-o $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset004_CARE_Pseudo_newloss_w02/results/seg_labeled \
#-d 004 -c 3d_fullres -f all \
#-tr nnUNetTrainerUMambaEnc_LA_w02 \
#--disable_tta \
#-chk checkpoint_best.pth

#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process.py \
#  --pred_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset004_CARE_Pseudo_newloss_w02/results/seg_labeled \
#  --out_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset004_CARE_Pseudo_newloss_w02/results/postprocessed/seg_labeled 


#python $PROJECT_ROOT/UU-Mamba/evaluation/CARE_Eval.py \
#  --gt_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset004_CARE_Pseudo_newloss_w02/labelsTs \
#  --seg_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset004_CARE_Pseudo_newloss_w02/results/postprocessed/seg_labeled \
#  --save_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset004_CARE_Pseudo_newloss_w02/results/postprocessed/seg_labeled

# inference the unlabeled set
#nnUNetv2_predict \
#-i $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset004_CARE_Pseudo_newloss_w02/imagesTs/unlabeled \
#-o $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset004_CARE_Pseudo_newloss_w02/results/seg_unlabeled \
#-d 004 -c 3d_fullres -f all \
#-tr nnUNetTrainerUMambaEnc_LA_w02 \
#--disable_tta \
#-chk checkpoint_best.pth

#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process.py \
#  --pred_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset004_CARE_Pseudo_newloss_w02/results/seg_unlabeled \
#  --out_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset004_CARE_Pseudo_newloss_w02/results/postprocessed/seg_unlabeled 



# Train model (40 labels + TopK loss function)
## the 10 labeled set
#nnUNetv2_predict \
#-i $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset000_CARE/imagesTs/labeled \
#-o $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_TopK/seg_labeled \
#-d 000 -c 3d_fullres -f all \
#-tr nnUNetTrainerUMambaEnc_TopK \
#--disable_tta \
#-chk checkpoint_best.pth

#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process.py \
#  --pred_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_TopK/seg_labeled \
#  --out_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_TopK/postprocessed/seg_labeled 


#python $PROJECT_ROOT/UU-Mamba/evaluation/CARE_Eval.py \
#  --gt_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset000_CARE/labelsTs \
#  --seg_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_TopK/postprocessed/seg_labeled \
#  --save_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_TopK/postprocessed/seg_labeled

# inference the unlabeled set
#nnUNetv2_predict \
#-i $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset000_CARE/imagesTs/unlabeled \
#-o $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_TopK/unlabeled \
#-d 000 -c 3d_fullres -f all \
#-tr nnUNetTrainerUMambaEnc_TopK \
#--disable_tta \
#-chk checkpoint_best.pth

#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process.py \
#  --pred_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_TopK/unlabeled \
#  --out_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_TopK/postprocessed/unlabeled 

## Train with pseudo-labeled data
#nnUNetv2_predict \
#-i $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset000_CARE/imagesTs/labeled \
#-o $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset005_CARE_Pseudo_TopK/results/seg_labeled \
#-d 005 -c 3d_fullres -f all \
#-tr nnUNetTrainerUMambaEnc_TopK \
#--disable_tta \
#-chk checkpoint_best.pth

#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process.py \
#  --pred_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset005_CARE_Pseudo_TopK/results/seg_labeled \
#  --out_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset005_CARE_Pseudo_TopK/results/postprocessed/seg_labeled 


#python $PROJECT_ROOT/UU-Mamba/evaluation/CARE_Eval.py \
#  --gt_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset000_CARE/labelsTs \
#  --seg_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset005_CARE_Pseudo_TopK/results/postprocessed/seg_labeled \
#  --save_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset005_CARE_Pseudo_TopK/results/postprocessed/seg_labeled


###########################################################################
##    Task 2: LA cavity segmentation (MRI):                             ##
###########################################################################
#nnUNetv2_predict \
#-i $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset010_CARE_Task2/imagesTs \
#-o $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset010_CARE_Task2/results/seg \
#-d 010 -c 3d_fullres -f all \
#-tr nnUNetTrainerUMambaEnc \
#--disable_tta \
#-chk checkpoint_best.pth \
#--save_probabilities

#python <<EOF
#import nibabel as nib
#import numpy as np

#p = "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset010_CARE_Task2/results/seg/0014.nii.gz"
#img = nib.load(p)
#data = img.get_fdata()

#print(np.unique(data))
#print(data.shape)
#print(img.header.get_data_dtype())
#EOF


#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process_Task2.py \
#  --pred_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset010_CARE_Task2/results/seg \
#  --out_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset010_CARE_Task2/results/postprocessed/seg \

#python $PROJECT_ROOT/UU-Mamba/evaluation/CARE_Eval_Task2.py \
#  --gt_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset010_CARE_Task2/labelsTs \
#  --seg_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset010_CARE_Task2/results/postprocessed/seg \
#  --save_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset010_CARE_Task2/results/postprocessed/seg


#python <<EOF
#import nibabel as nib
#import numpy as np
#from scipy import ndimage

#for name in ["0042"]:
#    gt = nib.load(f"$PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset010_CARE_Task2/labelsTs/{name}.nii.gz").get_fdata() > 0
#    pred = nib.load(f"$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset010_CARE_Task2/results/seg/{name}.nii.gz").get_fdata() > 0

#    print(name)
#    print("GT voxels:", gt.sum())
#    print("Pred voxels:", pred.sum())

#    labeled, n = ndimage.label(pred)
#    print(f"Number of components: {n}")

#    for lab in range(1, n + 1):
#        comp = labeled == lab
#        volume = comp.sum()
#        coords = np.argwhere(comp)
#        centroid = coords.mean(axis=0)

#        print(
#            f"Component {lab}: volume={volume}, "
#            f"centroid zyx={centroid}"
#        )
#EOF

###########################################################################
##    Task 1: LA Scar segmentation (MRI):                             ##
###########################################################################
#nnUNetv2_predict \
#  -i $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset011_CARE_Task1/imagesTs \
#  -o $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset011_CARE_Task1/results/pred_scar_with_predLA \
#  -d 011 \
#  -c 3d_fullres \
#  -tr nnUNetTrainerUMambaEnc \
#  --disable_tta \
#  -f all \
#  -chk checkpoint_best.pth 

#python $PROJECT_ROOT/UU-Mamba/evaluation/CARE_Eval_Task1.py \
#  --gt_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset011_CARE_Task1/labelsTs \
#  --seg_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset011_CARE_Task1/results/pred_scar_with_predLA \
#  --save_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset011_CARE_Task1/results/pred_scar_with_predLA \


# inference on crop images
#nnUNetv2_predict \
#  -i $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset012_CARE_Task1_crop/imagesTs \
#  -o $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset012_CARE_Task1_crop/results/pred_scar_with_predLA \
#  -d 012 \
#  -c 3d_fullres \
#  -tr nnUNetTrainerUMambaEnc \
#  -f all \
#  -chk checkpoint_best.pth 

#python $PROJECT_ROOT/UU-Mamba/evaluation/CARE_Eval_Task1.py \
#  --gt_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset012_CARE_Task1_crop/labelsTs \
#  --seg_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset012_CARE_Task1_crop/results/pred_scar_with_predLA \
#  --save_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset012_CARE_Task1_crop/results/pred_scar_with_predLA \


## Experiment 2: Use Task 1 model to predict LA for the same 10 validation cases in Task 2
#nnUNetv2_predict \
#-i $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset013_CARE_Task1_crop_pred/imagesTs_full \
#-o $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset013_CARE_Task1_crop_pred/predLA \
#-d 010 -c 3d_fullres -f all  \
#-tr nnUNetTrainerUMambaEnc \
#--disable_tta \
#-chk checkpoint_best.pth 

#python $PROJECT_ROOT/UU-Mamba/pseudo/post_process_Task2.py \
#  --pred_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset013_CARE_Task1_crop_pred/predLA  \
#  --out_dir $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset013_CARE_Task1_crop_pred/predLA_postp \


nnUNetv2_predict \
  -i $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset013_CARE_Task1_crop_pred/imagesTs \
  -o $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset013_CARE_Task1_crop_pred/pred_scar_predLA \
  -d 012 \
  -c 3d_fullres \
  -tr nnUNetTrainerUMambaEnc \
  -f all \
  -chk checkpoint_best.pth

python $PROJECT_ROOT/UU-Mamba/evaluation/CARE_Eval_Task1.py \
  --gt_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset013_CARE_Task1_crop_pred/labelsTs \
  --seg_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset013_CARE_Task1_crop_pred/pred_scar_predLA \
  --save_path $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset013_CARE_Task1_crop_pred/pred_scar_predLA \
