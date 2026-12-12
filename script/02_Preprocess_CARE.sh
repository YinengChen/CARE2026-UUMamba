#!/bin/bash

#SBATCH --time=08:00:00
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
which python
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
#################################################################################################
# Step 2: Convert the CARE dataset
#echo "Running dataset conversion..."
#python $PROJECT_ROOT/UU-Mamba/uumamba/nnunetv2/dataset_conversion/Dataset000_CARE.py \
#    -i "$DATA_ROOT/MICCAI/CARE-LeftAtrium 2026 training dataset/dataset/cardiac anatomy segmentation（CT）/train_data" \
#    -o "$PROJECT_ROOT/UU-Mamba/data/nnUNet_raw" \
#    -d 000 \
#    --task_name "CARE" 

# Step 3: Plan and preprocess the dataset
#echo "Running nnUNetv2_plan_and_preprocess..."
#which nnUNetv2_plan_and_preprocess
#python -c "import nnunetv2; print(nnunetv2.__file__)"
#nnUNetv2_plan_and_preprocess -d 000 --verify_dataset_integrity

#echo "calculating base probabilities..."
#python $PROJECT_ROOT/UU-Mamba/uumamba/nnunetv2/dataset_conversion/compute_base_probs.py \
#    --label_dir "$PROJECT_ROOT/UU-Mamba/data/nnUNet_raw/Dataset000_CARE/labelsTr"


# Step 4: Convert the CARE pseudo dataset
#echo "Running dataset conversion..."
#python $PROJECT_ROOT/UU-Mamba/pseudo/create_pseudo_dataset.py \
#    -i "$DATA_ROOT/MICCAI/CARE-LeftAtrium 2026 training dataset/dataset/cardiac anatomy segmentation（CT）/train_data" \
#    -o "$PROJECT_ROOT/UU-Mamba/data/nnUNet_raw" \
#    -d 001 \
#    --pseudo_label_dir "$PROJECT_ROOT/UU-Mamba/data/nnUNet_results/Dataset000_CARE/results/pseudo_labels" \
#    --task_name "CARE_Pseudo"

#echo "Running nnUNetv2_plan_and_preprocess..."
#which nnUNetv2_plan_and_preprocess
#python -c "import nnunetv2; print(nnunetv2.__file__)"
#nnUNetv2_plan_and_preprocess -d 001 --verify_dataset_integrity


#echo "calculating base probabilities..."
#python $PROJECT_ROOT/UU-Mamba/uumamba/nnunetv2/dataset_conversion/compute_base_probs.py \
#    --label_dir "$PROJECT_ROOT/UU-Mamba/data/nnUNet_raw/Dataset001_CARE_Pseudo/labelsTr"
#################################################################################################

## Experiment with TopK pseudo labels
#echo "Running dataset conversion..."
#python $PROJECT_ROOT/UU-Mamba/pseudo/create_pseudo_dataset.py \
#    -i "$DATA_ROOT/MICCAI/CARE-LeftAtrium 2026 training dataset/dataset/cardiac anatomy segmentation（CT）/train_data" \
#    -o "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw" \
#    -d 005 \
#    --pseudo_label_dir "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_TopK/postprocessed/pseudo_labels_TopK" \
#    --task_name "CARE_Pseudo_TopK"

#echo "Running nnUNetv2_plan_and_preprocess..."
#which nnUNetv2_plan_and_preprocess
#python -c "import nnunetv2; print(nnunetv2.__file__)"
#nnUNetv2_plan_and_preprocess -d 005 --verify_dataset_integrity


#echo "calculating base probabilities..."
#python $PROJECT_ROOT/UU-Mamba/uumamba/nnunetv2/dataset_conversion/compute_base_probs.py \
#    --label_dir "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset005_CARE_Pseudo_TopK/labelsTr"

# Experiment with new loss function
#echo "calculating base probabilities..."
#python $PROJECT_ROOT/UU-Mamba/uumamba/nnunetv2/dataset_conversion/compute_base_probs.py \
#    --label_dir "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset000_CARE/labelsTr"

# Experiment with new loss function + pseudo labels
#  Convert the CARE pseudo dataset
#echo "Running dataset conversion..."
#python $PROJECT_ROOT/UU-Mamba/pseudo/create_pseudo_dataset.py \
#    -i "$DATA_ROOT/MICCAI/CARE-LeftAtrium 2026 training dataset/dataset/cardiac anatomy segmentation（CT）/train_data" \
#    -o "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw" \
#    -d 003 \
#    --pseudo_label_dir "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/pseudo_labels_newloss" \
#    --task_name "CARE_Pseudo_newloss"

#echo "Running nnUNetv2_plan_and_preprocess..."
#which nnUNetv2_plan_and_preprocess
#python -c "import nnunetv2; print(nnunetv2.__file__)"
#nnUNetv2_plan_and_preprocess -d 003 --verify_dataset_integrity


#echo "calculating base probabilities..."
#python $PROJECT_ROOT/UU-Mamba/uumamba/nnunetv2/dataset_conversion/compute_base_probs.py \
#    --label_dir "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset003_CARE_Pseudo_newloss/labelsTr"


# Test on validation data
#echo "Running dataset conversion..."
#python $PROJECT_ROOT/UU-Mamba/uumamba/nnunetv2/dataset_conversion/Dataset000_CARE.py \
#    -i "$DATA_ROOT/CARE2026-LA Val-data/task3/val_data" \
#    -o "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw" \
#    --dataset_id 003 \
#    --task_name "CARE_Pseudo_newloss" \
#    --validation 

# EXPERIMENT C: Train model (40 labels  + new loss function + tau 0.5 w 0.2)
#  Convert the CARE pseudo dataset
#echo "Running dataset conversion..."
#python $PROJECT_ROOT/UU-Mamba/pseudo/create_pseudo_dataset.py \
#    -i "$DATA_ROOT/MICCAI/CARE-LeftAtrium 2026 training dataset/dataset/cardiac anatomy segmentation（CT）/train_data" \
#    -o "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw" \
#    -d 004 \
#    --pseudo_label_dir "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/pseudo_labels_newloss_w02" \
#    --task_name "CARE_Pseudo_newloss_w02"

#echo "Running nnUNetv2_plan_and_preprocess..."
#which nnUNetv2_plan_and_preprocess
#python -c "import nnunetv2; print(nnunetv2.__file__)"
#nnUNetv2_plan_and_preprocess -d 004 --verify_dataset_integrity

###########################################################################
##    Task 2: LA cavity segmentation (MRI):                             ##
###########################################################################
#echo "Running dataset conversion..."
#python $PROJECT_ROOT/UU-Mamba/uumamba/nnunetv2/dataset_conversion/Dataset000_CARE_Task2.py \
#    -i "$DATA_ROOT/MICCAI/CARE-LeftAtrium 2026 training dataset/dataset/LA cavity segmentation（MRI）/train_data" \
#    -o "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw" \
#    -d 010 \
#    --task_name "CARE_Task2" 

#python <<EOF
#import nibabel as nib
#import numpy as 
#import os

#label_path = "$DATA_ROOT/MICCAI/CARE-LeftAtrium 2026 training dataset/dataset/LA cavity segmentation（MRI）/train_data/train_1/atriumSegImgMO.nii.gz"

#img = nib.load(label_path)
#print("Original:", np.unique(img.get_fdata()))
#print(img.header.get_data_dtype())
#print(img.header)

#label_path2 = "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset010_CARE_Task2/labelsTr/0001.nii.gz"


#img2 = nib.load(label_path2)
#print("Converted:", np.unique(img2.get_fdata()))
#print("Converted:",img2.header.get_data_dtype())
#print(img2.header)
#EOF

#echo "Running nnUNetv2_plan_and_preprocess..."
#nnUNetv2_plan_and_preprocess -d 010 --verify_dataset_integrity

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

echo "calculating base probabilities..."
python $PROJECT_ROOT/UU-Mamba/uumamba/nnunetv2/dataset_conversion/compute_base_probs.py \
    --label_dir "$PROJECT_ROOT/UU-Mamba/data/nnUNet_raw/Dataset010_CARE_Task1_LA/labelsTr" \
    --num_class 2 \
    --output_json "$PROJECT_ROOT/UU-Mamba/data/nnUNet_raw/Dataset010_CARE_Task1_LA/class_stats.json"



# use crop to train
#python $PROJECT_ROOT/UU-Mamba/uumamba/nnunetv2/dataset_conversion/Dataset000_CARE_Task1_crop.py \
#    -i "$DATA_ROOT/MICCAI/CARE-LeftAtrium 2026 training dataset/dataset/LA scar quantification（MRI）/train_data" \
#    -o "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw" \
#    -d 012 \
#    --task_name "CARE_Task1_crop" 

# nnUNetv2_plan_and_preprocess -d 012 --verify_dataset_integrity

# Prepare Data: PredLA + MRI crop for Task1
#python $PROJECT_ROOT/UU-Mamba/uumamba/nnunetv2/dataset_conversion/Dataset000_CARE_Task1_crop2.py \
#  --full_data_root "$DATA_ROOT/MICCAI/CARE-LeftAtrium 2026 training dataset/dataset/LA scar quantification（MRI）/train_data" \
#  --pred_la_dir "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset013_CARE_Task1_crop_pred/predLA_postp" \
#  --out_root "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset013_CARE_Task1_crop_pred"
