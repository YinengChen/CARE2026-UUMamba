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
# Test on the validation data ( All Datasets) #######################################
# Step 2: Train model
#echo "Running nnUNetv2_train..."
#echo $nnUNet_n_proc_DA
#echo $nnUNet_n_proc_DA_export
# nnUNetv2_train 000 3d_fullres all -tr nnUNetTrainerUMambaEnc_LA # all

# Step 3: Train model (50 labels + 14 good pseudo-labels)
#echo "Running nnUNetv2_train..."
#echo $nnUNet_n_proc_DA
#echo $nnUNet_n_proc_DA_export
#nnUNetv2_train 001 3d_fullres all -tr nnUNetTrainerUMambaEnc_LA -pretrained_weights $PROJECT_ROOT/UU-Mamba/data/nnUNet_results/Dataset000_CARE/nnUNetTrainerUMambaEnc_LA__nnUNetPlans__3d_fullres/fold_all/checkpoint_best.pth
#####################################################################################################################


# Step 4: Train model (40 labels + 5 good pseudo-labels + fine tuneing)
#echo "Running nnUNetv2_train..."
#echo $nnUNet_n_proc_DA
#echo $nnUNet_n_proc_DA_export
#nnUNetv2_train 002 3d_fullres all -tr nnUNetTrainerUMambaEnc -pretrained_weights $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/nnUNetTrainerUMambaEnc__nnUNetPlans__3d_fullres/fold_all/checkpoint_best.pth

# EXPERIMENT: Train model (40 labels  + new loss function)
#echo "Running nnUNetv2_train..."
#echo $nnUNet_n_proc_DA
#echo $nnUNet_n_proc_DA_export
#nnUNetv2_train 000 3d_fullres all -tr nnUNetTrainerUMambaEnc_LA

# EXPERIMENT: Train model (40 labels  + new loss function + Pseudo labels)
#echo "Running nnUNetv2_train..."
#echo $nnUNet_n_proc_DA
#echo $nnUNet_n_proc_DA_export
#nnUNetv2_train 003 3d_fullres all -tr nnUNetTrainerUMambaEnc_LA -pretrained_weights $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/nnUNetTrainerUMambaEnc_LA__nnUNetPlans__3d_fullres/fold_all/checkpoint_best.pth

# EXPERIMENT C: Train model (40 labels  + new loss function + tau 25)
#echo "Running nnUNetv2_train..."
#nnUNetv2_train 000 3d_fullres all -tr nnUNetTrainerUMambaEnc_LA_tau025


# EXPERIMENT C: Train model (40 labels  + new loss function + Pseudo labels + tau = 0.25)
#echo "Running nnUNetv2_train..."
#nnUNetv2_train 003 3d_fullres all -tr nnUNetTrainerUMambaEnc_LA -pretrained_weights $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/nnUNetTrainerUMambaEnc_LA__nnUNetPlans__3d_fullres/fold_all/checkpoint_best.pth


# EXPERIMENT C: Train model (40 labels  + new loss function + tau 0.5 w 0.2)
#echo "Running nnUNetv2_train..."
#nnUNetv2_train 000 3d_fullres all -tr nnUNetTrainerUMambaEnc_LA_w02
# fine-tune
#nnUNetv2_train 004 3d_fullres all -tr nnUNetTrainerUMambaEnc_LA_w02 -pretrained_weights $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/nnUNetTrainerUMambaEnc_LA_w02__nnUNetPlans__3d_fullres/fold_all/checkpoint_best.pth

# DC_and_topk_loss
#echo "Running nnUNetv2_train..."
#nnUNetv2_train 000 3d_fullres all -tr nnUNetTrainerUMambaEnc_LA_w02
# fine-tune
#nnUNetv2_train 000 3d_fullres all -tr nnUNetTrainerUMambaEnc_TopK -pretrained_weights $PROJECT_ROOT/UU-Mamba/data/nnUNet_results/Dataset000_CARE/nnUNetTrainerUMambaEnc_LA__nnUNetPlans__3d_fullres/fold_all/checkpoint_best.pth


# DC_and_topk_loss + pseudo labels
#echo "Running nnUNetv2_train..."
#nnUNetv2_train 000 3d_fullres all -tr nnUNetTrainerUMambaEnc_LA_w02
# fine-tune
#nnUNetv2_train 005 3d_fullres all -tr nnUNetTrainerUMambaEnc_TopK -pretrained_weights $PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/nnUNetTrainerUMambaEnc_TopK__nnUNetPlans__3d_fullres/fold_all/checkpoint_best.pth


###########################################################################
##    Scar task Step 1: LA cavity segmentation (MRI):                             ##
###########################################################################
nnUNetv2_train 010 3d_fullres all -tr nnUNetTrainerUMambaEnc_LA

###########################################################################
##    Task 1: LA Scar segmentation (MRI):                             ##
###########################################################################
#nnUNetv2_train 010 3d_fullres all -tr nnUNetTrainerUMambaEnc


# train on crop images
#nnUNetv2_train 012 3d_fullres all -tr nnUNetTrainerUMambaEnc

# train on crop images + LA Loss
#echo "calculating base probabilities..."
#python $PROJECT_ROOT/UU-Mamba/uumamba/nnunetv2/dataset_conversion/compute_base_probs.py \
#    --label_dir "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset012_CARE_Task1_crop/labelsTr"

#nnUNetv2_train 012 3d_fullres all -tr nnUNetTrainerUMambaEnc_LA
