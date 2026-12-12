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
