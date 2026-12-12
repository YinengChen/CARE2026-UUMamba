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

