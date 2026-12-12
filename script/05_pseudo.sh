#!/bin/bash

#SBATCH --job-name=check_labels
#SBATCH --partition=dgx
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --propagate=NONE
#SBATCH --output=test_job_%j.out
#SBATCH --error=test_job_%j.err

# load conda environment
echo "Activating conda environment..."
source "${CONDA_ROOT:?Please set CONDA_ROOT to your conda install, e.g. export CONDA_ROOT=$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate care-uumamba

# Output the current node
echo "Running on $(hostname)"
echo "Virtual memory limits:"
ulimit -Sv
ulimit -Hv
free -h

python -c "import scipy; print('SciPy:', scipy.__version__)"
python -c "import torch; print('Torch:', torch.__version__)"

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

##############################################################################
# Step 1: filter pseudo labels based on QC results (train all)
#python $PROJECT_ROOT/UU-Mamba/pseudo/filter_pseudo_labels.py \
#    --infered_label_dir   "$PROJECT_ROOT/UU-Mamba/data/nnUNet_results/Dataset000_CARE/results/postprocessed" \
#    --pseudo_label_dir    "$PROJECT_ROOT/UU-Mamba/data/nnUNet_results/Dataset000_CARE/results/postprocessed/mask_candidates" \
#    --qc_csv              "$PROJECT_ROOT/UU-Mamba/data/nnUNet_results/Dataset000_CARE/results/postprocessed/mask_candidates/pseudo_label_qc.csv"

python $PROJECT_ROOT/UU-Mamba/pseudo/check_real_lables.py \
    --label_dir   "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_raw/Dataset000_CARE/labelsTs" \
    --output_dir  "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE"

##############################################################################

# Experiment with new loss: filter pseudo labels based on QC results (train 40)
#python $PROJECT_ROOT/UU-Mamba/pseudo/filter_pseudo_labels.py \
#    --infered_label_dir   "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_TopK/postprocessed/unlabeled" \
#    --pseudo_label_dir    "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_TopK/postprocessed/pseudo_labels_TopK" \
#    --qc_csv             "$PROJECT_ROOT/UU-Mamba/train40/nnUNet_results/Dataset000_CARE/results_TopK/postprocessed/pseudo_labels_TopK/pseudo_label_qc.csv"
