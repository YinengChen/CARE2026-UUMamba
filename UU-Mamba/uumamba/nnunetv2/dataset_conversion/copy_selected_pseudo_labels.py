import json
import shutil
from pathlib import Path
import argparse

from nnunetv2.paths import nnUNet_results

parser = argparse.ArgumentParser()
parser.add_argument(
    "--task_dir",
    type=str,
    required=True,
    help="Task folder under nnUNet_results"
)
args = parser.parse_args()

# ============================================================
# Paths
# ============================================================
ROOT = Path(nnUNet_results)

task_dir = args.task_dir

RESULTS_DIR = ROOT / task_dir / "results" / "seg_unlabeled"

POSTPROCESSED_DIR = RESULTS_DIR / "postprocessed"

SELECTED_JSON = RESULTS_DIR / "pseudo_label_selection" / "selected_cases.json"

OUTPUT_DIR = RESULTS_DIR / "pseudo_label_selection" / "selected"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# Load selected cases
# ============================================================

with open(SELECTED_JSON, "r") as f:
    selected_cases = json.load(f)["cases"]

print(f"{len(selected_cases)} selected cases found.")

# ============================================================
# Copy files
# ============================================================

n_copied = 0
n_missing = 0

for case_id in sorted(selected_cases):
    case_id = f"{int(case_id):04d}"

    src = POSTPROCESSED_DIR / f"{case_id}.nii.gz"
    dst = OUTPUT_DIR / f"{case_id}.nii.gz"

    if src.exists():
        shutil.copy2(src, dst)
        n_copied += 1
    else:
        print(f"Missing: {src}")
        n_missing += 1

print("\nDone.")
print(f"Copied : {n_copied}")
print(f"Missing: {n_missing}")
print(f"Output : {OUTPUT_DIR}")