import os
import shutil
from pathlib import Path

from nnunetv2.dataset_conversion.generate_dataset_json import generate_dataset_json
from nnunetv2.paths import nnUNet_raw


def make_out_dirs(dataset_id: int, task_name="NEW"):
    dataset_name = f"Dataset{dataset_id:03d}_{task_name}"
    out_dir = Path(nnUNet_raw) / dataset_name
    out_test_dir = out_dir / "imagesTs"
     
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(out_test_dir, exist_ok=True)
    
    return out_dir,  out_test_dir
  

def copy_files(src_data_folder: Path,  test_dir: Path): 
    "Copy files from the NEW dataset to the nnUNet dataset folder. Returns the number of training cases."
   
    test_files = sorted([f for f in (src_data_folder / "testing").iterdir() if f.is_file()])
    num_training_cases = 0

    for file in test_files:
        if file.suffix in [".nii", ".gz"] and "_gt" not in file.name and "_4d" not in file.name:
            new_name = file.stem.split(".")[0] + "_0000.nii.gz"  # Clean up name
            shutil.copy(file, test_dir / new_name)
            print(f"✅ Copied {file.name} → {new_name}")

                
    return num_training_cases

def convert_acdc(src_data_folder: str, dataset_id=11):
    out_dir, test_dir = make_out_dirs(dataset_id=dataset_id)
    num_training_cases = copy_files(Path(src_data_folder), test_dir)

    generate_dataset_json(
        str(out_dir),
        channel_names={
            0: "CT",
        },
        labels={
            "background": 0,
            "CA": 1,
        },
        file_ending=".nii.gz",
        num_training_cases=num_training_cases,
    )




if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-i",
        "--input_folder",
        type=str,
        help="The downloaded dataset dir. Should contain extracted 'training' and 'testing' folders.",
    )
    parser.add_argument(
        "-d", "--dataset_id", required=False, type=int, default=11, help="nnU-Net Dataset ID, default: 11"
    )
    args = parser.parse_args()
    print("Converting...")
    convert_acdc(args.input_folder, args.dataset_id)
    print("Done!")
