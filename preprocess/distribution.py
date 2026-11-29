import argparse
import time
from pathlib import Path
import nibabel as nib
import numpy as np

def analyze_single_mask(mask_path):
    
    mask_obj = nib.load(mask_path)
    mask_data = mask_obj.get_fdata(dtype = np.float32).astype(np.uint8)
    
    total_voxels = mask_data.size
    total_slices = mask_data.shape[2]
    
    
    unique_classes, counts = np.unique(mask_data , return_counts=True)
    class_counts = {
        cls: count for cls , count in zip(unique_classes , counts)
    }
    
    bg_voxels = class_counts.get(0,0)
    vessel_voxels = class_counts.get(1,0)
    tumour_voxels = class_counts.get(2, 0)
    fg_voxels = vessel_voxels + tumour_voxels
    has_foreground_slice = np.any(mask_data > 0 , axis= (0 ,1))
    
    empty_slices = int(np.sum(~has_foreground_slice))
    non_empty_slices = int(np.sum(has_foreground_slice))
    
    
    report = {
        "total_voxels": total_voxels,
        "total_slices": total_slices,
        "bg_voxels": bg_voxels,
        "vessel_voxels": vessel_voxels,
        "tumour_voxels": tumour_voxels,
        "fg_voxels": fg_voxels,
        "bg_ratio": bg_voxels / total_voxels,
        "fg_ratio": fg_voxels / total_voxels,
        "empty_slices": empty_slices,
        "non_empty_slices": non_empty_slices,
        "empty_slice_ratio": empty_slices / total_slices,
    }
    
    return report



def scan_labels_directory(labels_dir):
    labels_path = Path(labels_dir)
    
    mask_files = sorted([
        f for f in labels_path.glob("*.nii*")
        if not f.name.startswith("._")
    ])
    
    if not mask_files:
        raise FileNotFoundError(f"No valid .nii/.nii.gz files found in: {labels_dir}")

    all_records = []


    for idx, file_path in enumerate(mask_files, start=1):
        patient_id = file_path.name.replace(".nii.gz", "").replace(".nii", "")
        
        
        patient_stats = analyze_single_mask(str(file_path))
        patient_stats["patient_id"] = patient_id
        
        all_records.append(patient_stats)
        
        
        print(f"[{idx}/{len(mask_files)}] Processed: {patient_id}")
        
    
    return all_records
        
        
def generate_dataset_report(all_records):
    # 1. Dataset-level aggregations (Raw sums)
    total_patients = len(all_records)
    total_voxels = sum(r["total_voxels"] for r in all_records)
    total_slices = sum(r["total_slices"] for r in all_records)

    total_bg = sum(r["bg_voxels"] for r in all_records)
    total_vessel = sum(r["vessel_voxels"] for r in all_records)
    total_tumour = sum(r["tumour_voxels"] for r in all_records)
    total_fg = sum(r["fg_voxels"] for r in all_records)

    total_empty_slices = sum(r["empty_slices"] for r in all_records)
    total_non_empty_slices = sum(r["non_empty_slices"] for r in all_records)

    # 2. Global percentage calculations
    bg_ratio_pct = (total_bg / total_voxels) * 100
    vessel_ratio_pct = (total_vessel / total_voxels) * 100
    tumour_ratio_pct = (total_tumour / total_voxels) * 100
    fg_ratio_pct = (total_fg / total_voxels) * 100
    empty_slice_pct = (total_empty_slices / total_slices) * 100

    # 3. Patient extremes (Min / Max edge cases)
    most_empty_patient = max(all_records, key=lambda x: x["empty_slice_ratio"])
    least_empty_patient = min(all_records, key=lambda x: x["empty_slice_ratio"])
    
    # 4. Print clean structured report
    print("\n" + "=" * 65)
    print("           DATASET CLASS DISTRIBUTION & IMBALANCE REPORT         ")
    print("=" * 65)
    print(f"Total Patients Analyzed     : {total_patients}")
    print(f"Total Slices Across Dataset : {total_slices:,}")
    print(f"Total Voxels Scanned        : {total_voxels:,}")
    print("-" * 65)
    print("VOXEL LEVEL DISTRIBUTION:")
    print(f" - Background (Class 0)     : {total_bg:,} ({bg_ratio_pct:.3f}%)")
    print(f" - Vessel     (Class 1)     : {total_vessel:,} ({vessel_ratio_pct:.3f}%)")
    print(f" - Tumour     (Class 2)     : {total_tumour:,} ({tumour_ratio_pct:.3f}%)")
    print(f" - Total Foreground (1 + 2) : {total_fg:,} ({fg_ratio_pct:.3f}%)")
    print(f" - Background-to-Foreground : {total_bg / max(1, total_fg):.1f} : 1")
    print("-" * 65)
    print("SLICE LEVEL DISTRIBUTION (Axial View):")
    print(f" - Empty Slices (Pure BG)   : {total_empty_slices:,} ({empty_slice_pct:.2f}%)")
    print(f" - Non-Empty Slices (Useful): {total_non_empty_slices:,} ({100 - empty_slice_pct:.2f}%)")
    print("-" * 65)
    print("PATIENT EXTREMES:")
    print(f" - Highest Empty Slices     : {most_empty_patient['patient_id']} "
          f"({most_empty_patient['empty_slice_ratio'] * 100:.1f}% empty)")
    print(f" - Lowest Empty Slices      : {least_empty_patient['patient_id']} "
          f"({least_empty_patient['empty_slice_ratio'] * 100:.1f}% empty)")
    print("=" * 65 + "\n")

    return {
        "total_patients": total_patients,
        "total_slices": total_slices,
        "bg_ratio_pct": bg_ratio_pct,
        "fg_ratio_pct": fg_ratio_pct,
        "vessel_ratio_pct": vessel_ratio_pct,
        "tumour_ratio_pct": tumour_ratio_pct,
        "empty_slice_pct": empty_slice_pct,
    }
    
def run_analysis(labels_dir):
    start_time = time.time()

    print(f"Scanning labels directory: {labels_dir}")
    all_records = scan_labels_directory(labels_dir)
    summary = generate_dataset_report(all_records)

    elapsed = time.time() - start_time
    print(f"Analysis completed successfully in {elapsed:.2f} seconds.")

    return all_records, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Analyze voxel and slice class distribution for HepaticVessel masks"
    )
    parser.add_argument(
        "--labels_dir",
        type=str,
        default="./dataset/HepaticVessel_Preprocessed_352/labelsTr",
        help="Path to labelsTr directory containing .nii.gz masks",
    )
    args = parser.parse_args()
    run_analysis(args.labels_dir)