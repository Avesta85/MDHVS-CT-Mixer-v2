import argparse
import os
import cv2 as cv
import nibabel as nib
import numpy as np
from tqdm import tqdm


def get_volume_bounding_box(ct_volume, padding=10):
    
    body_projection = (ct_volume > -500).any(axis=2).astype(np.uint8) * 255
    
    contours,_ = cv.findContours(
        body_projection , cv.RETR_EXTERNAL , cv.CHAIN_APPROX_SIMPLE
    )
    
    if not contours :
        
        return 0, 0, ct_volume.shape[0],ct_volume.shape[1]
    
    largest_contour = max(contours, key=cv.contourArea)
    x, y, w, h = cv.boundingRect(largest_contour)

    max_side = max(h, w)
    box_size = max_side + (2 * padding)

    center_x = x + (w // 2)
    center_y = y + (h // 2)
    
    x_min = max(0, center_x - (box_size // 2))
    y_min = max(0, center_y - (box_size // 2))
    x_max = min(ct_volume.shape[1], x_min + box_size)
    y_max = min(ct_volume.shape[0], y_min + box_size)
    
    x_min = max(0, x_max - box_size)
    y_min = max(0, y_max - box_size)

    return x_min, y_min, x_max, y_max


def process_single_slice(
    ct_slice , lbl_slice=None , bbox=None, target_size= (352, 352)
):
    x_min, y_min, x_max, y_max = bbox
    
    cropped_ct = ct_slice[y_min:y_max, x_min:x_max]
    
    resized_ct = cv.resize(
        cropped_ct, target_size, interpolation=cv.INTER_LINEAR
    )
    
    resized_lbl = None
    if lbl_slice is not None:
        cropped_lbl = lbl_slice[y_min:y_max, x_min:x_max]
        resized_lbl = cv.resize(
            cropped_lbl, target_size, interpolation=cv.INTER_NEAREST
        )

    return resized_ct, resized_lbl



def process_training_dataset(
    source_root , dest_root , target_size=(352,352),padding = 10
):
    images_in_dir = os.path.join(source_root, "imagesTr")
    labels_in_dir = os.path.join(source_root, "labelsTr")
    
    
    images_out_dir = os.path.join(dest_root, "imagesTr")
    labels_out_dir = os.path.join(dest_root, "labelsTr")
    
    os.makedirs(images_out_dir, exist_ok=True)
    os.makedirs(labels_out_dir, exist_ok=True)
    
    
    file_names = sorted(
        [
            f
            for f in os.listdir(images_in_dir)
            if f.endswith(".nii.gz") and not f.startswith("._")
        ]
    )
    
    print(f"Number of training samples: {len(file_names)}")
    
    for fname in tqdm(file_names , desc ="Processing Train"):
        img_path = os.path.join(images_in_dir , fname)
        lbl_path = os.path.join(labels_in_dir, fname)
        
        if not os.path.exists(lbl_path):
            print(f"could not find a match mask for {fname}")
            continue
        
        img_obj = nib.load(img_path)
        lbl_obj = nib.load(lbl_path)
        
        ct_volume = img_obj.get_fdata(dtype=np.float32)
        lbl_volume = lbl_obj.get_fdata(dtype=np.float32).astype(np.uint8)
        
        bbox = get_volume_bounding_box(ct_volume, padding=padding)
        
        num_slices = ct_volume.shape[2]
        
        new_ct_volume = np.zeros(
            (target_size[0], target_size[1], num_slices), dtype=np.float32
        )
        new_lbl_volume = np.zeros(
            (target_size[0], target_size[1], num_slices), dtype=np.uint8
        )
        
        for s in range(num_slices):
            res_ct,res_lbl = process_single_slice(
                ct_volume[: , : , s],
                lbl_volume[: , : , s],
                bbox= bbox,
                target_size=target_size
            )
            new_ct_volume[:, :, s] = res_ct
            new_lbl_volume[:, :, s] = res_lbl
            
        new_ct_volume = np.round(new_ct_volume).astype(np.int16)
        new_lbl_volume = new_lbl_volume.astype(np.uint8)

        # Update NIfTI headers to match data types and resampled XY physical spacing
        x_min, y_min, x_max, y_max = bbox
        crop_h = max(1, y_max - y_min)
        crop_w = max(1, x_max - x_min)
        orig_zooms = img_obj.header.get_zooms()
        new_zooms = (
            float(orig_zooms[0]) * (crop_h / float(target_size[1])),
            float(orig_zooms[1]) * (crop_w / float(target_size[0])),
            float(orig_zooms[2]),
        )

        img_header = img_obj.header.copy()
        img_header.set_data_dtype(np.int16)
        img_header.set_zooms(new_zooms)

        lbl_header = lbl_obj.header.copy()
        lbl_header.set_data_dtype(np.uint8)
        lbl_header.set_zooms(new_zooms)

        new_affine = img_obj.affine.copy()
        new_affine[:3, 0] *= crop_h / float(target_size[1])
        new_affine[:3, 1] *= crop_w / float(target_size[0])

        # Save compressed NIfTI files
        out_img_obj = nib.Nifti1Image(new_ct_volume, affine=new_affine, header=img_header)
        out_lbl_obj = nib.Nifti1Image(new_lbl_volume, affine=new_affine, header=lbl_header)

        nib.save(out_img_obj, os.path.join(images_out_dir, fname))
        nib.save(out_lbl_obj, os.path.join(labels_out_dir, fname))
        
def process_testing_dataset(
    source_root, dest_root, target_size=(352, 352), padding=10
):

    images_in_dir = os.path.join(source_root, "imagesTs")
    images_out_dir = os.path.join(dest_root, "imagesTs")

    os.makedirs(images_out_dir, exist_ok=True)

    file_names = sorted(
        [
            f
            for f in os.listdir(images_in_dir)
            if f.endswith(".nii.gz") and not f.startswith("._")
        ]
    )

    print(f"Number of testing samples: {len(file_names)}")

    for fname in tqdm(file_names, desc="Processing Test"):
        img_path = os.path.join(images_in_dir, fname)

        img_obj = nib.load(img_path)
        ct_volume = img_obj.get_fdata(dtype=np.float32)

        bbox = get_volume_bounding_box(ct_volume, padding=padding)
        num_slices = ct_volume.shape[2]

        new_ct_volume = np.zeros(
            (target_size[0], target_size[1], num_slices), dtype=np.float32
        )

        for s in range(num_slices):
            res_ct, _ = process_single_slice(
                ct_volume[:, :, s],
                lbl_slice=None,
                bbox=bbox,
                target_size=target_size,
            )
            new_ct_volume[:, :, s] = res_ct

        new_ct_volume = np.round(new_ct_volume).astype(np.int16)

        # Update NIfTI header and resampled XY physical spacing
        x_min, y_min, x_max, y_max = bbox
        crop_h = max(1, y_max - y_min)
        crop_w = max(1, x_max - x_min)
        orig_zooms = img_obj.header.get_zooms()
        new_zooms = (
            float(orig_zooms[0]) * (crop_h / float(target_size[1])),
            float(orig_zooms[1]) * (crop_w / float(target_size[0])),
            float(orig_zooms[2]),
        )

        img_header = img_obj.header.copy()
        img_header.set_data_dtype(np.int16)
        img_header.set_zooms(new_zooms)

        new_affine = img_obj.affine.copy()
        new_affine[:3, 0] *= crop_h / float(target_size[1])
        new_affine[:3, 1] *= crop_w / float(target_size[0])

        # Save compressed image
        out_img_obj = nib.Nifti1Image(new_ct_volume, affine=new_affine, header=img_header)
        nib.save(out_img_obj, os.path.join(images_out_dir, fname))
        
        
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Foreground body cropping and 352x352 slice resizing for MSD Task08 HepaticVessel"
    )
    parser.add_argument(
        "--source_root",
        type=str,
        default="./dataset/HepaticVessel",
        help="Path to raw MSD Task08_HepaticVessel directory",
    )
    parser.add_argument(
        "--dest_root",
        type=str,
        default="./dataset/HepaticVessel_Preprocessed_352",
        help="Output path for cropped and resized NIfTI volumes",
    )
    parser.add_argument(
        "--target_size",
        type=int,
        default=352,
        help="Target spatial resolution (H, W)",
    )
    parser.add_argument(
        "--padding",
        type=int,
        default=10,
        help="Bounding box padding in pixels",
    )
    args = parser.parse_args()

    target_hw = (args.target_size, args.target_size)

    process_training_dataset(
        source_root=args.source_root,
        dest_root=args.dest_root,
        target_size=target_hw,
        padding=args.padding,
    )

    process_testing_dataset(
        source_root=args.source_root,
        dest_root=args.dest_root,
        target_size=target_hw,
        padding=args.padding,
    )

    print(f"Preprocessing [crop {args.target_size}] finished.")