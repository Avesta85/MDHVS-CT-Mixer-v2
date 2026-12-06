import argparse
import logging
import os
import random
import sys
import nibabel as nib
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from medpy import metric
from scipy import ndimage
from tqdm import tqdm

from config import get_config
from dataloader.hv_dataloader import split_patient_files, window_and_normalize_ct
from networks.CTMixer.CTMixer import CTMixer


def parse_args():
    parser = argparse.ArgumentParser(description="CTMixer HepaticVessel Evaluation Pipeline")
    parser.add_argument(
        "--cfg",
        type=str,
        default="./configs/ctmixer.yaml",
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--root_path",
        type=str,
        default="./dataset/HepaticVessel_Preprocessed_352",
        help="Root directory of preprocessed dataset",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./outputs/CTMixer",
        help="Directory where checkpoints and logs are saved",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default=None,
        help="Path to specific checkpoint file (.pth). Defaults to best_model.pth in output_dir",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["val", "test"],
        help="'val' evaluates with ground truth; 'test' runs inference on imagesTs without masks",
    )
    parser.add_argument(
        "--save_nii",
        action="store_true",
        default=False,
        help="Whether to save 3D prediction volumes as .nii.gz",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default=None,
        help="Directory to save .nii.gz predictions. Defaults to output_dir/predictions_[split]",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size of 2.5D slices during volume inference",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--deterministic",
        type=int,
        default=1,
        help="Whether to enforce deterministic evaluation",
    )
    parser.add_argument(
        "--no_postproc",
        action="store_true",
        default=False,
        help="Disable 3D small connected-component false-positive filtering",
    )
    parser.add_argument(
        "--opts",
        help="Modify config options using 'KEY VALUE' pairs",
        default=None,
        nargs="+",
    )
    return parser.parse_args()


def set_seed(seed=1234, deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        cudnn.benchmark = False
        cudnn.deterministic = True
    else:
        cudnn.benchmark = True
        cudnn.deterministic = False


def compute_3d_dice(pred, gt, eps=1e-5):
    pred_bool = (pred > 0).astype(bool)
    gt_bool = (gt > 0).astype(bool)

    if not np.any(pred_bool) and not np.any(gt_bool):
        return 1.0
    if np.any(pred_bool) and not np.any(gt_bool):
        return 0.0
    if not np.any(pred_bool) and np.any(gt_bool):
        return 0.0

    intersection = np.logical_and(pred_bool, gt_bool).sum()
    cardinality = pred_bool.sum() + gt_bool.sum()
    return float((2.0 * intersection + eps) / (cardinality + eps))


def compute_3d_hd95(pred, gt, voxel_spacing=(1.0, 1.0, 1.0)):
    pred_bool = (pred > 0).astype(np.uint8)
    gt_bool = (gt > 0).astype(np.uint8)

    if pred_bool.sum() > 0 and gt_bool.sum() > 0:
        try:
            return float(metric.binary.hd95(pred_bool, gt_bool, voxelspacing=voxel_spacing))
        except Exception:
            return 0.0
    elif pred_bool.sum() > 0 and gt_bool.sum() == 0:
        return 50.0 
    else:
        return 0.0


def remove_small_3d_components(binary_mask, min_voxels):
    if min_voxels <= 0 or not np.any(binary_mask):
        return binary_mask
    structure = np.ones((3, 3, 3), dtype=np.int8)
    labeled, num_features = ndimage.label(binary_mask, structure=structure)
    if num_features == 0:
        return binary_mask
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    keep = counts >= min_voxels
    return keep[labeled]


def postprocess_prediction_volume(pred_vol, min_vessel_voxels=20, min_tumor_voxels=60):
    cleaned = np.zeros_like(pred_vol, dtype=np.uint8)
    vessel_clean = remove_small_3d_components(pred_vol == 1, min_voxels=min_vessel_voxels)
    tumor_clean = remove_small_3d_components(pred_vol == 2, min_voxels=min_tumor_voxels)
    cleaned[vessel_clean] = 1
    cleaned[tumor_clean] = 2
    return cleaned


def predict_volume_25d(model, img_vol, batch_size=16, device="cuda"):
    H, W, D = img_vol.shape
    pred_volume = np.zeros((H, W, D), dtype=np.uint8)

    slice_batches = []
    z_indices = []

    use_amp = device.type == "cuda"

    for z in range(D):
        z_prev = max(0, z - 1)
        z_curr = z
        z_next = min(D - 1, z + 1)

        slice_stack = np.stack(
            [img_vol[:, :, z_prev], img_vol[:, :, z_curr], img_vol[:, :, z_next]],
            axis=0,
        )
        slice_batches.append(slice_stack)
        z_indices.append(z)

        if len(slice_batches) == batch_size or z == D - 1:
            batch_tensor = torch.from_numpy(np.array(slice_batches)).float().to(device)

            with torch.no_grad():
                with torch.amp.autocast("cuda", enabled=use_amp):
                    out2, out3 = model(batch_tensor)
                    ensemble_pred = (out2 + out3) / 2.0
                    batch_preds = torch.argmax(ensemble_pred, dim=1).cpu().numpy().astype(np.uint8)

            for idx, orig_z in enumerate(z_indices):
                pred_volume[:, :, orig_z] = batch_preds[idx]

            slice_batches = []
            z_indices = []

    return pred_volume


def evaluate_dataset(args, config, model, device):
    root_path = config.DATA.ROOT_PATH

    if args.split == "val":
        _, val_records = split_patient_files(root_path, val_ratio=0.2, seed=config.SEED)
        image_paths = [r["image"] for r in val_records]
        label_paths = [r["label"] for r in val_records]
        logging.info(f"Loaded {len(image_paths)} validation patient volumes with ground truth.")
    else:
        images_ts_dir = os.path.join(root_path, "imagesTs")
        image_paths = sorted(
            [
                os.path.join(images_ts_dir, f)
                for f in os.listdir(images_ts_dir)
                if (f.endswith(".nii.gz") or f.endswith(".nii")) and not f.startswith("._")
            ]
        )
        label_paths = None
        logging.info(f"Loaded {len(image_paths)} test patient volumes from imagesTs (no ground truth).")

    if args.save_nii:
        save_dir = (
            args.save_dir
            if args.save_dir
            else os.path.join(args.output_dir, f"predictions_{args.split}")
        )
        os.makedirs(save_dir, exist_ok=True)
        logging.info(f"Predictions will be saved to: {save_dir}")
    else:
        save_dir = None

    model.eval()
    results = []

    for idx, img_path in enumerate(tqdm(image_paths, desc=f"Evaluating [{args.split}]")):
        case_name = os.path.basename(img_path).replace(".nii.gz", "").replace(".nii", "")
        img_nii = nib.load(img_path, mmap=False)
        raw_vol = img_nii.get_fdata(caching="unchanged", dtype=np.float32)
        img_vol = window_and_normalize_ct(
            raw_vol, hu_min=config.DATA.HU_MIN, hu_max=config.DATA.HU_MAX
        ).astype(np.float32)
        voxel_spacing = img_nii.header.get_zooms()[:3]

        pred_vol = predict_volume_25d(
            model=model,
            img_vol=img_vol,
            batch_size=args.batch_size,
            device=device,
        )
        if not args.no_postproc:
            pred_vol = postprocess_prediction_volume(pred_vol)

        if label_paths is not None:
            lbl_path = label_paths[idx]
            lbl_nii = nib.load(lbl_path, mmap=False)
            lbl_vol = np.rint(lbl_nii.get_fdata(caching="unchanged", dtype=np.float32)).astype(np.uint8)

            vessel_dice = compute_3d_dice(pred_vol == 1, lbl_vol == 1)
            vessel_hd95 = compute_3d_hd95(pred_vol == 1, lbl_vol == 1, voxel_spacing=voxel_spacing)

            tumor_dice = compute_3d_dice(pred_vol == 2, lbl_vol == 2)
            tumor_hd95 = compute_3d_hd95(pred_vol == 2, lbl_vol == 2, voxel_spacing=voxel_spacing)

            mean_dice = (vessel_dice + tumor_dice) / 2.0
            mean_hd95 = (vessel_hd95 + tumor_hd95) / 2.0

            results.append({
                "case": case_name,
                "vessel_dice": vessel_dice,
                "vessel_hd95": vessel_hd95,
                "tumor_dice": tumor_dice,
                "tumor_hd95": tumor_hd95,
                "mean_dice": mean_dice,
                "mean_hd95": mean_hd95,
            })

            logging.info(
                f"[{idx+1}/{len(image_paths)}] Case: {case_name:<15} | "
                f"Vessel Dice: {vessel_dice:.4f}, HD95: {vessel_hd95:6.2f} mm | "
                f"Tumor Dice: {tumor_dice:.4f}, HD95: {tumor_hd95:6.2f} mm | "
                f"Mean Dice: {mean_dice:.4f}"
            )

        if save_dir is not None:
            pred_nii = nib.Nifti1Image(pred_vol.astype(np.uint8), img_nii.affine, img_nii.header)
            save_path = os.path.join(save_dir, f"{case_name}_pred.nii.gz")
            nib.save(pred_nii, save_path)

    if results:
        avg_v_dice = np.mean([r["vessel_dice"] for r in results])
        avg_v_hd95 = np.mean([r["vessel_hd95"] for r in results])
        avg_t_dice = np.mean([r["tumor_dice"] for r in results])
        avg_t_hd95 = np.mean([r["tumor_hd95"] for r in results])
        overall_dice = np.mean([r["mean_dice"] for r in results])
        overall_hd95 = np.mean([r["mean_hd95"] for r in results])

        separator = "=" * 80
        summary_text = (
            f"\n{separator}\n"
            f"EVALUATION SUMMARY ({len(results)} Patient Volumes)\n"
            f"{separator}\n"
            f"Vessel (Class 1) -> Mean 3D Dice: {avg_v_dice*100:.2f}% | Mean HD95: {avg_v_hd95:.2f} mm\n"
            f"Tumor  (Class 2) -> Mean 3D Dice: {avg_t_dice*100:.2f}% | Mean HD95: {avg_t_hd95:.2f} mm\n"
            f"{separator}\n"
            f"OVERALL FOREGROUND -> Mean 3D Dice: {overall_dice*100:.2f}% | Mean HD95: {overall_hd95:.2f} mm\n"
            f"{separator}\n"
        )
        logging.info(summary_text)


def load_model_weights(model, ckpt_path, device):
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found at: {ckpt_path}")

    logging.info(f"Loading checkpoint from: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        epoch_info = checkpoint.get("epoch", "unknown")
        best_val = checkpoint.get("best_val_dice", "unknown")
        logging.info(f"Loaded full checkpoint (epoch: {epoch_info}, best_val_dice: {best_val})")
    elif isinstance(checkpoint, dict) and "model_state" in checkpoint:
        state_dict = checkpoint["model_state"]
    elif isinstance(checkpoint, dict):
        state_dict = checkpoint
    else:
        raise TypeError("Unexpected checkpoint format")

    cleaned_state_dict = {}
    for k, v in state_dict.items():
        name = k[7:] if k.startswith("module.") else k
        cleaned_state_dict[name] = v

    msg = model.load_state_dict(cleaned_state_dict, strict=True)
    logging.info(f"Model state successfully loaded: {msg}")


def main():
    args = parse_args()
    config = get_config(args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed=args.seed, deterministic=bool(args.deterministic))

    log_dir = os.path.join(args.output_dir, "test_log")
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"eval_{args.split}.txt")

    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format="[%(asctime)s.%(msecs)03d] %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(f"Starting Evaluation on device: {device}")

    ckpt_path = args.ckpt
    if not ckpt_path:
        ckpt_path = os.path.join(args.output_dir, "best_model.pth")
        if not os.path.isfile(ckpt_path):
            ckpt_path = os.path.join(args.output_dir, "latest_checkpoint.pth")

    model = CTMixer(
        config=config,
        img_size=config.DATA.IMG_SIZE,
        num_classes=config.MODEL.NUM_CLASSES,
        pretrained_backbone=False,
    ).to(device)

    load_model_weights(model, ckpt_path, device)
    evaluate_dataset(args, config, model, device)


if __name__ == "__main__":
    main()