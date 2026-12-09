import argparse
import csv
import json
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
    parser = argparse.ArgumentParser(
        description="Official MSD-Compliant 3D Evaluation Pipeline for CTMixer (HepaticVessel)"
    )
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
        default="test",
        choices=["test", "val", "unlabeled_ts"],
        help=(
            "'test' evaluates locked 20% held-out patients (unseen during training & model selection); "
            "'val' evaluates 10% validation patients; "
            "'unlabeled_ts' runs inference on official imagesTs without ground truth"
        ),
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
        help="Random seed for patient split reproducibility",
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
        help="Save raw predictions when --save_nii is used instead of 3D CC-cleaned predictions",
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


def compute_3d_dice(pred, gt):
    """Exact 3D Sorensen-Dice Coefficient (official MSD & MONAI convention)."""
    pred_bool = np.asarray(pred, dtype=bool)
    gt_bool = np.asarray(gt, dtype=bool)
    p_sum = int(pred_bool.sum())
    g_sum = int(gt_bool.sum())

    if p_sum == 0 and g_sum == 0:
        return 1.0
    if p_sum == 0 or g_sum == 0:
        return 0.0

    intersection = int(np.logical_and(pred_bool, gt_bool).sum())
    return float((2.0 * intersection) / (p_sum + g_sum))


def compute_3d_iou(pred, gt):
    """Exact 3D Intersection-over-Union / Jaccard Index."""
    pred_bool = np.asarray(pred, dtype=bool)
    gt_bool = np.asarray(gt, dtype=bool)
    p_sum = int(pred_bool.sum())
    g_sum = int(gt_bool.sum())

    if p_sum == 0 and g_sum == 0:
        return 1.0
    if p_sum == 0 or g_sum == 0:
        return 0.0

    intersection = int(np.logical_and(pred_bool, gt_bool).sum())
    union = p_sum + g_sum - intersection
    return float(intersection / union)


def compute_3d_nsd(pred, gt, voxel_spacing=(1.0, 1.0, 1.0), tolerance_mm=2.0):
    """
    Official Medical Segmentation Decathlon 3D Normalized Surface Dice (NSD)
    computed via exact 3D Euclidean Distance Transform in physical millimeters.
    """
    pred_bool = np.asarray(pred, dtype=bool)
    gt_bool = np.asarray(gt, dtype=bool)
    p_sum = int(pred_bool.sum())
    g_sum = int(gt_bool.sum())

    if p_sum == 0 and g_sum == 0:
        return 1.0
    if p_sum == 0 or g_sum == 0:
        return 0.0

    border_pred = pred_bool ^ ndimage.binary_erosion(pred_bool)
    border_gt = gt_bool ^ ndimage.binary_erosion(gt_bool)

    n_pred = int(border_pred.sum())
    n_gt = int(border_gt.sum())
    if n_pred + n_gt == 0:
        return 1.0

    dt_gt = ndimage.distance_transform_edt(~border_gt, sampling=voxel_spacing)
    dt_pred = ndimage.distance_transform_edt(~border_pred, sampling=voxel_spacing)

    within_tol = int(np.sum(dt_gt[border_pred] <= tolerance_mm)) + int(
        np.sum(dt_pred[border_gt] <= tolerance_mm)
    )
    return float(within_tol / (n_pred + n_gt))


def compute_3d_hd95(pred, gt, voxel_spacing=(1.0, 1.0, 1.0)):
    """
    Returns (hd95_valid_or_nan, hd95_penalized_mm):
    - hd95_valid_or_nan: MONAI convention (NaN if either mask is empty while the other is non-empty; 0.0 if both empty).
    - hd95_penalized_mm: Challenge leaderboard convention (3D physical volume diagonal penalty in mm for BOTH FP and FN).
    """
    pred_bin = np.asarray(pred, dtype=np.uint8)
    gt_bin = np.asarray(gt, dtype=np.uint8)
    p_sum = int(pred_bin.sum())
    g_sum = int(gt_bin.sum())

    if p_sum > 0 and g_sum > 0:
        val = float(metric.binary.hd95(pred_bin, gt_bin, voxelspacing=voxel_spacing))
        return val, val
    if p_sum == 0 and g_sum == 0:
        return 0.0, 0.0

    diag_mm = float(
        np.sqrt(
            sum((dim * float(sp)) ** 2 for dim, sp in zip(pred_bin.shape, voxel_spacing))
        )
    )
    return float("nan"), diag_mm


def evaluate_single_volume(pred_vol, lbl_vol, voxel_spacing):
    v_pred, v_gt = (pred_vol == 1), (lbl_vol == 1)
    t_pred, t_gt = (pred_vol == 2), (lbl_vol == 2)

    v_dice = compute_3d_dice(v_pred, v_gt)
    v_iou = compute_3d_iou(v_pred, v_gt)
    v_nsd_2mm = compute_3d_nsd(v_pred, v_gt, voxel_spacing=voxel_spacing, tolerance_mm=2.0)
    v_hd95_valid, v_hd95_pen = compute_3d_hd95(v_pred, v_gt, voxel_spacing=voxel_spacing)

    t_dice = compute_3d_dice(t_pred, t_gt)
    t_iou = compute_3d_iou(t_pred, t_gt)
    t_nsd_2mm = compute_3d_nsd(t_pred, t_gt, voxel_spacing=voxel_spacing, tolerance_mm=2.0)
    t_hd95_valid, t_hd95_pen = compute_3d_hd95(t_pred, t_gt, voxel_spacing=voxel_spacing)

    mean_dice = 0.5 * (v_dice + t_dice)
    mean_iou = 0.5 * (v_iou + t_iou)
    mean_nsd = 0.5 * (v_nsd_2mm + t_nsd_2mm)
    mean_hd95_pen = 0.5 * (v_hd95_pen + t_hd95_pen)
    if not np.isnan(v_hd95_valid) and not np.isnan(t_hd95_valid):
        mean_hd95_valid = 0.5 * (v_hd95_valid + t_hd95_valid)
    else:
        mean_hd95_valid = float("nan")

    return {
        "vessel_dice": v_dice,
        "vessel_iou": v_iou,
        "vessel_nsd_2mm": v_nsd_2mm,
        "vessel_hd95_valid": v_hd95_valid,
        "vessel_hd95_penalized": v_hd95_pen,
        "tumor_dice": t_dice,
        "tumor_iou": t_iou,
        "tumor_nsd_2mm": t_nsd_2mm,
        "tumor_hd95_valid": t_hd95_valid,
        "tumor_hd95_penalized": t_hd95_pen,
        "mean_dice": mean_dice,
        "mean_iou": mean_iou,
        "mean_nsd_2mm": mean_nsd,
        "mean_hd95_valid": mean_hd95_valid,
        "mean_hd95_penalized": mean_hd95_pen,
    }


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
                ensemble_pred = 0.5 * (out2.float() + out3.float())
                batch_preds = torch.argmax(ensemble_pred, dim=1).cpu().numpy().astype(np.uint8)

            for idx, orig_z in enumerate(z_indices):
                pred_volume[:, :, orig_z] = batch_preds[idx]

            slice_batches = []
            z_indices = []

    return pred_volume


def _summarize_records(records):
    def _stat(key):
        vals = np.array([r[key] for r in records], dtype=np.float64)
        valid = vals[~np.isnan(vals)]
        if len(valid) == 0:
            return {"mean": None, "std": None, "median": None, "q25": None, "q75": None, "valid_count": 0}
        return {
            "mean": float(np.mean(valid)),
            "std": float(np.std(valid)),
            "median": float(np.median(valid)),
            "q25": float(np.percentile(valid, 25)),
            "q75": float(np.percentile(valid, 75)),
            "valid_count": int(len(valid)),
        }

    keys = [
        "vessel_dice", "vessel_iou", "vessel_nsd_2mm", "vessel_hd95_valid", "vessel_hd95_penalized",
        "tumor_dice", "tumor_iou", "tumor_nsd_2mm", "tumor_hd95_valid", "tumor_hd95_penalized",
        "mean_dice", "mean_iou", "mean_nsd_2mm", "mean_hd95_valid", "mean_hd95_penalized",
    ]
    return {k: _stat(k) for k in keys}


def _format_summary_block(title, summary, total_cases):
    def _pct(k):
        m = summary[k]["mean"]
        s = summary[k]["std"]
        return f"{m * 100:6.2f}% ± {s * 100:5.2f}%" if m is not None else "   N/A"

    def _mm(k):
        m = summary[k]["mean"]
        med = summary[k]["median"]
        vc = summary[k]["valid_count"]
        if m is None:
            return "N/A"
        return f"{m:6.2f} mm (median {med:5.2f} mm, n={vc}/{total_cases})"

    sep = "-" * 96
    return (
        f"{title}\n{sep}\n"
        f"Vessel (Class 1) -> 3D Dice: {_pct('vessel_dice')} | IoU: {_pct('vessel_iou')} | "
        f"NSD@2mm: {_pct('vessel_nsd_2mm')}\n"
        f"                    HD95 (Valid/MONAI): {_mm('vessel_hd95_valid')} | "
        f"HD95 (Penalized): {summary['vessel_hd95_penalized']['mean']:6.2f} mm\n"
        f"Tumor  (Class 2) -> 3D Dice: {_pct('tumor_dice')} | IoU: {_pct('tumor_iou')} | "
        f"NSD@2mm: {_pct('tumor_nsd_2mm')}\n"
        f"                    HD95 (Valid/MONAI): {_mm('tumor_hd95_valid')} | "
        f"HD95 (Penalized): {summary['tumor_hd95_penalized']['mean']:6.2f} mm\n"
        f"OVERALL FG MEAN  -> 3D Dice: {_pct('mean_dice')} | IoU: {_pct('mean_iou')} | "
        f"NSD@2mm: {_pct('mean_nsd_2mm')} | HD95 (Penalized): {summary['mean_hd95_penalized']['mean']:6.2f} mm\n"
    )


def evaluate_dataset(args, config, model, device, ckpt_path):
    root_path = config.DATA.ROOT_PATH

    if args.split in ("test", "val"):
        _, val_records, test_records = split_patient_files(
            root_path,
            val_ratio=config.DATA.VAL_RATIO,
            test_ratio=config.DATA.TEST_RATIO,
            seed=config.SEED,
        )
        chosen = test_records if args.split == "test" else val_records
        image_paths = [r["image"] for r in chosen]
        label_paths = [r["label"] for r in chosen]
        logging.info(
            f"Loaded {len(image_paths)} [{args.split.upper()}] patient volumes with ground truth "
            f"(seed={config.SEED})."
        )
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
        logging.info(f"Loaded {len(image_paths)} unlabeled official test volumes from imagesTs.")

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
    raw_results = []
    post_results = []

    for idx, img_path in enumerate(tqdm(image_paths, desc=f"Evaluating [{args.split}]")):
        case_name = os.path.basename(img_path).replace(".nii.gz", "").replace(".nii", "")
        img_nii = nib.load(img_path, mmap=False)
        raw_vol = img_nii.get_fdata(caching="unchanged", dtype=np.float32)
        img_vol = window_and_normalize_ct(
            raw_vol, hu_min=config.DATA.HU_MIN, hu_max=config.DATA.HU_MAX
        ).astype(np.float32)
        voxel_spacing = tuple(float(s) for s in img_nii.header.get_zooms()[:3])

        pred_raw = predict_volume_25d(
            model=model,
            img_vol=img_vol,
            batch_size=args.batch_size,
            device=device,
        )
        pred_post = postprocess_prediction_volume(pred_raw)

        if label_paths is not None:
            lbl_path = label_paths[idx]
            lbl_nii = nib.load(lbl_path, mmap=False)
            lbl_vol = np.rint(lbl_nii.get_fdata(caching="unchanged", dtype=np.float32)).astype(np.uint8)

            m_raw = evaluate_single_volume(pred_raw, lbl_vol, voxel_spacing)
            m_raw["case"] = case_name
            raw_results.append(m_raw)

            m_post = evaluate_single_volume(pred_post, lbl_vol, voxel_spacing)
            m_post["case"] = case_name
            post_results.append(m_post)

            logging.info(
                f"[{idx + 1:02d}/{len(image_paths)}] {case_name:<18} | "
                f"RAW Dice (V/T/Mean): {m_raw['vessel_dice']:.4f} / {m_raw['tumor_dice']:.4f} / {m_raw['mean_dice']:.4f} | "
                f"POST Dice: {m_post['mean_dice']:.4f} | "
                f"NSD@2mm: {m_post['mean_nsd_2mm']:.4f}"
            )

        if save_dir is not None:
            vol_to_save = pred_raw if args.no_postproc else pred_post
            pred_nii = nib.Nifti1Image(vol_to_save.astype(np.uint8), img_nii.affine, img_nii.header)
            save_path = os.path.join(save_dir, f"{case_name}_pred.nii.gz")
            nib.save(pred_nii, save_path)

    if raw_results:
        n_cases = len(raw_results)
        raw_summary = _summarize_records(raw_results)
        post_summary = _summarize_records(post_results)

        sep = "=" * 96
        report = (
            f"\n{sep}\n"
            f"MSD TASK08 HEPATICVESSEL 3D EVALUATION REPORT | Split: {args.split.upper()} ({n_cases} Patients)\n"
            f"Checkpoint: {ckpt_path}\n"
            f"{sep}\n"
            + _format_summary_block("[A] RAW NEURAL NETWORK OUTPUT (No Post-Processing)", raw_summary, n_cases)
            + f"{sep}\n"
            + _format_summary_block("[B] + 3D CONNECTED-COMPONENT POST-PROCESSING", post_summary, n_cases)
            + f"{sep}\n"
        )
        logging.info(report)

        log_dir = os.path.join(args.output_dir, "test_log")
        os.makedirs(log_dir, exist_ok=True)
        csv_path = os.path.join(log_dir, f"eval_{args.split}_metrics.csv")
        json_path = os.path.join(log_dir, f"eval_{args.split}_summary.json")

        fieldnames = ["case"] + [k for k in raw_results[0].keys() if k != "case"]
        with open(csv_path, "w", newline="", encoding="utf-8") as cf:
            writer = csv.DictWriter(cf, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(raw_results)

        with open(json_path, "w", encoding="utf-8") as jf:
            json.dump(
                {
                    "split": args.split,
                    "seed": config.SEED,
                    "num_volumes": n_cases,
                    "checkpoint": ckpt_path,
                    "raw_model_metrics": raw_summary,
                    "postprocessed_metrics": post_summary,
                },
                jf,
                indent=2,
            )
        logging.info(f"Saved per-patient raw CSV to {csv_path} and full JSON summary to {json_path}")


def load_model_weights(model, ckpt_path, device):
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found at: {ckpt_path}")

    logging.info(f"Loading checkpoint from: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        epoch_info = checkpoint.get("epoch", "unknown")
        best_val = checkpoint.get("best_val_fg_dice", checkpoint.get("best_val_dice", "unknown"))
        logging.info(f"Loaded full checkpoint (epoch_idx: {epoch_info}, best_val_3d_dice: {best_val})")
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
    set_seed(seed=config.SEED, deterministic=bool(args.deterministic))

    log_dir = os.path.join(args.output_dir, "test_log")
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"eval_{args.split}.txt")

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    if logger.hasHandlers():
        logger.handlers.clear()
    formatter = logging.Formatter("[%(asctime)s.%(msecs)03d] %(message)s", datefmt="%H:%M:%S")
    fh = logging.FileHandler(log_file)
    fh.setFormatter(formatter)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)
    logger.addHandler(fh)
    logger.addHandler(sh)

    logging.info(f"Starting Official 3D Evaluation on device: {device} | Split: {args.split}")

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
    evaluate_dataset(args, config, model, device, ckpt_path)


if __name__ == "__main__":
    main()
