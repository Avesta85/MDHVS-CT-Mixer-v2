import os
import gc
import sys
import time
import math
import random
import logging
import cv2
import numpy as np
import albumentations as A
import torch
import torch.optim as optim
from tensorboardX import SummaryWriter

from utils import CompoundLoss, mask_to_color
from dataloader.hv_dataloader import build_dataloaders


def build_train_transform():
    spatial_aug = A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Rotate(
                limit=15,
                interpolation=cv2.INTER_LINEAR,
                border_mode=cv2.BORDER_REFLECT_101,
                p=0.5,
            ),
        ]
    )

    def _transform(image, mask):
        out = spatial_aug(image=image, mask=mask)
        img_aug, mask_aug = out["image"], out["mask"]

        if random.random() < 0.3:
            scale = random.uniform(0.9, 1.1)
            shift = random.uniform(-0.04, 0.04)
            img_aug = img_aug * scale + shift

        if random.random() < 0.3:
            img_std = float(np.std(img_aug))
            if img_std > 1e-6:
                noise = np.random.normal(
                    0.0, 0.02 * img_std, size=img_aug.shape
                ).astype(np.float32)
                img_aug = img_aug + noise

        img_aug = np.clip(img_aug, 0.0, 1.0).astype(np.float32)
        return {"image": img_aug, "mask": mask_aug}

    return _transform


def setup_logger(snapshot_path):
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    if logger.hasHandlers():
        logger.handlers.clear()

    formatter = logging.Formatter("[%(asctime)s.%(msecs)03d] %(message)s", datefmt="%H:%M:%S")

    file_handler = logging.FileHandler(os.path.join(snapshot_path, "log.txt"))
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)


def trainer_hepaticvessel(model, config):
    snapshot_path = config.OUTPUT_DIR
    os.makedirs(snapshot_path, exist_ok=True)
    setup_logger(snapshot_path)
    logging.info(str(config))

    device = next(model.parameters()).device
    use_amp = device.type == "cuda"
    if use_amp:
        logging.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        logging.warning("WARNING: CUDA is NOT available! Running on CPU!")

    train_transform = build_train_transform()
    manifest_path = os.path.join(snapshot_path, "split_manifest.json")
    train_loader, val_loader = build_dataloaders(
        dataset_root=config.DATA.ROOT_PATH,
        batch_size=config.DATA.BATCH_SIZE,
        num_workers=config.DATA.NUM_WORKERS,
        mode=config.DATA.MODE,
        img_size=config.DATA.IMG_SIZE,
        val_ratio=config.DATA.VAL_RATIO,
        test_ratio=config.DATA.TEST_RATIO,
        seed=config.SEED,
        hu_min=config.DATA.HU_MIN,
        hu_max=config.DATA.HU_MAX,
        train_transform=train_transform,
        manifest_path=manifest_path,
    )

    criterion = CompoundLoss(
        n_classes=config.MODEL.NUM_CLASSES,
        weights=config.LOSS.CLASS_WEIGHTS,
        alpha=config.LOSS.ALPHA,
        beta=config.LOSS.BETA,
    ).to(device)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.TRAIN.BASE_LR,
        betas=config.TRAIN.OPTIMIZER.BETAS,
        eps=config.TRAIN.OPTIMIZER.EPS,
        weight_decay=config.TRAIN.WEIGHT_DECAY,
    )

    scaler = torch.amp.GradScaler("cuda", init_scale=16384.0, enabled=use_amp)

    max_epoch = config.TRAIN.EPOCHS
    num_batches = len(train_loader)
    max_iterations = max_epoch * num_batches
    base_lr = config.TRAIN.BASE_LR
    min_lr = config.TRAIN.MIN_LR

    start_epoch = 0
    iter_num = 0
    schedule_start_iter = 0
    best_val_dice = 0.0

    if config.MODEL.RESUME and os.path.isfile(config.MODEL.RESUME):
        logging.info(f"Loading checkpoint from {config.MODEL.RESUME}")
        checkpoint = torch.load(config.MODEL.RESUME, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        for parm_g in optimizer.param_groups:
            parm_g["weight_decay"] = config.TRAIN.WEIGHT_DECAY

        if "scaler_state_dict" in checkpoint and use_amp:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])

        start_epoch = checkpoint["epoch"] + 1
        iter_num = checkpoint.get("iter_num", start_epoch * num_batches)

        prev_start = checkpoint.get("schedule_start_iter", None)
        prev_end = checkpoint.get("schedule_end_iter", None)
        prev_base_lr = checkpoint.get("schedule_base_lr", None)

        is_seamless_resume = (
            prev_start is not None
            and prev_end is not None
            and prev_base_lr is not None
            and iter_num < prev_end
            and max_iterations == prev_end
            and abs(base_lr - prev_base_lr) < 1e-9
        )

        if is_seamless_resume:
            schedule_start_iter = prev_start
            lr_mode_msg = (
                f"continuing interrupted schedule [{schedule_start_iter} -> {max_iterations}]"
            )
        else:
            schedule_start_iter = iter_num
            lr_mode_msg = (
                f"starting NEW Warmup+Cosine stage [{schedule_start_iter} -> {max_iterations}] "
                f"with base_lr={base_lr:.2e}"
            )

        best_val_dice = checkpoint.get("best_val_fg_dice", 0.0)

        del checkpoint
        gc.collect()
        if use_amp:
            torch.cuda.empty_cache()

        logging.info(
            f"Resumed from epoch {start_epoch} ({lr_mode_msg}) | "
            f"best_val_fg_dice: {best_val_dice:.4f}"
        )

    if start_epoch >= max_epoch:
        logging.warning(
            f"Checkpoint already reached epoch {start_epoch} (>= target EPOCHS={max_epoch}). "
            f"Increase --epochs (e.g., --epochs {start_epoch + 20}) to train further!"
        )
        return "Already reached max_epoch!"

    writer = SummaryWriter(os.path.join(snapshot_path, "log"))
    total_sched_iters = max(1, max_iterations - schedule_start_iter)
    warmup_iters = config.TRAIN.WARMUP_EPOCHS * num_batches
    ds_weights = config.LOSS.DEEP_SUPERVISION_WEIGHTS
    ds_weight_sum = max(1e-6, float(sum(ds_weights)))

    logging.info(
        f"{num_batches} iterations per epoch | {max_iterations} max iterations | "
        f"sched_iters: {total_sched_iters} (warmup: {warmup_iters})"
    )
    sys.stdout.flush()

    for epoch_num in range(start_epoch, max_epoch):
        model.train()
        epoch_loss = torch.zeros(1, device=device)
        epoch_start_time = time.time()

        for i_batch, sampled_batch in enumerate(train_loader):
            rel_iter = max(0, iter_num - schedule_start_iter)
            if warmup_iters > 0 and rel_iter < warmup_iters:
                lr_ = min_lr + (base_lr - min_lr) * (rel_iter / warmup_iters)
            else:
                cosine_iters = max(1, total_sched_iters - warmup_iters)
                progress = min(1.0, max(0.0, (rel_iter - warmup_iters) / cosine_iters))
                lr_ = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))

            for param_group in optimizer.param_groups:
                param_group["lr"] = lr_

            image_batch = sampled_batch["image"].to(device, non_blocking=True)
            mask_batch = sampled_batch["mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                out2, out3, out4, out5 = model(image_batch)

            loss2, ce2, dice2, fg_dice2 = criterion(out2.float(), mask_batch)
            loss3, _, _, _ = criterion(out3.float(), mask_batch)
            loss4, _, _, _ = criterion(out4.float(), mask_batch)
            loss5, _, _, _ = criterion(out5.float(), mask_batch)

            # out5 is FIBlock2 (stride 4) and out4 is FIBlock1 (stride 8)
            loss = (
                ds_weights[0] * loss2
                + ds_weights[1] * loss3
                + ds_weights[2] * loss5
                + ds_weights[3] * loss4
            ) / ds_weight_sum

            if not torch.isfinite(loss):
                logging.warning(
                    f"Warning: Non-finite loss at Epoch {epoch_num + 1} Iter {i_batch + 1}; skipping step."
                )
                optimizer.zero_grad(set_to_none=True)
                iter_num += 1
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=config.TRAIN.CLIP_GRAD
            )
            scaler.step(optimizer)
            scaler.update()

            iter_num += 1
            epoch_loss += loss.detach()

            if i_batch == 0 or (i_batch + 1) % 100 == 0 or (i_batch + 1) == num_batches:
                loss_val = loss.item()
                v_dice = fg_dice2[0].item()
                t_dice = fg_dice2[1].item()
                has_t = bool((mask_batch == 2).any().item())
                t_str = f"{t_dice:.4f}" if has_t else "empty"
                elapsed = time.time() - epoch_start_time

                writer.add_scalar("train/lr", lr_, iter_num)
                writer.add_scalar("train/total_loss", loss_val, iter_num)
                writer.add_scalar("train/vessel_dice", v_dice, iter_num)
                if has_t:
                    writer.add_scalar("train/tumor_dice", t_dice, iter_num)

                logging.info(
                    f"Epoch [{epoch_num + 1}/{max_epoch}] | "
                    f"Iter [{i_batch + 1}/{num_batches}] ({elapsed:.1f}s) | "
                    f"Loss: {loss_val:.4f} | Vessel: {v_dice:.4f} | Tumor: {t_str}"
                )
                sys.stdout.flush()

            if iter_num % 300 == 0:
                with torch.no_grad():
                    img_vis = image_batch[0, 1:2, :, :].detach().cpu()
                    img_vis = (img_vis - img_vis.min()) / (
                        img_vis.max() - img_vis.min() + 1e-8
                    )
                    writer.add_image("train/Image", img_vis, iter_num)

                    pred_mask = torch.argmax(
                        torch.softmax(out2[0].detach(), dim=0), dim=0
                    )
                    writer.add_image(
                        "train/Prediction", mask_to_color(pred_mask).cpu(), iter_num
                    )
                    writer.add_image(
                        "train/GroundTruth",
                        mask_to_color(mask_batch[0]).cpu(),
                        iter_num,
                    )

        avg_epoch_loss = (epoch_loss / num_batches).item()

        model.eval()
        val_loss_sum = torch.zeros(1, device=device)
        # Per-patient 3D voxel accumulators: cid -> [v_inter, v_pred, v_gt, t_inter, t_pred, t_gt]
        patient_3d_counts = {}

        with torch.no_grad():
            for val_batch in val_loader:
                val_img = val_batch["image"].to(device, non_blocking=True)
                val_mask = val_batch["mask"].to(device, non_blocking=True)
                case_ids = val_batch["case_id"]

                with torch.amp.autocast("cuda", enabled=use_amp):
                    pred0, pred1 = model(val_img)

                ensemble_logits = 0.5 * (pred0.float() + pred1.float())
                v_loss, _, _, _ = criterion(ensemble_logits, val_mask)

                val_loss_sum += v_loss.detach()

                val_preds = torch.argmax(ensemble_logits, dim=1)

                pred_v = val_preds == 1
                gt_v = val_mask == 1
                v_inter_b = (pred_v & gt_v).sum(dim=(1, 2)).cpu().tolist()
                v_pred_b = pred_v.sum(dim=(1, 2)).cpu().tolist()
                v_gt_b = gt_v.sum(dim=(1, 2)).cpu().tolist()

                pred_t = val_preds == 2
                gt_t = val_mask == 2
                t_inter_b = (pred_t & gt_t).sum(dim=(1, 2)).cpu().tolist()
                t_pred_b = pred_t.sum(dim=(1, 2)).cpu().tolist()
                t_gt_b = gt_t.sum(dim=(1, 2)).cpu().tolist()

                for b_idx, cid in enumerate(case_ids):
                    acc = patient_3d_counts.get(cid)
                    if acc is None:
                        patient_3d_counts[cid] = [
                            v_inter_b[b_idx],
                            v_pred_b[b_idx],
                            v_gt_b[b_idx],
                            t_inter_b[b_idx],
                            t_pred_b[b_idx],
                            t_gt_b[b_idx],
                        ]
                    else:
                        acc[0] += v_inter_b[b_idx]
                        acc[1] += v_pred_b[b_idx]
                        acc[2] += v_gt_b[b_idx]
                        acc[3] += t_inter_b[b_idx]
                        acc[4] += t_pred_b[b_idx]
                        acc[5] += t_gt_b[b_idx]

        def _exact_3d_dice(inter, p_sum, g_sum):
            if p_sum == 0 and g_sum == 0:
                return 1.0
            if p_sum == 0 or g_sum == 0:
                return 0.0
            return (2.0 * inter) / (p_sum + g_sum)

        num_val = max(1, len(val_loader))
        mean_val_loss = (val_loss_sum / num_val).item()
        vessel_3d_dices = [_exact_3d_dice(c[0], c[1], c[2]) for c in patient_3d_counts.values()]
        tumor_3d_dices = [_exact_3d_dice(c[3], c[4], c[5]) for c in patient_3d_counts.values()]
        mean_val_vessel = float(np.mean(vessel_3d_dices)) if vessel_3d_dices else 0.0
        mean_val_tumor = float(np.mean(tumor_3d_dices)) if tumor_3d_dices else 0.0
        mean_val_fg = 0.5 * (mean_val_vessel + mean_val_tumor)

        writer.add_scalar("val/loss", mean_val_loss, epoch_num + 1)
        writer.add_scalar("val/vessel_3d_dice", mean_val_vessel, epoch_num + 1)
        writer.add_scalar("val/tumor_3d_dice", mean_val_tumor, epoch_num + 1)
        writer.add_scalar("val/mean_fg_3d_dice", mean_val_fg, epoch_num + 1)

        total_epoch_time = (time.time() - epoch_start_time) / 60.0
        logging.info(
            f"==> Epoch [{epoch_num + 1}/{max_epoch}] ({total_epoch_time:.1f} min) | "
            f"Train Loss: {avg_epoch_loss:.4f} | "
            f"Val Loss: {mean_val_loss:.4f} | "
            f"Val 3D Vessel Dice: {mean_val_vessel:.4f} | "
            f"Val 3D Tumor Dice: {mean_val_tumor:.4f} | "
            f"Val 3D Mean FG: {mean_val_fg:.4f}"
        )
        sys.stdout.flush()

        checkpoint_payload = {
            "epoch": epoch_num,
            "iter_num": iter_num,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_val_fg_dice": best_val_dice,
            "best_val_dice": best_val_dice,
            "schedule_start_iter": schedule_start_iter,
            "schedule_end_iter": max_iterations,
            "schedule_base_lr": base_lr,
        }

        if mean_val_fg > best_val_dice:
            best_val_dice = mean_val_fg
            checkpoint_payload["best_val_fg_dice"] = best_val_dice
            checkpoint_payload["best_val_dice"] = best_val_dice
            best_path = os.path.join(snapshot_path, "best_model.pth")
            torch.save(checkpoint_payload, best_path)
            logging.info(
                f"--> New best model saved! Mean FG Dice: {best_val_dice:.4f} "
                f"(Vessel: {mean_val_vessel:.4f}, Tumor: {mean_val_tumor:.4f})"
            )

        if math.isfinite(avg_epoch_loss) and math.isfinite(mean_val_loss):
            latest_path = os.path.join(snapshot_path, "latest_checkpoint.pth")
            torch.save(checkpoint_payload, latest_path)

            if (epoch_num + 1) % config.SAVE_FREQ == 0:
                periodic_path = os.path.join(
                    snapshot_path, f"epoch_{epoch_num + 1}.pth"
                )
                torch.save(checkpoint_payload, periodic_path)
        else:
            logging.warning(
                "Skipping latest_checkpoint.pth save due to non-finite epoch loss!"
            )

    writer.close()
    return "Training Finished!"