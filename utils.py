import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from medpy import metric
from scipy.ndimage import zoom


class ForegroundDiceLoss(nn.Module):
    def __init__(self, n_classes=3, smooth=1e-5):
        super().__init__()
        self.n_classes = n_classes
        self.smooth = smooth

    def _one_hot_encoder(self, input_tensor):
        return (
            F.one_hot(input_tensor.long(), num_classes=self.n_classes)
            .permute(0, 3, 1, 2)
            .float()
        )

    def forward(self, inputs, target, softmax=True):
        if softmax:
            inputs = torch.softmax(inputs, dim=1)

        target_one_hot = self._one_hot_encoder(target)
        if inputs.shape != target_one_hot.shape:
            raise ValueError(
                f"Input shape {inputs.shape} does not match target shape {target_one_hot.shape}"
            )

        intersect = torch.sum(inputs * target_one_hot, dim=(0, 2, 3))
        y_sum = torch.sum(target_one_hot * target_one_hot, dim=(0, 2, 3))
        z_sum = torch.sum(inputs * inputs, dim=(0, 2, 3))

        dice_per_class = (2.0 * intersect + self.smooth) / (
            z_sum + y_sum + self.smooth
        )

        fg_dice = dice_per_class[1:]
        fg_present = y_sum[1:] > 0
        if fg_present.any():
            loss = 1.0 - fg_dice[fg_present].mean()
        else:
            loss = inputs.sum() * 0.0
        return loss, fg_dice.detach()


class CompoundLoss(nn.Module):
    def __init__(self, n_classes=3, weights=(0.25, 3.0, 3.0), alpha=0.3, beta=0.7):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        class_weights = torch.tensor(weights, dtype=torch.float32)
        self.register_buffer("class_weights", class_weights)
        self.dice_loss = ForegroundDiceLoss(n_classes=n_classes)

    def forward(self, logits, targets):
        with torch.amp.autocast("cuda", enabled=False):
            logits_fp32 = logits.float()
            ce = F.cross_entropy(logits_fp32, targets.long(), weight=self.class_weights)
            dice, fg_dice = self.dice_loss(logits_fp32, targets, softmax=True)
            total_loss = self.alpha * ce + self.beta * dice
        return total_loss, ce.detach(), dice.detach(), fg_dice


def mask_to_color(mask):
    palette = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 0.0],
        ],
        device=mask.device,
        dtype=torch.float32,
    )
    color_mask = palette[mask.long()]
    return color_mask.permute(2, 0, 1)


def calculate_metric_percase(pred, gt, voxel_spacing=None):
    pred_bin = (pred > 0).astype(np.uint8)
    gt_bin = (gt > 0).astype(np.uint8)
    p_sum = int(pred_bin.sum())
    g_sum = int(gt_bin.sum())

    if p_sum > 0 and g_sum > 0:
        dice = float(metric.binary.dc(pred_bin, gt_bin))
        hd95 = float(metric.binary.hd95(pred_bin, gt_bin, voxelspacing=voxel_spacing))
        return dice, hd95
    elif p_sum == 0 and g_sum == 0:
        return 1.0, 0.0
    else:
        # Either False Positive (pred > 0, gt == 0) or False Negative (pred == 0, gt > 0)
        spacing = voxel_spacing if voxel_spacing is not None else (1.0,) * pred_bin.ndim
        diag_penalty = float(
            np.sqrt(sum((dim * sp) ** 2 for dim, sp in zip(pred_bin.shape, spacing)))
        )
        return 0.0, diag_penalty