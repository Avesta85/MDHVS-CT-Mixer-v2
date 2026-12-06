import argparse
import os
import random
import numpy as np
import torch
import torch.backends.cudnn as cudnn

from config import get_config
from networks.CTMixer.CTMixer import CTMixer
from trainer import trainer_hepaticvessel


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train CTMixer for Hepatic Vessel and Tumor Segmentation"
    )
    parser.add_argument(
        "--cfg",
        type=str,
        default="./configs/ctmixer.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--root_path",
        type=str,
        default=None,
        help="Path to preprocessed dataset root",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory to save checkpoints and logs",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Batch size per GPU",
    )
    parser.add_argument(
        "--base_lr",
        type=float,
        default=None,
        help="Base learning rate",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--img_size",
        type=int,
        default=None,
        help="Input image resolution",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=None,
        help="Number of dataloader workers",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="Random seed",
    )
    parser.add_argument(
        "--deterministic",
        type=int,
        default=0,
        help="Set 1 for deterministic execution, 0 for fast cudnn benchmark",
    )
    parser.add_argument(
        "--opts",
        default=None,
        nargs="+",
        help="Modify config options using command-line KEY VALUE pairs",
    )
    return parser.parse_args()


def set_seed(seed=1234, deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        cudnn.benchmark = False
        cudnn.deterministic = True
    else:
        cudnn.benchmark = True
        cudnn.deterministic = False


def build_model(config, device):
    is_resuming = bool(config.MODEL.RESUME and os.path.isfile(config.MODEL.RESUME))
    model = CTMixer(
        config=config,
        img_size=config.DATA.IMG_SIZE,
        num_classes=config.MODEL.NUM_CLASSES,
        pretrained_backbone=not is_resuming,
    )
    if not is_resuming:
        model.load(config)
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    print(
        f"Model initialized: CTMixer | "
        f"Total Params: {total_params:,} | Trainable: {trainable_params:,}"
    )
    return model


def main():
    args = parse_args()
    config = get_config(args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed=config.SEED, deterministic=bool(args.deterministic))

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    model = build_model(config=config, device=device)

    trainer_hepaticvessel(model=model, config=config)


if __name__ == "__main__":
    main()