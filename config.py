import yaml
from yacs.config import CfgNode as CN

_C = CN()

# -----------------------------------------------------------------------------
# Data settings
# -----------------------------------------------------------------------------
_C.DATA = CN()
_C.DATA.DATASET = "HepaticVessel"
_C.DATA.ROOT_PATH = "./dataset/HepaticVessel_Preprocessed_352"
_C.DATA.IMG_SIZE = 352
_C.DATA.BATCH_SIZE = 4
_C.DATA.NUM_WORKERS = 0
_C.DATA.MODE = "2.5d"
_C.DATA.VAL_RATIO = 0.10
_C.DATA.TEST_RATIO = 0.20
_C.DATA.HU_MIN = -100.0
_C.DATA.HU_MAX = 250.0
_C.DATA.PIN_MEMORY = True

# -----------------------------------------------------------------------------
# Model settings
# -----------------------------------------------------------------------------
_C.MODEL = CN()
_C.MODEL.NAME = "ctmixer"
_C.MODEL.PRETRAIN_CKPT = "./pretrained_ckpt/pvt_v2_b2.pth"
_C.MODEL.RESUME = ""
_C.MODEL.NUM_CLASSES = 3
_C.MODEL.DROP_PATH_RATE = 0.1

_C.MODEL.CTMIXER = CN()
_C.MODEL.CTMIXER.PATCH_SIZE = 4
_C.MODEL.CTMIXER.EMBED_DIM = [64, 128, 320, 512]
_C.MODEL.CTMIXER.DEPTHS = [3, 4, 6, 3]
_C.MODEL.CTMIXER.NUM_HEADS = [1, 2, 5, 8]
_C.MODEL.CTMIXER.MLP_RATIO = [8, 8, 4, 4]
_C.MODEL.CTMIXER.QKV_BIAS = True
_C.MODEL.CTMIXER.SR_RATIO = [8, 4, 2, 1]
_C.MODEL.CTMIXER.DROP_RATE = 0.0
_C.MODEL.CTMIXER.DROP_PATH_RATE = 0.1

# -----------------------------------------------------------------------------
# Loss settings
# -----------------------------------------------------------------------------
_C.LOSS = CN()
_C.LOSS.CLASS_WEIGHTS = [0.25, 3.0, 3.0]
_C.LOSS.ALPHA = 0.3
_C.LOSS.BETA = 0.7
_C.LOSS.DEEP_SUPERVISION_WEIGHTS = [1.0, 0.5, 0.3, 0.1]

# -----------------------------------------------------------------------------
# Training settings
# -----------------------------------------------------------------------------
_C.TRAIN = CN()
_C.TRAIN.EPOCHS = 30
_C.TRAIN.BASE_LR = 3e-4
_C.TRAIN.WEIGHT_DECAY = 1e-4
_C.TRAIN.CLIP_GRAD = 1.0
_C.TRAIN.VAL_FREQ = 1
_C.TRAIN.OPTIMIZER = CN()
_C.TRAIN.OPTIMIZER.NAME = "adamw"
_C.TRAIN.OPTIMIZER.BETAS = (0.9, 0.99)
_C.TRAIN.OPTIMIZER.EPS = 1e-8
_C.TRAIN.MIN_LR = 1e-5
_C.TRAIN.WARMUP_EPOCHS = 2


# -----------------------------------------------------------------------------
# Output settings
# -----------------------------------------------------------------------------
_C.OUTPUT_DIR = "./outputs/CTMixer"
_C.SEED = 1234
_C.SAVE_FREQ = 25


def _update_config_from_file(config, cfg_file):
    config.defrost()
    with open(cfg_file, "r") as f:
        _ = yaml.load(f, Loader=yaml.FullLoader)
    config.merge_from_file(cfg_file)
    config.freeze()


def update_config(config, args=None):
    if args is not None:
        if getattr(args, "cfg", None):
            _update_config_from_file(config, args.cfg)

        config.defrost()
        if getattr(args, "opts", None):
            config.merge_from_list(args.opts)

        if getattr(args, "batch_size", None):
            config.DATA.BATCH_SIZE = args.batch_size
        if getattr(args, "root_path", None):
            config.DATA.ROOT_PATH = args.root_path
        if getattr(args, "img_size", None):
            config.DATA.IMG_SIZE = args.img_size
        if getattr(args, "base_lr", None):
            config.TRAIN.BASE_LR = args.base_lr
        if getattr(args, "output_dir", None):
            config.OUTPUT_DIR = args.output_dir
        if getattr(args, "epochs", None):
            config.TRAIN.EPOCHS = args.epochs
        if getattr(args, "resume", None):
            config.MODEL.RESUME = args.resume
        if getattr(args, "num_workers", None) is not None:
            config.DATA.NUM_WORKERS = args.num_workers
        if getattr(args, "seed", None) is not None:
            config.SEED = args.seed

        config.freeze()


def get_config(args=None):
    config = _C.clone()
    update_config(config, args)
    return config