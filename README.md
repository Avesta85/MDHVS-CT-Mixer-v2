# MDHVS-CT-Mixer-v2: 2.5D Hybrid CNN-Transformer for Hepatic Vessel & Tumor Segmentation

> **Status: Work in Progress (Active Development)**  
> This repository is currently under active development. Training runs, intensity normalization refinements, and post-processing pipelines are ongoing. The benchmark numbers reported below reflect an **early checkpoint at Epoch 20 / 150** rather than a fully converged model.

An adaptation of [**CT-Mixer**](https://github.com/Ftiasch1/CT-Mixer) (parallel CNN + Pyramid Vision Transformer encoder with cross-branch Feature Interaction blocks) for **2.5D volumetric CT segmentation** on the **Medical Segmentation Decathlon (MSD) — Task08_HepaticVessel** dataset.

The goal of this project is to explore how far a lightweight, memory-efficient **2.5D hybrid architecture** (trained on a single 8 GB consumer GPU) can go on thin tubular hepatic vessels and heterogeneous liver tumors compared to heavy 3D volumetric baselines.

---

## Architecture Overview

Instead of processing full 3D patches with 3D convolutions, each axial slice `z` is stacked with its immediate neighbors `[z-1, z, z+1]` as a 3-channel `352 x 352` input (`2.5D` context):

- **Dual-Branch Encoder (`networks/CTMixer/Encoder.py`):**
  - **CNN Branch:** Pretrained `ResNet-34` capturing fine local spatial edges and thin vessel boundaries across 4 stages (`64, 128, 256, 512` channels).
  - **Transformer Branch:** Pretrained `PVT-v2-B2` (Pyramid Vision Transformer) modeling long-range global context across stages (`64, 128, 320` channels).
- **Feature Interaction & Attention Decoding (`networks/CTMixer/CTMixer.py`):**
  - Cross-branch **Feature Interaction Blocks (`FIBlock`)** fuse local CNN representations and global Transformer tokens via shared query attention.
  - Multi-scale **Attention Gates** progressively refine skip connections.
- **Training Objective (`utils.py`, `trainer.py`):**
  - Class-weighted Cross-Entropy (`[0.2, 4.0, 2.0]` for Background, Vessel, Tumor) + Foreground Soft Dice Loss with deep supervision across 4 decoder heads and AMP (`float16`) mixed precision.
  - Full-RAM `float16` volume preloading (`dataloader/hv_dataloader.py`) to eliminate disk/FUSE I/O bottlenecks during slice sampling, paired with empty-slice subsampling (`keep_empty_prob=0.2`).

---

## Project Structure

```text
MDHVS-CT-Mixer-v2/
├── configs/
│   └── ctmixer.yaml              # Default experiment hyperparameters
├── dataloader/
│   └── hv_dataloader.py          # Patient-level train/val split & in-RAM 2.5D dataset
├── networks/
│   └── CTMixer/
│       ├── CTMixer.py            # Main decoder, attention gates, and FIBlocks
│       └── Encoder.py            # Dual-branch ResNet-34 + PVT-v2-B2 backbone
├── preprocess/
│   ├── crop.py                   # Foreground body bbox cropping & 352x352 resizing
│   ├── distribution.py           # Dataset voxel/slice class imbalance analyzer
│   └── show.py                   # Interactive Matplotlib slice viewer (windowed HU)
├── outputs/
│   └── CTMixer/test_log/         # Saved evaluation logs, per-case CSV, and JSON summary
├── config.py                     # YACS configuration defaults and CLI overrides
├── trainer.py                    # Training loop, AMP, TensorBoard logging, checkpointing
├── train_HepaticVessel.py        # Training entry point
├── test_hepaticvessel.py         # Full 3D patient-volume evaluation (Dice & HD95)
├── utils.py                      # Compound loss and metric helpers
└── requirements.txt
```

---

## Setup & Installation

### 1. Environment

```bash
git clone https://github.com/Avesta85/MDHVS-CT-Mixer-v2.git
cd MDHVS-CT-Mixer-v2
pip install -r requirements.txt
```

### 2. Pretrained Backbone Weights

For training from scratch, download the ImageNet-pretrained **PVT-v2-B2** checkpoint (`pvt_v2_b2.pth`) from the [official PVT repository](https://github.com/whai362/PVT) and place it under:

```text
pretrained_ckpt/pvt_v2_b2.pth
```

*(ResNet-34 weights are fetched automatically via `torchvision` during training initialization; evaluation with `--ckpt` runs completely offline.)*

### 3. Dataset Preparation (MSD Task08_HepaticVessel)

1. Download **Task08_HepaticVessel** (`303` labeled training CT volumes, `140` unlabeled test volumes) from the [Medical Segmentation Decathlon](http://medicaldecathlon.com/) and extract it to `./dataset/HepaticVessel`.
2. Crop each 3D volume around the patient body contour (`> -500 HU`) and resize axial slices to `352 x 352`:

```bash
python preprocess/crop.py \
    --source_root ./dataset/HepaticVessel \
    --dest_root ./dataset/HepaticVessel_Preprocessed_352 \
    --target_size 352
```

Optional dataset inspection utilities:

```bash
# Compute class imbalance & empty-slice statistics
python preprocess/distribution.py --labels_dir ./dataset/HepaticVessel_Preprocessed_352/labelsTr

# Launch interactive CT + mask overlay viewer
python preprocess/show.py --root_path ./dataset/HepaticVessel_Preprocessed_352 --case 0
```

---

## Training & Evaluation

### Train

```bash
python train_HepaticVessel.py \
    --cfg ./configs/ctmixer.yaml \
    --root_path ./dataset/HepaticVessel_Preprocessed_352 \
    --output_dir ./outputs/CTMixer \
    --batch_size 8 \
    --epochs 150
```

To resume from an interrupted checkpoint:

```bash
python train_HepaticVessel.py --cfg ./configs/ctmixer.yaml --resume ./outputs/CTMixer/latest_checkpoint.pth
```

### Evaluate (3D Volumetric Dice & HD95)

Because official MSD `imagesTs` labels are not publicly released, quantitative evaluation is performed on the held-out **20% patient-level validation split (`61` 3D CT volumes, `seed=1234`)**:

```bash
python test_hepaticvessel.py \
    --cfg ./configs/ctmixer.yaml \
    --ckpt ./models/best_model_20_tr1.pth \
    --split val \
    --save_nii
```

---

## Preliminary Results (Epoch 20 / 150 — WIP)

The table below summarizes full **3D volumetric evaluation** across all **61 held-out validation volumes** using an early checkpoint trained for **20 epochs** (only ~13% of the planned 150-epoch schedule) on an NVIDIA RTX 4060 Laptop GPU (8 GB VRAM).

Full per-patient metrics and summary statistics are tracked in:
- [`outputs/CTMixer/test_log/eval_val.txt`](outputs/CTMixer/test_log/eval_val.txt)
- [`outputs/CTMixer/test_log/eval_val_metrics.csv`](outputs/CTMixer/test_log/eval_val_metrics.csv)
- [`outputs/CTMixer/test_log/eval_val_summary.json`](outputs/CTMixer/test_log/eval_val_summary.json)

### Epoch-20 Validation Breakdown (`61` 3D Patient Volumes)

| Target Class | Mean 3D Dice | Std | Median | IQR (Q25 – Q75) | Max Case Dice | Mean HD95 (mm) | Median HD95 (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hepatic Vessel (Class 1)** | **53.53%** | 11.36% | 53.80% | 46.16% – 61.40% | 74.06% | 16.90 | 15.35 |
| **Hepatic Tumor (Class 2)** | **33.66%** | 29.85% | 36.19% | 2.20% – 62.17% | 88.68% | 82.25 | 84.34 |
| **Overall Foreground** | **43.59%** | 16.29% | 41.17% | 29.47% – 58.77% | 75.04% | 49.57 | 50.31 |

### Reference Context vs. Established 3D Baselines on MSD Task08

> **Note on comparability:** Published SOTA numbers below come from **fully converged 3D volumetric networks** (300–1000 epochs) evaluated on the official MSD test server or 5-fold cross-validation. Our current numbers reflect an **early 20-epoch 2.5D run** on a single 80/20 split and are included as a baseline tracking point during development.

| Model | Input Type | Training Schedule | Evaluation Split | Vessel Dice | Tumor Dice | Mean Dice |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **nnU-Net** *(Isensee et al.)* | 3D Patch | 1000 epochs | MSD Test Leaderboard | 66.46% | 71.78% | 69.12% |
| **Swin UNETR** *(Tang et al., SSL)* | 3D Patch | ~300–500 epochs | MSD Test Leaderboard | 65.69% | 72.20% | 68.95% |
| **DiNTS** *(He et al., 3D NAS)* | 3D Patch | 300+ epochs | MSD Test Leaderboard | 64.50% | 71.76% | 68.13% |
| **C2FNAS** *(Yu et al., 3D NAS)* | 3D Patch | 300+ epochs | 5-Fold CV | — | — | ~68.30% |
| **CTMixer (Ours — Early WIP)** | **2.5D (3-slice)** | **20 / 150 epochs** | **20% Val Split (61 vols)** | **53.53%** | **33.66%** | **43.59%** |

### Current Observations & Known Bottlenecks

1. **Promising early vessel convergence:** Reaching `53.53%` 3D Dice on thin hepatic vessels within 20 epochs (with 20/61 validation cases already exceeding `60%` and peaking at `74.06%`) shows strong local-global feature fusion for tubular structures.
2. **Bimodal tumor behavior & high HD95:** While high-contrast tumors already segment well (`16/61` cases achieve `>= 60%` Tumor Dice, up to `88.68%`), small or iso-attenuating lesions are missed in `17/61` cases (`< 5%` Dice), and isolated out-of-liver false positives inflate mean Tumor `HD95` (`82.25 mm`).
3. **Raw Hounsfield Units (no CT windowing yet):** Currently, preprocessed NIfTI slices pass raw unclipped `int16` HU values directly to the ImageNet-pretrained backbones. Adding soft-tissue liver windowing (e.g., `[-100, 250] HU`) and intensity normalization is the highest-priority fix for improving tumor boundary contrast.
4. **2D slice validation metric vs. 3D volume metric:** During training, `trainer.py` logs batch-level 2D soft Dice across all validation slices (including empty background slices), which under-reports validation Dice (`~22.1%` at Epoch 20) compared to true 3D patient-level Dice (`53.53%`).

---

## Roadmap / TODO

- [ ] Complete full **150-epoch** training schedule and update validation benchmarks.
- [ ] Add **CT liver windowing (`[-100, 250] HU`) + `[0, 1]` / Z-score intensity normalization** in the dataloader pipeline.
- [ ] Switch best-checkpoint selection criterion from vessel-only 2D slice Dice to combined foreground (`Vessel + Tumor`) volumetric Dice.
- [ ] Add **3D connected-component post-processing** during inference to suppress isolated false-positive islands and reduce `HD95`.
- [ ] Publish converged model weights via GitHub Releases / Hugging Face.

---

## Acknowledgements & References

- **Network Architecture:** The core `CTMixer` and `DualBranchEncoder` modules in `networks/CTMixer/` are adapted from [**Ftiasch1/CT-Mixer**](https://github.com/Ftiasch1/CT-Mixer) (*"Fusion and Interaction: A Simple yet Effective CNN and Transformer Parallel Architecture for Medical Image Segmentation"*, Apache-2.0 License), extended here with a custom 2.5D NIfTI preprocessing pipeline, in-RAM slice dataloader, class-weighted compound loss, AMP training loop, and 3D volumetric evaluation for MSD `Task08_HepaticVessel`.
- **Pretrained Transformer Backbone:** [PVT-v2](https://github.com/whai362/PVT).
- **Dataset:** [Medical Segmentation Decathlon (MSD)](http://medicaldecathlon.com/) — `Task08_HepaticVessel` (CC-BY-SA 4.0).

## License

This project's custom training, preprocessing, and evaluation code is released under the [MIT License](LICENSE). Core network modules adapted from [Ftiasch1/CT-Mixer](https://github.com/Ftiasch1/CT-Mixer) remain subject to their original **Apache-2.0 License**.
