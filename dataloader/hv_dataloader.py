import os
import gc
import glob
import random
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import nibabel as nib
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)


def window_and_normalize_ct(volume, hu_min=-100.0, hu_max=250.0):
    vol = np.clip(volume, hu_min, hu_max)
    denom = max(1e-6, float(hu_max - hu_min))
    return (vol - hu_min) / denom


def random_rot_flip(image, mask):
    k = np.random.randint(0, 4)
    image = np.rot90(image, k, axes=(0, 1))
    mask = np.rot90(mask, k, axes=(0, 1))
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    mask = np.flip(mask, axis=axis).copy()
    return image, mask


class HepaticVesselDataset(Dataset):
    def __init__(
        self,
        patient_records,
        mode="2.5d",
        img_size=352,
        is_train=True,
        keep_empty_prob=0.2,
        hu_min=-100.0,
        hu_max=250.0,
        tumor_oversample=2,
        transform=None,
    ):
        self.patient_records = patient_records
        self.mode = mode.lower()
        self.img_size = img_size
        self.is_train = is_train
        self.keep_empty_prob = keep_empty_prob
        self.hu_min = float(hu_min)
        self.hu_max = float(hu_max)
        self.tumor_oversample = max(1, int(tumor_oversample))
        self.transform = transform

        self.img_volumes = []
        self.lbl_volumes = []
        self.case_ids = []
        self.slice_index_map = []

        self._preload_and_index()

    def _load_single_patient(self, idx_rec):
        idx, rec = idx_rec
        img_path = rec["image"]
        lbl_path = rec.get("label", None)

        case_id = os.path.basename(img_path).replace(".nii.gz", "").replace(".nii", "")

        # Sequential read into RAM with soft-tissue CT windowing and [0, 1] normalization
        img_nii = nib.load(img_path, mmap=False)
        raw_vol = img_nii.get_fdata(caching="unchanged", dtype=np.float32)
        img_vol = window_and_normalize_ct(raw_vol, self.hu_min, self.hu_max).astype(np.float16)

        lbl_vol = None
        has_fg = None
        has_tumor = None
        if lbl_path is not None and os.path.exists(lbl_path):
            lbl_nii = nib.load(lbl_path, mmap=False)
            lbl_vol = np.rint(lbl_nii.get_fdata(caching="unchanged", dtype=np.float32)).astype(np.uint8)
            has_fg = np.any(lbl_vol > 0, axis=(0, 1))
            has_tumor = np.any(lbl_vol == 2, axis=(0, 1))

        return idx, case_id, img_vol, lbl_vol, has_fg, has_tumor

    def _preload_and_index(self):
        phase = "Train" if self.is_train else "Val"
        total = len(self.patient_records)
        print(
            f">> [DataLoader] Preloading {phase} dataset ({total} volumes, "
            f"HU window [{self.hu_min:.0f}, {self.hu_max:.0f}] -> [0, 1]) into RAM...",
            flush=True,
        )

        self.img_volumes = [None] * total
        self.lbl_volumes = [None] * total
        self.case_ids = [None] * total
        fg_flags = [None] * total
        tumor_flags = [None] * total

        with ThreadPoolExecutor(max_workers=4) as executor:
            for count, (idx, cid, img_v, lbl_v, has_fg, has_tm) in enumerate(
                executor.map(self._load_single_patient, enumerate(self.patient_records)), 1
            ):
                self.case_ids[idx] = cid
                self.img_volumes[idx] = img_v
                self.lbl_volumes[idx] = lbl_v
                fg_flags[idx] = has_fg
                tumor_flags[idx] = has_tm
                if count % 50 == 0 or count == total:
                    print(f"   [{phase}] Loaded {count}/{total} volumes into RAM...", flush=True)

        rng = random.Random(42)
        for p_idx in range(total):
            img_vol = self.img_volumes[p_idx]
            has_fg = fg_flags[p_idx]
            has_tm = tumor_flags[p_idx]
            num_slices = img_vol.shape[2]

            if has_fg is not None:
                for z in range(num_slices):
                    if self.is_train:
                        if has_tm is not None and has_tm[z]:
                            for _ in range(self.tumor_oversample):
                                self.slice_index_map.append((p_idx, z, num_slices))
                        elif has_fg[z] or rng.random() < self.keep_empty_prob:
                            self.slice_index_map.append((p_idx, z, num_slices))
                    else:
                        self.slice_index_map.append((p_idx, z, num_slices))
            else:
                for z in range(num_slices):
                    self.slice_index_map.append((p_idx, z, num_slices))

        gc.collect()
        ram_mb = sum(
            v.nbytes + (l.nbytes if l is not None else 0)
            for v, l in zip(self.img_volumes, self.lbl_volumes)
        ) / (1024 ** 2)
        print(
            f">> [DataLoader] {phase} ready! Slices: {len(self.slice_index_map)} | "
            f"True RAM footprint: {ram_mb:.1f} MB",
            flush=True,
        )

    def __len__(self):
        return len(self.slice_index_map)

    def __getitem__(self, idx):
        p_idx, z, num_slices = self.slice_index_map[idx]
        vol = self.img_volumes[p_idx]
        lbl_vol = self.lbl_volumes[p_idx]
        case_id = self.case_ids[p_idx]

        if self.mode == "2.5d":
            z_prev = max(0, z - 1)
            z_next = min(num_slices - 1, z + 1)
            img_slice = vol[:, :, [z_prev, z, z_next]].astype(np.float32)
        else:
            single = vol[:, :, z].astype(np.float32)
            img_slice = np.stack([single, single, single], axis=-1)

        if lbl_vol is not None:
            mask_slice = lbl_vol[:, :, z]

            if self.is_train:
                if self.transform is not None:
                    augmented = self.transform(image=img_slice , mask= mask_slice)
                    img_slice = augmented["image"]
                    mask_slice = augmented["mask"]
                elif random.random() > 0.5 :
                    img_slice, mask_slice = random_rot_flip(img_slice, mask_slice)

            if img_slice.shape[0] != self.img_size or img_slice.shape[1] != self.img_size:
                img_slice = cv2.resize(
                    img_slice, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR
                )
                mask_slice = cv2.resize(
                    mask_slice, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST
                )

            img_tensor = torch.from_numpy(np.ascontiguousarray(img_slice)).permute(2, 0, 1)
            mask_tensor = torch.from_numpy(np.ascontiguousarray(mask_slice)).long()

            return {
                "image": img_tensor,
                "mask": mask_tensor,
                "case_id": case_id,
                "slice_idx": z,
            }

        if img_slice.shape[0] != self.img_size or img_slice.shape[1] != self.img_size:
            img_slice = cv2.resize(
                img_slice, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR
            )

        img_tensor = torch.from_numpy(np.ascontiguousarray(img_slice)).permute(2, 0, 1)
        return {"image": img_tensor, "case_id": case_id, "slice_idx": z}


def split_patient_files(dataset_root, val_ratio=0.10, test_ratio=0.20, seed=1234):
    images_dir = os.path.join(dataset_root, "imagesTr")
    labels_dir = os.path.join(dataset_root, "labelsTr")

    image_files = sorted([
        f for f in glob.glob(os.path.join(images_dir, "**", "*.nii*"), recursive=True)
        if not os.path.basename(f).startswith("._") and os.path.isfile(f)
    ])
    label_files = sorted([
        f for f in glob.glob(os.path.join(labels_dir, "**", "*.nii*"), recursive=True)
        if not os.path.basename(f).startswith("._") and os.path.isfile(f)
    ])

    def get_clean_id(path):
        name = os.path.basename(path)
        return name.replace(".nii.gz", "").replace(".nii", "")

    label_map = {get_clean_id(p): p for p in label_files}

    records = []
    for img_p in image_files:
        cid = get_clean_id(img_p)
        if cid in label_map:
            records.append({"case_id": cid, "image": img_p, "label": label_map[cid]})

    print(f">> [DataLoader] Matched {len(records)} labeled patient volumes.", flush=True)
    if len(records) == 0:
        raise ValueError(f"Found 0 matched image-label pairs in {dataset_root}!")

    # Step 1: Lock away Held-Out Test patients first (never touched during training/val)
    trainval_recs, test_recs = train_test_split(
        records, test_size=test_ratio, random_state=seed
    )

    # Step 2: Split remaining patients into Train and Validation
    relative_val_ratio = val_ratio / max(1e-6, (1.0 - test_ratio))
    train_recs, val_recs = train_test_split(
        trainval_recs, test_size=relative_val_ratio, random_state=seed
    )

    train_ids = {r["case_id"] for r in train_recs}
    val_ids = {r["case_id"] for r in val_recs}
    test_ids = {r["case_id"] for r in test_recs}

    if not (train_ids.isdisjoint(val_ids) and train_ids.isdisjoint(test_ids) and val_ids.isdisjoint(test_ids)):
        raise RuntimeError("FATAL DATA LEAKAGE: Overlapping patient IDs detected across splits!")

    print(
        f">> [Split Verified - Zero Overlap] Train: {len(train_recs)} | "
        f"Val: {len(val_recs)} | Held-Out Test: {len(test_recs)} (seed={seed})",
        flush=True,
    )
    return train_recs, val_recs, test_recs


def build_dataloaders(
    dataset_root,
    batch_size=4,
    num_workers=0,
    mode="2.5d",
    img_size=352,
    val_ratio=0.10,
    test_ratio=0.20,
    seed=1234,
    hu_min=-100.0,
    hu_max=250.0,
    train_transform=None,
    manifest_path=None,
):
    train_recs, val_recs, test_recs = split_patient_files(
        dataset_root, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed
    )

    if manifest_path:
        import json
        manifest = {
            "seed": seed,
            "total_patients": len(train_recs) + len(val_recs) + len(test_recs),
            "counts": {
                "train": len(train_recs),
                "val": len(val_recs),
                "held_out_test": len(test_recs),
            },
            "zero_overlap_verified": True,
            "train_case_ids": sorted([r["case_id"] for r in train_recs]),
            "val_case_ids": sorted([r["case_id"] for r in val_recs]),
            "held_out_test_case_ids": sorted([r["case_id"] for r in test_recs]),
        }
        os.makedirs(os.path.dirname(os.path.abspath(manifest_path)), exist_ok=True)
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

    train_dataset = HepaticVesselDataset(
        train_recs,
        mode=mode,
        img_size=352 if img_size is None else img_size,
        is_train=True,
        hu_min=hu_min,
        hu_max=hu_max,
        transform=train_transform,
    )
    val_dataset = HepaticVesselDataset(
        val_recs,
        mode=mode,
        img_size=352 if img_size is None else img_size,
        is_train=False,
        hu_min=hu_min,
        hu_max=hu_max,
        transform=None,
    )

    g = torch.Generator()
    g.manual_seed(seed)
    use_cuda = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_cuda,
        generator=g,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_cuda,
        drop_last=False,
    )

    return train_loader, val_loader