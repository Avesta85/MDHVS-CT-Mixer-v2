import argparse
import glob
import os
import sys
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import nibabel as nib
import numpy as np


class MedicalVolumeViewer:
    def __init__(self, image_path, label_path):
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
        if not os.path.exists(label_path):
            raise FileNotFoundError(f"Label file not found: {label_path}")

        print(f"Loading image: {image_path}")
        img_obj = nib.load(image_path)
        self.ct_vol = img_obj.get_fdata(dtype=np.float32)

        print(f"Loading label: {label_path}")
        lbl_obj = nib.load(label_path)
        self.lbl_vol = lbl_obj.get_fdata(dtype=np.float32).astype(np.uint8)

        # Apply soft-tissue liver windowing (-100 to 250 HU)
        self.ct_vol = np.clip(self.ct_vol, -100, 250)

        self.num_slices = self.ct_vol.shape[2]
        
        # Start at a slice containing annotations if available, otherwise middle slice
        annotated_slices = np.where(self.lbl_vol.sum(axis=(0, 1)) > 0)[0]
        if len(annotated_slices) > 0:
            self.slice_idx = int(annotated_slices[len(annotated_slices) // 2])
        else:
            self.slice_idx = self.num_slices // 2

        # Colormap for label overlay (1: Cyan for Vessel, 2: Red for Tumor)
        self.overlay_cmap = ListedColormap(["cyan", "red"])

        self.init_plot()

    def get_slice_data(self, idx):
        # Rotate 90 degrees counter-clockwise for standard medical display orientation
        ct_slice = np.rot90(self.ct_vol[:, :, idx])
        lbl_slice = np.rot90(self.lbl_vol[:, :, idx])

        # Mask background (value 0) to keep CT clearly visible underneath
        masked_lbl = np.ma.masked_where(lbl_slice == 0, lbl_slice)
        return ct_slice, lbl_slice, masked_lbl

    def init_plot(self):
        self.fig, self.axes = plt.subplots(1, 3, figsize=(16, 6))
        self.fig.canvas.manager.set_window_title("3D NIfTI Volume Viewer")

        ct_slice, lbl_slice, masked_lbl = self.get_slice_data(self.slice_idx)

        # Subplot 1: Clean CT image
        self.im_ct = self.axes[0].imshow(ct_slice, cmap="gray", vmin=-100, vmax=250)
        self.axes[0].set_title("CT Windowed (-100, 250 HU)")
        self.axes[0].axis("off")

        # Subplot 2: Segmentation mask alone
        self.im_lbl = self.axes[1].imshow(lbl_slice, cmap="viridis", vmin=0, vmax=2)
        self.axes[1].set_title("Mask (0: BG, 1: Vessel, 2: Tumor)")
        self.axes[1].axis("off")

        # Subplot 3: Overlay (CT + Mask)
        self.im_overlay_bg = self.axes[2].imshow(ct_slice, cmap="gray", vmin=-100, vmax=250)
        self.im_overlay_fg = self.axes[2].imshow(
            masked_lbl, cmap=self.overlay_cmap, alpha=0.6, vmin=1, vmax=2
        )
        self.axes[2].set_title("Overlay (Cyan: Vessel, Red: Tumor)")
        self.axes[2].axis("off")

        self.fig.suptitle(
            f"Slice: {self.slice_idx + 1} / {self.num_slices}  |  Controls: [A] Previous Slice  |  [D] Next Slice",
            fontsize=13,
            fontweight="bold"
        )

        # Connect key press event listener
        self.fig.canvas.mpl_connect("key_press_event", self.on_key_press)
        plt.tight_layout()
        plt.show()

    def on_key_press(self, event):
        if event.key in ["a", "left"]:
            if self.slice_idx > 0:
                self.slice_idx -= 1
                self.update_display()
        elif event.key in ["d", "right"]:
            if self.slice_idx < self.num_slices - 1:
                self.slice_idx += 1
                self.update_display()

    def update_display(self):
        ct_slice, lbl_slice, masked_lbl = self.get_slice_data(self.slice_idx)

        # Fast data update without redrawing whole canvas
        self.im_ct.set_data(ct_slice)
        self.im_lbl.set_data(lbl_slice)
        self.im_overlay_bg.set_data(ct_slice)
        self.im_overlay_fg.set_data(masked_lbl)

        self.fig.suptitle(
            f"Slice: {self.slice_idx + 1} / {self.num_slices}  |  Controls: [A] Previous Slice  |  [D] Next Slice",
            fontsize=13,
            fontweight="bold"
        )
        self.fig.canvas.draw_idle()


def main():
    parser = argparse.ArgumentParser(description="Interactive 3D NIfTI CT & Segmentation Viewer")
    parser.add_argument(
        "--root_path",
        type=str,
        default="./dataset/HepaticVessel_Preprocessed_352",
        help="Path to dataset directory containing imagesTr and labelsTr",
    )
    parser.add_argument(
        "--case",
        type=str,
        default=None,
        help="Case filename (e.g. hepaticvessel_001.nii.gz) or integer index (default: 0)",
    )
    args = parser.parse_args()

    images_dir = os.path.join(args.root_path, "imagesTr")
    labels_dir = os.path.join(args.root_path, "labelsTr")

    image_files = sorted([
        f for f in os.listdir(images_dir)
        if f.endswith(".nii.gz") and not f.startswith("._")
    ])

    if not image_files:
        print("No valid .nii.gz files found in imagesTr directory.")
        return

    if args.case is not None:
        if args.case.isdigit():
            chosen_file = image_files[int(args.case)]
        else:
            chosen_file = args.case if args.case.endswith(".nii.gz") else f"{args.case}.nii.gz"
    else:
        chosen_file = image_files[0]

    img_path = os.path.join(images_dir, chosen_file)
    lbl_path = os.path.join(labels_dir, chosen_file)

    MedicalVolumeViewer(img_path, lbl_path)


if __name__ == "__main__":
    main()