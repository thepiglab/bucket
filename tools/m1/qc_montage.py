#!/usr/bin/env python3
"""Picture sheets for checking M1 targets and predictions by eye.

Reads the master-grid volumes written by prepare_m1_dataset.py and draws, per scan, three
axial slices, one coronal slice and one sagittal slice per hemisphere, all through the
motor strip. The teacher target is drawn as outlines (M1 left red, M1 right blue, S1 left
yellow, S1 right cyan); with --model the prediction is drawn as a filled tint (M1 left
red, M1 right blue).

Images are shown in radiological-free "anatomical" layout: axial and coronal views have the
patient's LEFT on the image's LEFT (x grows to the patient's right), anterior / superior up.

  python3 tools/m1/qc_montage.py --data-dir data/m1_dataset --out sheet.png sub-stroke0188_ncct ...
"""
import argparse
import os

import matplotlib
import numpy as np

try:
    from prepare_m1_dataset import box_slices
except ImportError:  # an environment with torch but without nibabel
    from train_m1_unet import MARGIN_LO, MASTER

    def box_slices():
        return tuple(slice(a, a + n) for n, a in zip(MASTER, MARGIN_LO))

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TARGET_COLORS = ["#ff3030", "#3080ff", "#ffd000", "#00e0e0"]


def predict(model_path, m):
    import torch
    import train_m1_unet as T

    ck = torch.load(model_path, map_location="cpu", weights_only=False)
    model = T.M1Net(ck["ops"])
    model.load_state_dict(ck["state"])
    model.eval()
    with torch.no_grad():
        p = T.predict(model, torch.from_numpy(m).float()[None] / 255.0, tta=False)[0]
    return p.argmax(0).numpy()


def panel(ax, img, target, pred, title):
    ax.imshow(img.T, origin="lower", cmap="gray", vmin=0.22, vmax=0.68, interpolation="bilinear")
    if pred is not None:
        ov = np.zeros(img.T.shape + (4,), dtype=np.float32)
        ov[pred.T == 1] = (1.0, 0.15, 0.15, 0.45)
        ov[pred.T == 2] = (0.15, 0.45, 1.0, 0.45)
        ax.imshow(ov, origin="lower", interpolation="nearest")
    for c in range(target.shape[0]):
        if target[c].max() >= 0.5:
            ax.contour(target[c].T, levels=[0.5], colors=[TARGET_COLORS[c]], linewidths=0.9)
    ax.set_title(title, fontsize=7, pad=1, color="w")
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/m1_dataset")
    ap.add_argument("--model", help="m1_net.pt from train_m1_unet.py: also draw its prediction")
    ap.add_argument("--out", required=True)
    ap.add_argument("names", nargs="+", help="scan names, e.g. sub-stroke0188_ncct")
    args = ap.parse_args()

    box = (slice(None),) + box_slices()
    fig, axes = plt.subplots(len(args.names), 6, figsize=(16.5, 2.9 * len(args.names)), squeeze=False)
    for r, name in enumerate(args.names):
        d = np.load(os.path.join(args.data_dir, name + ".npz"))
        m = d["m"][box]
        y = d["y"][box].astype(np.float32) / 255.0
        img = m[0].astype(np.float32) / 255.0
        pred = predict(args.model, m) if args.model else None
        nx, ny, nz = img.shape
        m1 = (y[0] + y[1]) >= 0.5
        if m1.any():
            zs = np.nonzero(m1.any(axis=(0, 1)))[0]
            z_lo, z_hi = int(zs.min()), int(zs.max())
            cy = int(round(np.nonzero(m1)[1].mean()))
            cxl = int(round(np.nonzero(y[0] >= 0.5)[0].mean())) if (y[0] >= 0.5).any() else nx // 3
            cxr = int(round(np.nonzero(y[1] >= 0.5)[0].mean())) if (y[1] >= 0.5).any() else 2 * nx // 3
        else:
            z_lo, z_hi, cy, cxl, cxr = nz // 3, nz - 10, ny // 2, nx // 3, 2 * nx // 3
        z_ax = [int(z_lo + f * (z_hi - z_lo)) for f in (0.25, 0.55, 0.85)]
        for c, z in enumerate(z_ax):
            panel(axes[r, c], img[:, :, z], y[:, :, :, z], None if pred is None else pred[:, :, z], f"{name} axial z={z} (L on left)")
        panel(axes[r, 3], img[:, cy, :], y[:, :, cy, :], None if pred is None else pred[:, cy, :], f"coronal y={cy}")
        panel(axes[r, 4], img[cxl, :, :], y[:, cxl, :, :], None if pred is None else pred[cxl, :, :], f"sagittal LEFT x={cxl} (anterior right)")
        panel(axes[r, 5], img[cxr, :, :], y[:, cxr, :, :], None if pred is None else pred[cxr, :, :], f"sagittal RIGHT x={cxr}")
    plt.subplots_adjust(left=0.003, right=0.997, top=0.985, bottom=0.003, wspace=0.01, hspace=0.07)
    fig.savefig(args.out, dpi=85, facecolor="black")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
