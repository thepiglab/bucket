#!/usr/bin/env python3
"""Top-down "surgeon's view" of the brain surface with the M1 mask drawn on it.

Rays are cast from a point deep in the brain through the upper half of the head. Along each
ray the inner table of the skull is found, and the picture shows the mean density 2-9 mm
below it: gyri are bright, CSF-filled sulci dark. This is the view in which the central
sulcus can be recognised by its course (the long sulcus that reaches the midline region and
is NOT joined by a front-to-back sulcus; the precentral sulcus in front of it is met by the
superior frontal sulcus, the postcentral sulcus behind it by the intraparietal sulcus).

The picture is an orthographic view from above: patient's left on the image's left, front up.

  python3 tools/m1/surface_view.py --seg OUT/<stem>_m1_seg.nii.gz --box OUT/<stem>_m1_box.json \\
      [--other labels.nii.gz] --out view.png scan.nii.gz
"""
import argparse
import json

import matplotlib
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def canonical(path, dtype):
    img = nib.as_closest_canonical(nib.load(path))
    v = np.asarray(img.dataobj, dtype=dtype)
    return (v[..., 0] if v.ndim == 4 else v), img.affine.astype(np.float64)


def surface_maps(v, A, lo_w, hi_w, labels, n=420, r_max=125.0, step=0.5, depth=(2.0, 9.0), label_depth=(1.0, 14.0)):
    """-> (density map [n, n], list of label-fraction maps, valid mask). Row 0 = front."""
    c = np.array([(lo_w[0] + hi_w[0]) / 2, (lo_w[1] + hi_w[1]) / 2, hi_w[2] - 78.0])
    u = (np.arange(n) + 0.5) / n * 2.0 - 1.0
    U, V = np.meshgrid(u, -u, indexing="xy")  # image x = patient x, image row 0 = anterior
    rr = U ** 2 + V ** 2
    valid = rr < 0.985
    W = np.sqrt(np.clip(1.0 - rr, 0.0, 1.0))
    d = np.stack([U, V, W], axis=-1)[valid]  # [m, 3] unit directions
    r = np.arange(20.0, r_max, step)
    Ainv = np.linalg.inv(A)
    pts = c[None, None, :] + d[:, None, :] * r[None, :, None]  # [m, nr, 3] world
    vox = pts @ Ainv[:3, :3].T + Ainv[:3, 3]
    co = [vox[..., a] for a in range(3)]
    hu = ndi.map_coordinates(v, co, order=1, mode="constant", cval=-1000.0)
    bone = hu > 250.0
    # inner table: the first bone sample that is followed by >= 2 mm of bone
    run = int(round(2.0 / step))
    solid = bone.copy()
    for k in range(1, run):
        solid[:, :-k] &= bone[:, k:]
    has = solid.any(axis=1)
    i_bone = np.where(has, solid.argmax(axis=1), len(r) - 1)
    idx = np.arange(len(r))[None, :]
    below = i_bone[:, None] - idx  # samples below the inner table, in steps
    sel = (below >= depth[0] / step) & (below <= depth[1] / step)
    dens = (np.clip(hu, -20.0, 90.0) * sel).sum(1) / np.maximum(sel.sum(1), 1)
    out = np.full((n, n), np.nan, dtype=np.float32)
    out[valid] = np.where(has, dens, np.nan)
    sel_l = (below >= label_depth[0] / step) & (below <= label_depth[1] / step)
    lab_maps = []
    for lab_vol, ids in labels:
        lv = ndi.map_coordinates(lab_vol, co, order=0, mode="constant", cval=0)
        maps = []
        for i in ids:
            m = np.zeros((n, n), dtype=np.float32)
            m[valid] = ((lv == i) & sel_l).sum(1) / np.maximum(sel_l.sum(1), 1)
            maps.append(m)
        lab_maps.append(maps)
    return out, lab_maps, valid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scan")
    ap.add_argument("--seg", required=True, help="<stem>_m1_seg.nii.gz (3 = left, 4 = right)")
    ap.add_argument("--box", required=True, help="<stem>_m1_box.json written by m1-seg --dump")
    ap.add_argument("--other", help="a second label map with ids 3 / 4 to outline (dashed yellow)")
    ap.add_argument("--teacher-sub", help="ISLES subject id: also outline the MRI teacher's M1 (white) and S1 (yellow dots)")
    ap.add_argument("--teacher-dir", default="data/m1_synthseg/isles24_mri")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    args = ap.parse_args()

    v, A = canonical(args.scan, np.float32)
    seg, _ = canonical(args.seg, np.uint8)
    box = json.load(open(args.box))
    labels = [(seg, (3, 4))]
    if args.other:
        labels.append((canonical(args.other, np.uint8)[0], (3, 4)))
    i_teacher = None
    if args.teacher_sub:
        import eval_m1_native as E
        import prepare_m1_dataset as P

        teachers = P.load_teachers(args.teacher_sub, args.teacher_dir, P.load_qc_map(args.teacher_dir))
        if teachers:
            t = E.teacher_on_grid(teachers, A, v.shape)
            tl = np.zeros(v.shape, dtype=np.uint8)
            for c in (2, 3, 0, 1):  # S1 first so M1 wins where the two overlap
                tl[t[c]] = c + 1
            i_teacher = len(labels)
            labels.append((tl, (1, 2, 3, 4)))
    dens, lab_maps, valid = surface_maps(v, A, np.array(box["lo_w"]), np.array(box["hi_w"]), labels)
    # window on the scan's own surface densities (contrast and thick slices shift them)
    vmin, vmax = np.nanpercentile(dens, [6.0, 90.0])

    fig, axes = plt.subplots(1, 2, figsize=(17, 8.7))
    for k, ax in enumerate(axes):
        ax.imshow(dens, cmap="gray", vmin=vmin, vmax=vmax, interpolation="bilinear")
        if k == 1:
            for m, col in zip(lab_maps[0], ("#ff4060", "#50a0ff")):
                if m.max() > 0.25:
                    ax.contour(m, levels=[0.25], colors=[col], linewidths=1.6)
            if args.other:
                for m in lab_maps[1]:
                    if m.max() > 0.25:
                        ax.contour(m, levels=[0.25], colors=["#ffe000"], linewidths=1.2, linestyles="dashed")
            if i_teacher is not None:
                for c, m in enumerate(lab_maps[i_teacher]):
                    if m.max() > 0.25:
                        ax.contour(m, levels=[0.25], colors=["#ffffff" if c < 2 else "#ffe000"], linewidths=1.1,
                                   linestyles="dashed" if c < 2 else "dotted")
        ax.set_title(("brain surface from above (front up, patient left on the left)" if k == 0 else
                      "M1 left red, right blue" + ("; other label dashed yellow" if args.other else "")
                      + ("; teacher M1 white dashes, S1 yellow dots" if i_teacher is not None else "")), color="w", fontsize=10)
        ax.axis("off")
    fig.suptitle(args.title, color="w", fontsize=11, y=0.995)
    plt.subplots_adjust(left=0.003, right=0.997, top=0.94, bottom=0.003, wspace=0.01)
    fig.savefig(args.out, dpi=75, facecolor="black")


if __name__ == "__main__":
    main()
