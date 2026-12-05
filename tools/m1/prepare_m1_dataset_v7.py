#!/usr/bin/env python3
"""Prepare enhanced v7 master-grid dataset from existing v5 canonical boxes + MRI SynthSeg teachers.

Produces 100% apples-to-apples M1/S1 targets (`y`, `lo_w`, `hi_w`, `hu_shift`, and channels 0..1
identical to `data/m1_dataset_v5`), while adding:
  1. Channel 2 (`m[2]`): Bone-vs-vessel wide HU channel `clip(hu - 100, 0, 1100) / 1100`
     using the exact same area-averaged sub-sampling grid as channels 0..1. Distinguishes
     CTA cortical vessels (200-450 HU) from skull bone (600-1200+ HU), which both saturated
     at 1.0 in channel 1 (-50..250 HU).
  2. Training-only multi-gyrus anatomical context targets `aux` (`uint8 [8, 80, 96, 76]`, half-res
     of stored grid -> 64x80x48 inside canonical box), derived ONLY from the same MRI SynthSeg
     teachers (DWI + ADC, QC-weighted identically to `y`):
       0: Anterior flanking L  (SFG 1028 + cMFG 1003 cortex + <=4mm crown WM) -> precentral sulcus
       1: Anterior flanking R  (SFG 2028 + cMFG 2003 cortex + <=4mm crown WM)
       2: Posterior flanking L (SPL 1029 + SMG 1031 cortex + <=4mm crown WM)  -> postcentral sulcus
       3: Posterior flanking R (SPL 2029 + SMG 2031 cortex + <=4mm crown WM)
       4: Paracentral L        (1017 cortex + <=4mm crown WM)                 -> medial pars bracket
       5: Paracentral R        (2017 cortex + <=4mm crown WM)
       6: Ventricles + CSF     (4, 43, 14, 15, 24)                            -> atrophy / shift
       7: Cerebral WM L+R      (2, 41)                                        -> deep tissue boundary
     All 8 aux channels are left-right equivariant (flip perm = [1,0,3,2,5,4,6,7]) and are used
     ONLY by a training-only auxiliary head that is discarded on export (0 bytes / 0 FLOPs in WASM).
"""
import argparse
import glob
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

import prepare_m1_dataset as P

AUX_GYRI = (
    # (name, ctx_ids, wm_id, lo_ctx, hi_ctx)
    ("ANT_L", (1028, 1003), 2, 1000, 2000),
    ("ANT_R", (2028, 2003), 41, 2000, 3000),
    ("POST_L", (1029, 1031), 2, 1000, 2000),
    ("POST_R", (2029, 2031), 41, 2000, 3000),
    ("PARA_L", (1017,), 2, 1000, 2000),
    ("PARA_R", (2017,), 41, 2000, 3000),
)
CSF_IDS = (4, 43, 14, 15, 24)
WM_IDS = (2, 41)


def sample_bone_channel(v, A, sp, lo_w, hi_w, shape):
    """Exact same area-averaged sub-sampling as `sample_master`, returning bone/vessel ch2 in 0..1."""
    Ainv = np.linalg.inv(A)
    ks = P.sub_counts(sp, lo_w, hi_w, shape)
    acc = np.zeros(tuple(shape), dtype=np.float32)
    for jx in range(ks[0]):
        for jy in range(ks[1]):
            for jz in range(ks[2]):
                wx, wy, wz = P.world_axes(lo_w, hi_w, shape, ks, (jx, jy, jz))
                vx, vy, vz = P.world_to_vox(Ainv, wx, wy, wz)
                vx, vy, vz = np.broadcast_arrays(vx, vy, vz)
                hu = ndi.map_coordinates(v, [vx, vy, vz], order=1, mode="constant", cval=-1000.0)
                acc += np.clip(hu - 100.0, 0.0, 1100.0) / 1100.0
    acc /= float(ks[0] * ks[1] * ks[2])
    return acc


def build_aux_masks_1mm(seg_img):
    """Build 8 cropped auxiliary anatomical masks on the SynthSeg 1mm grid."""
    can = nib.as_closest_canonical(seg_img)
    s = np.asarray(can.dataobj, dtype=np.int32)
    sp = np.sqrt((can.affine[:3, :3] ** 2).sum(0))
    masks = []
    for _name, ctx_ids, wm_id, lo_ctx, hi_ctx in AUX_GYRI:
        ctx = np.isin(s, ctx_ids)
        if ctx.sum() < 200:
            masks.append(None)
            continue
        other_ctx = (s >= lo_ctx) & (s < hi_ctx) & ~ctx
        wm = s == wm_id
        ijk = np.argwhere(ctx)
        pad = np.ceil(6.0 / sp).astype(int)
        lo = np.maximum(ijk.min(0) - pad, 0)
        hi = np.minimum(ijk.max(0) + pad + 1, s.shape)
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        d_own = ndi.distance_transform_edt(~ctx[sl], sampling=sp)
        d_oth = ndi.distance_transform_edt(~other_ctx[sl], sampling=sp)
        crown_wm = wm[sl] & (d_own <= 4.0) & (d_own < d_oth)
        masks.append((lo, (ctx[sl] | crown_wm).astype(np.float32)))

    # 6: Ventricles + CSF, 7: Cerebral WM
    for ids in (CSF_IDS, WM_IDS):
        mk = np.isin(s, ids)
        if mk.sum() < 200:
            masks.append(None)
            continue
        ijk = np.argwhere(mk)
        lo = np.maximum(ijk.min(0) - 2, 0)
        hi = np.minimum(ijk.max(0) + 3, s.shape)
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        masks.append((lo, mk[sl].astype(np.float32)))
    return masks, can.affine.astype(np.float64)


def load_aux_teachers(sub, teacher_dirs, qc_map):
    out = []
    for td in P._dirs(teacher_dirs):
        for mod in ("dwi", "adc"):
            seg_path = os.path.join(td, "segs", f"{sub}_{mod}_synthseg.nii.gz")
            if not os.path.exists(seg_path):
                continue
            q = qc_map.get(f"{sub}_{mod}", 0.75)
            if q < P.MIN_TEACHER_QC:
                continue
            masks, A_seg = build_aux_masks_1mm(nib.load(seg_path))
            out.append((mod, q, masks, A_seg))
    return out


def sample_aux_consensus(teachers, lo_p, hi_p, shape_half):
    wx, wy, wz = P.world_axes(lo_p, hi_p, shape_half)
    num = np.zeros((8,) + tuple(shape_half), dtype=np.float32)
    w_tot = 0.0
    for _mod, w, masks, A_seg in teachers:
        w_tot += w
        for c, mk in enumerate(masks):
            num[c] += w * P.sample_mask_world(mk, A_seg, wx, wy, wz)
    return np.clip(num / max(w_tot, 1e-6), 0.0, 1.0)


def process_subject(args_tuple):
    sub, isles_root, teacher_dirs, v5_dir, out_dir, qc_map = args_tuple
    aux_teachers = load_aux_teachers(sub, teacher_dirs, qc_map)
    if not aux_teachers:
        return (sub, 0, "no_teacher")
    done = 0
    for mod_ct, ct_path in P.ct_candidates(isles_root, sub):
        v5_path = os.path.join(v5_dir, f"{sub}_{mod_ct}.npz")
        out_path = os.path.join(out_dir, f"{sub}_{mod_ct}.npz")
        if not (os.path.exists(v5_path) and os.path.exists(ct_path)):
            continue
        d5 = np.load(v5_path)
        lo_w = d5["lo_w"].astype(np.float64)
        hi_w = d5["hi_w"].astype(np.float64)
        m2 = d5["m"]  # [2, 160, 192, 152] uint8
        y4 = d5["y"]  # [4, 160, 192, 152] uint8
        hu_shift = d5["hu_shift"]

        lo_p, hi_p, shape_p = P.with_margin(lo_w, hi_w)
        assert tuple(m2.shape[1:]) == shape_p, f"shape mismatch {m2.shape} vs {shape_p}"
        shape_half = tuple(n // 2 for n in shape_p)

        v, A, sp = P.load_ct(ct_path)
        ch2 = sample_bone_channel(v, A, sp, lo_p, hi_p, shape_p)
        ch2_u8 = np.round(ch2 * 255.0).astype(np.uint8)[None]
        m3 = np.concatenate([m2, ch2_u8], axis=0)  # [3, 160, 192, 152]

        aux = sample_aux_consensus(aux_teachers, lo_p, hi_p, shape_half)
        aux_u8 = np.round(aux * 255.0).astype(np.uint8)  # [8, 80, 96, 76]

        np.savez_compressed(
            out_path,
            m=m3,
            y=y4,
            aux=aux_u8,
            lo_w=d5["lo_w"],
            hi_w=d5["hi_w"],
            hu_shift=hu_shift,
        )
        done += 1
    return (sub, done, "ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--isles-root", default="data/isles24/train")
    ap.add_argument("--teacher-dir", nargs="+", default=["data/m1_synthseg/isles24_mri"])
    ap.add_argument("--v5-dir", default="data/m1_dataset_v5")
    ap.add_argument("--out-dir", default="data/m1_dataset_v7")
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    # Copy manifest.json verbatim so usable_paths() and box metadata match v5 identically
    shutil.copy2(os.path.join(args.v5_dir, "manifest.json"), os.path.join(args.out_dir, "manifest.json"))

    qc_map = P.load_qc_map(args.teacher_dir)
    subs = sorted({os.path.basename(p).split("_")[0] for p in glob.glob(os.path.join(args.v5_dir, "sub-stroke*.npz"))})
    print(f"Building v7 dataset (3ch + 8ch half-res aux) for {len(subs)} subjects with {args.workers} workers...", flush=True)
    t0 = time.time()
    tasks = [(s, args.isles_root, args.teacher_dir, args.v5_dir, args.out_dir, qc_map) for s in subs]
    tot_scans = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for idx, (sub, n, st) in enumerate(ex.map(process_subject, tasks), 1):
            tot_scans += n
            if idx % 20 == 0 or idx == len(subs):
                print(f"  [{idx:3d}/{len(subs)}] scans={tot_scans} ({time.time()-t0:.1f}s)", flush=True)
    print(f"DONE in {time.time()-t0:.1f}s: {tot_scans} volumes -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
