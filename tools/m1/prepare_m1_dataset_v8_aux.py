#!/usr/bin/env python3
"""Build enhanced 12-channel training-only half-res anatomical auxiliary targets (`data/m1_aux_v8`).

Extends `data/m1_dataset_v7`'s 8-channel `aux` with 4 targeted boundary & flanking channels
motivated by our 298-scan `cv7hybs` error autopsy (20.5% FP in inferior/other cortex,
21.9% FN called S1, 12.9% FP in anterior SFG/cMFG):
  0..7 : exact v7 aux channels (ANT L/R, POST L/R, PARA L/R, Vent/CSF, Cerebral WM)
  8    : INF_ANT_L — inferior-anterior M1 border (parsopercularis 1018 + parstriangularis 1020
         + insula 1035 + rostral middle frontal 1027 cortex + <=4 mm crown WM)
  9    : INF_ANT_R — same on right (2018, 2020, 2035, 2027)
  10   : CS_WALL   — bilateral Central Sulcus interface shell (M1 dilated 3mm AND S1 dilated 3mm)
  11   : PCS_WALL  — bilateral Precentral Sulcus interface shell (M1 dilated 3mm AND ANT dilated 3mm)

All 12 channels are strictly left-right equivariant (flip perm = [1,0,3,2,5,4,6,7,9,8,10,11]),
derived SOLELY from the existing MRI SynthSeg segmentations (`isles24_mri`), and used ONLY
by a training-only auxiliary head discarded on export (0 bytes / 0 FLOPs in WASM).
"""
import argparse
import glob
import os
import time
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

import prepare_m1_dataset as P

INF_GYRI = (
    ("INF_ANT_L", (1018, 1020, 1035, 1027), 2, 1000, 2000),
    ("INF_ANT_R", (2018, 2020, 2035, 2027), 41, 2000, 3000),
)
ANT_IDS_L = (1028, 1003)
ANT_IDS_R = (2028, 2003)


def build_extra4_1mm(seg_img):
    """Build the 4 new auxiliary masks (INF_ANT_L, INF_ANT_R, CS_WALL, PCS_WALL) on SynthSeg 1mm grid."""
    can = nib.as_closest_canonical(seg_img)
    s = np.asarray(can.dataobj, dtype=np.int32)
    sp = np.sqrt((can.affine[:3, :3] ** 2).sum(0))
    masks = []

    # 8, 9: INF_ANT_L / INF_ANT_R
    for _name, ctx_ids, wm_id, lo_ctx, hi_ctx in INF_GYRI:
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

    # 10: CS_WALL (Central Sulcus interface between M1 1024/2024 and S1 1022/2022)
    # 11: PCS_WALL (Precentral Sulcus interface between M1 1024/2024 and ANT SFG+cMFG)
    m1_all = (s == 1024) | (s == 2024)
    if m1_all.sum() < 200:
        masks.extend([None, None])
    else:
        ijk = np.argwhere(m1_all)
        pad = np.ceil(8.0 / sp).astype(int)
        lo = np.maximum(ijk.min(0) - pad, 0)
        hi = np.minimum(ijk.max(0) + pad + 1, s.shape)
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        sc = s[sl]

        cs_wall = np.zeros(sc.shape, dtype=np.float32)
        pcs_wall = np.zeros(sc.shape, dtype=np.float32)
        for m1_id, s1_id, ant_ids in ((1024, 1022, ANT_IDS_L), (2024, 2022, ANT_IDS_R)):
            m1_m = sc == m1_id
            s1_m = sc == s1_id
            ant_m = np.isin(sc, ant_ids)
            if m1_m.sum() < 50:
                continue
            d_m1 = ndi.distance_transform_edt(~m1_m, sampling=sp)
            if s1_m.sum() >= 50:
                d_s1 = ndi.distance_transform_edt(~s1_m, sampling=sp)
                # Smooth Gaussian ribbon centered on the central sulcus interface (<=3.5mm to both)
                w_cs = np.exp(-0.5 * ((d_m1 + d_s1) / 3.0) ** 2) * ((d_m1 <= 4.5) & (d_s1 <= 4.5))
                cs_wall = np.maximum(cs_wall, w_cs.astype(np.float32))
            if ant_m.sum() >= 50:
                d_ant = ndi.distance_transform_edt(~ant_m, sampling=sp)
                w_pcs = np.exp(-0.5 * ((d_m1 + d_ant) / 3.0) ** 2) * ((d_m1 <= 4.5) & (d_ant <= 4.5))
                pcs_wall = np.maximum(pcs_wall, w_pcs.astype(np.float32))
        masks.append((lo, cs_wall))
        masks.append((lo, pcs_wall))

    return masks, can.affine.astype(np.float64)


def load_extra_teachers(sub, teacher_dirs, qc_map):
    out = []
    for td in P._dirs(teacher_dirs):
        for mod in ("dwi", "adc"):
            seg_path = os.path.join(td, "segs", f"{sub}_{mod}_synthseg.nii.gz")
            if not os.path.exists(seg_path):
                continue
            q = qc_map.get(f"{sub}_{mod}", 0.75)
            if q < P.MIN_TEACHER_QC:
                continue
            masks, A_seg = build_extra4_1mm(nib.load(seg_path))
            out.append((mod, q, masks, A_seg))
    return out


def sample_extra4(teachers, lo_p, hi_p, shape_half):
    wx, wy, wz = P.world_axes(lo_p, hi_p, shape_half)
    num = np.zeros((4,) + tuple(shape_half), dtype=np.float32)
    w_tot = 0.0
    for _mod, w, masks, A_seg in teachers:
        w_tot += w
        for c, mk in enumerate(masks):
            num[c] += w * P.sample_mask_world(mk, A_seg, wx, wy, wz)
    return np.clip(num / max(w_tot, 1e-6), 0.0, 1.0)


def process_subject(args_tuple):
    sub, v7_dir, teacher_dirs, out_dir, qc_map = args_tuple
    teachers = load_extra_teachers(sub, teacher_dirs, qc_map)
    if not teachers:
        return (sub, 0)
    done = 0
    for mod in ("ncct", "cta"):
        v7_path = os.path.join(v7_dir, f"{sub}_{mod}.npz")
        if not os.path.exists(v7_path):
            continue
        d7 = np.load(v7_path)
        lo_w = d7["lo_w"].astype(np.float64)
        hi_w = d7["hi_w"].astype(np.float64)
        aux8 = d7["aux"]  # [8, 80, 96, 76] uint8
        lo_p, hi_p, shape_p = P.with_margin(lo_w, hi_w)
        shape_half = tuple(n // 2 for n in shape_p)
        ex4 = sample_extra4(teachers, lo_p, hi_p, shape_half)
        ex4_u8 = np.round(ex4 * 255.0).astype(np.uint8)
        aux12 = np.concatenate([aux8, ex4_u8], axis=0)  # [12, 80, 96, 76]
        np.savez_compressed(os.path.join(out_dir, f"{sub}_{mod}.npz"), aux=aux12)
        done += 1
    return (sub, done)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v7-dir", default="data/m1_dataset_v7")
    ap.add_argument("--teacher-dir", nargs="+", default=["data/m1_synthseg/isles24_mri"])
    ap.add_argument("--out-dir", default="data/m1_aux_v8")
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    qc_map = P.load_qc_map(args.teacher_dir)
    subs = sorted({os.path.basename(p).split("_")[0] for p in glob.glob(os.path.join(args.v7_dir, "sub-stroke*.npz"))})
    print(f"Building 12-ch v8 aux targets for {len(subs)} subjects with {args.workers} workers...", flush=True)
    t0 = time.time()
    tasks = [(s, args.v7_dir, args.teacher_dir, args.out_dir, qc_map) for s in subs]
    tot = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for idx, (_sub, n) in enumerate(ex.map(process_subject, tasks), 1):
            tot += n
            if idx % 30 == 0 or idx == len(subs):
                print(f"  [{idx:3d}/{len(subs)}] scans={tot} ({time.time()-t0:.1f}s)", flush=True)
    print(f"DONE in {time.time()-t0:.1f}s: {tot} files -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
