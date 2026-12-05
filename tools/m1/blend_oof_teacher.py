#!/usr/bin/env python3
"""Blend multi-architecture OOF teacher probabilities + cross-modal NCCT<->CTA world-space consensus.

For every subject `s`:
  1. Combines multiple strictly-OOF model families (e.g., 0.65 * cv7xl + 0.35 * cv7hyb) on each
     scan's own canonical master grid [4, 128, 160, 96].
  2. Warps the paired NCCT <-> CTA ensemble probabilities into each other's exact canonical box
     in patient world mm using `(lo_w, hi_w)` stored in `data/m1_dataset_v7`, then blends:
       - CTA target  = (1 - cta_from_ncct) * p_cta  + cta_from_ncct * warp(p_ncct -> cta_box)
       - NCCT target = (1 - ncct_from_cta) * p_ncct + ncct_from_cta * warp(p_cta  -> ncct_box)
  3. Reports exact OOF Dice of each individual teacher, the multi-arch ensemble, and the
     cross-modal ensemble against the MRI teacher ground truth so every blending gain is verified!
"""
import argparse
import glob
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage as ndi

MASTER = (128, 160, 96)
MARGIN_LO = (16, 16, 40)


def warp_master(p_src, lo_src, hi_src, lo_dst, hi_dst):
    """Trilinear warp of [C, 128, 160, 96] from src world box to dst world box."""
    span_src = (hi_src - lo_src).astype(np.float64)
    span_dst = (hi_dst - lo_dst).astype(np.float64)
    axes = []
    for a in range(3):
        w_dst = lo_dst[a] + (np.arange(MASTER[a], dtype=np.float64) + 0.5) / MASTER[a] * span_dst[a]
        f_src = (w_dst - lo_src[a]) / span_src[a] * MASTER[a] - 0.5
        axes.append(f_src)
    FX, FY, FZ = np.meshgrid(*axes, indexing="ij", sparse=True)
    FX, FY, FZ = np.broadcast_arrays(FX, FY, FZ)
    out = np.empty_like(p_src, dtype=np.float32)
    for c in range(p_src.shape[0]):
        out[c] = ndi.map_coordinates(p_src[c], [FX, FY, FZ], order=1, mode="constant", cval=0.0)
    return out


def dice_lr(p4, y4):
    # Argmax over 5 classes [bg, M1_L, M1_R, S1_L, S1_R]
    bg = np.clip(1.0 - p4.sum(0, keepdims=True), 0.0, 1.0)
    lab = np.concatenate([bg, p4], axis=0).argmax(0)
    gt = y4 >= 0.5
    ds = []
    for c in range(2):
        pm, gm = (lab == c + 1), gt[c]
        ds.append(float(2.0 * (pm & gm).sum() / max(1, int(pm.sum()) + int(gm.sum()))))
    return ds


def process_sub(args_t):
    sub, data_dir, oof_dirs, weights, out_dir, cta_from_ncct, ncct_from_cta = args_t
    scans = {}
    stats = []
    for mod in ("ncct", "cta"):
        dp = os.path.join(data_dir, f"{sub}_{mod}.npz")
        if not os.path.exists(dp):
            continue
        d = np.load(dp)
        (x0, y0, z0), (nx, ny, nz) = MARGIN_LO, MASTER
        y4 = d["y"][:, x0:x0 + nx, y0:y0 + ny, z0:z0 + nz].astype(np.float32) / 255.0
        lo_w, hi_w = d["lo_w"].astype(np.float64), d["hi_w"].astype(np.float64)
        ens = np.zeros((4,) + MASTER, dtype=np.float32)
        w_sum = 0.0
        indiv = {}
        for odir, w in zip(oof_dirs, weights):
            op = os.path.join(odir, f"{sub}_{mod}.npz")
            if os.path.exists(op):
                pi = np.load(op)["p"].astype(np.float32) / 255.0
                ens += w * pi
                w_sum += w
                indiv[os.path.basename(odir)] = dice_lr(pi, y4)
        if w_sum <= 0.0:
            continue
        ens /= w_sum
        scans[mod] = (ens, y4, lo_w, hi_w, indiv)

    for mod in list(scans.keys()):
        ens, y4, lo_w, hi_w, indiv = scans[mod]
        other = "cta" if mod == "ncct" else "ncct"
        alpha = ncct_from_cta if mod == "ncct" else cta_from_ncct
        if other in scans and alpha > 0.0:
            p_oth, _, lo_o, hi_o, _ = scans[other]
            p_w = warp_master(p_oth, lo_o, hi_o, lo_w, hi_w)
            blended = (1.0 - alpha) * ens + alpha * p_w
        else:
            blended = ens
        # Normalize foreground sum <= 1
        s = blended.sum(0)
        over = s > 1.0
        if over.any():
            blended[:, over] /= s[over]
        np.savez_compressed(
            os.path.join(out_dir, f"{sub}_{mod}.npz"),
            p=np.round(np.clip(blended, 0.0, 1.0) * 255.0).astype(np.uint8),
        )
        stats.append((sub, mod, indiv, dice_lr(ens, y4), dice_lr(blended, y4)))
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/m1_dataset_v7")
    ap.add_argument("--oof-dirs", nargs="+", required=True)
    ap.add_argument("--weights", nargs="+", type=float)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cta-from-ncct", type=float, default=0.45)
    ap.add_argument("--ncct-from-cta", type=float, default=0.20)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    weights = args.weights or [1.0] * len(args.oof_dirs)
    assert len(weights) == len(args.oof_dirs)
    os.makedirs(args.out_dir, exist_ok=True)
    subs = sorted({os.path.basename(p).split("_")[0] for p in glob.glob(os.path.join(args.oof_dirs[0], "sub-*.npz"))})
    t0 = time.time()
    tasks = [(s, args.data_dir, args.oof_dirs, weights, args.out_dir, args.cta_from_ncct, args.ncct_from_cta) for s in subs]
    all_st = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for st in ex.map(process_sub, tasks):
            all_st.extend(st)

    print(f"Blended {len(all_st)} scans ({len(subs)} subs) in {time.time()-t0:.1f}s -> {args.out_dir}")
    for mod_f in ("all", "ncct", "cta"):
        sel = [x for x in all_st if mod_f == "all" or x[1] == mod_f]
        if not sel:
            continue
        names = list(sel[0][2].keys())
        parts = [f"{nm}={np.mean([x[2][nm] for x in sel]):.4f}" for nm in names if all(nm in x[2] for x in sel)]
        d_ens = np.mean([x[3] for x in sel])
        d_xmd = np.mean([x[4] for x in sel])
        print(f"  [{mod_f:4s} n={len(sel):3d}] {' '.join(parts)} | ens={d_ens:.4f} | xmod_ens={d_xmd:.4f}")


if __name__ == "__main__":
    main()
