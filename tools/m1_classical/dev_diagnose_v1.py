#!/usr/bin/env python3
"""Dev-set diagnostic: measure exact pitch-corrected dome coordinates, CSF-ribbon geometry,
and theoretical ceilings (pure 3-axis landmark prior vs oracle dome boundaries + CSF ribbon).

Strictly limited to the 20 frozen dev subjects.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geometry as G
from dev_anatomy_audit import DEV_SUBJECTS, load_teacher_consensus


def analyze_dev_scan(args):
    sub, mod, ct_path, teacher_dir = args
    vol, aff, sp = G.load_ct_canonical(ct_path)
    bf = G.build_brain_frame(vol, aff, sp)
    dome = G.unwrap_cortical_dome(vol, aff, bf, n=200)
    teachers = load_teacher_consensus(sub, teacher_dir, vol.shape, aff)
    if teachers is None:
        return None

    med_r = float(np.nanmedian(dome.r_pial[dome.valid]))
    # Compute 3D pitch-corrected dome coordinates (s_mm, v_mm, depth_mm) for every teacher M1 voxel
    m1_l = teachers["m1_l"]
    m1_r = teachers["m1_r"]
    m1_all = m1_l | m1_r

    pts_ijk = np.argwhere(m1_all)
    pts_w = pts_ijk @ aff[:3, :3].T + aff[:3, 3]
    pts_b = bf.world_to_brain(pts_w)

    v = pts_b - dome.ray_origin_b
    r = np.linalg.norm(v, axis=1)
    uz = np.clip(v[:, 2] / np.maximum(r, 1e-6), -1.0, 1.0)
    r_ang = np.arccos(uz)
    xy = np.hypot(v[:, 0], v[:, 1])
    sc = np.where(xy > 1e-6, r_ang / np.maximum(xy, 1e-6), 0.0)
    u_rad = v[:, 0] * sc
    v_rad = v[:, 1] * sc

    s_mm = np.abs(u_rad) * med_r
    v_mm = v_rad * med_r

    # Look up r_pial
    col = (u_rad + dome.max_rad) / (2.0 * dome.max_rad) * (dome.n - 1)
    row = (dome.max_rad - v_rad) / (2.0 * dome.max_rad) * (dome.n - 1)
    rp_fill = np.where(dome.valid, dome.r_pial, med_r)
    rp = ndi.map_coordinates(rp_fill, [row, col], order=1, mode="nearest")
    depth = rp - r

    # Measure CSF distance of M1 voxels on a tight crop
    lo = np.maximum(pts_ijk.min(axis=0) - 10, 0)
    hi = np.minimum(pts_ijk.max(axis=0) + 11, vol.shape)
    crop = vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    rel = crop - bf.hu_par
    if bf.is_cta:
        ves = (rel > 55.0) & (crop < 280.0)
        cl = np.where(ves, 0.0, np.clip(rel, -45.0, 70.0)).astype(np.float32)
    else:
        cl = np.clip(rel, -45.0, 70.0).astype(np.float32)
    sigs = tuple(0.7 / float(sp[a]) if sp[a] < 1.3 else 0.0 for a in range(3))
    sm = ndi.gaussian_filter(cl, sigma=sigs)
    # Outside-brain / bone OR dark CSF counts as boundary of the cortical ribbon!
    csf_or_out = (sm < -11.0) | (crop > 150.0)
    dt_csf_3d = ndi.distance_transform_edt(~csf_or_out, sampling=sp)
    m1_crop = m1_all[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    dt_m1 = dt_csf_3d[m1_crop]

    # Measure CS (p05 of v_mm) and PreCS (p95 of v_mm) across 12 s_mm bins from 0..108 mm
    s_edges = np.linspace(0.0, 108.0, 13)
    prof = []
    for k in range(len(s_edges) - 1):
        sel = (s_mm >= s_edges[k]) & (s_mm < s_edges[k + 1])
        if sel.sum() >= 30:
            prof.append({
                "s_mid": float(0.5 * (s_edges[k] + s_edges[k + 1])),
                "v_p05": float(np.percentile(v_mm[sel], 5)),
                "v_p15": float(np.percentile(v_mm[sel], 15)),
                "v_med": float(np.median(v_mm[sel])),
                "v_p85": float(np.percentile(v_mm[sel], 85)),
                "v_p95": float(np.percentile(v_mm[sel], 95)),
                "d_p90": float(np.percentile(depth[sel], 90)),
                "z_p95": float(np.percentile(-pts_b[sel, 2], 95)),
            })

    # Also measure oracle CS/PreCS on the dome + check sulc_comb right on true CS!
    # Map s1_l | s1_r too
    s1_all = teachers["s1_l"] | teachers["s1_r"]
    p_s1 = np.argwhere(s1_all)
    pb_s1 = bf.world_to_brain(p_s1 @ aff[:3, :3].T + aff[:3, 3])
    v_s1 = pb_s1 - dome.ray_origin_b
    r_s1 = np.linalg.norm(v_s1, axis=1)
    ra_s1 = np.arccos(np.clip(v_s1[:, 2] / np.maximum(r_s1, 1e-6), -1.0, 1.0))
    xy_s1 = np.hypot(v_s1[:, 0], v_s1[:, 1])
    sc_s1 = np.where(xy_s1 > 1e-6, ra_s1 / np.maximum(xy_s1, 1e-6), 0.0)
    s_s1 = np.abs(v_s1[:, 0] * sc_s1) * med_r
    v_s1_mm = (v_s1[:, 1] * sc_s1) * med_r

    cs_boundary = []
    for k in range(len(s_edges) - 1):
        sm1 = (s_mm >= s_edges[k]) & (s_mm < s_edges[k + 1])
        ss1 = (s_s1 >= s_edges[k]) & (s_s1 < s_edges[k + 1])
        if sm1.sum() >= 30 and ss1.sum() >= 30:
            # Midpoint between p15(M1) and p85(S1) is the exact Central Sulcus!
            cs_v = 0.5 * (float(np.percentile(v_mm[sm1], 15)) + float(np.percentile(v_s1_mm[ss1], 85)))
            pre_v = float(np.percentile(v_mm[sm1], 92))
            cs_boundary.append({
                "s_mid": float(0.5 * (s_edges[k] + s_edges[k + 1])),
                "cs_v": cs_v,
                "pre_v": pre_v,
                "width": pre_v - cs_v,
            })

    return {
        "sub": sub,
        "mod": mod,
        "pitch": round(bf.pitch_deg, 2),
        "med_r": round(med_r, 1),
        "v_med_all": round(float(np.median(v_mm)), 2),
        "dt_csf_p50_p75_p90_p95": [round(float(x), 2) for x in np.percentile(dt_m1, [50, 75, 90, 95])],
        "prof": prof,
        "cs_boundary": cs_boundary,
    }


def main():
    base = os.environ.get("BUCKET_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data"))
    teacher_dir = os.path.join(base, "m1_synthseg/isles24_mri")
    tasks = []
    for sub in DEV_SUBJECTS:
        ncct = os.path.join(base, f"isles24/train/raw_data/{sub}/ses-01/{sub}_ses-01_ncct.nii.gz")
        if os.path.exists(ncct):
            tasks.append((sub, "ncct", ncct, teacher_dir))
        cta = os.path.join(base, f"isles24/train/derivatives/{sub}/ses-01/{sub}_ses-01_space-ncct_cta.nii.gz")
        if os.path.exists(cta):
            tasks.append((sub, "cta", cta, teacher_dir))

    n_w = min(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")), len(tasks))
    with ProcessPoolExecutor(max_workers=n_w) as ex:
        rows = [r for r in ex.map(analyze_dev_scan, tasks) if r is not None]

    for mod in ("ncct", "cta"):
        mr = [r for r in rows if r["mod"] == mod]
        vm = np.array([r["v_med_all"] for r in mr])
        pt = np.array([r["pitch"] for r in mr])
        dt = np.mean([r["dt_csf_p50_p75_p90_p95"] for r in mr], axis=0)
        print(f"\n=== {mod.upper()} (n={len(mr)}) ===")
        print(f"  v_med_all (mm on pitch-corrected dome): mean={vm.mean():+.2f} std={vm.std():.2f} mm | corr(v_med, pitch)={np.corrcoef(vm, pt)[0,1]:+.3f}")
        print(f"  3D dist_to_CSF of M1 (p50/75/90/95): {dt.round(2)} mm")

    print("\nEXACT PITCH-CORRECTED DOME BOUNDARIES (NCCT, n=20):")
    print("  s_mid  |  CS_v (mean±std)  | PreCS_v (mean±std) | Width (mm) | d_p90 | z_p95")
    by_s_b = {}
    by_s_p = {}
    for r in rows:
        if r["mod"] != "ncct":
            continue
        for b in r["cs_boundary"]:
            by_s_b.setdefault(b["s_mid"], []).append(b)
        for p in r["prof"]:
            by_s_p.setdefault(p["s_mid"], []).append(p)
    for sm in sorted(by_s_p):
        ps = by_s_p[sm]
        bs = by_s_b.get(sm, [])
        if bs:
            cs_m = np.mean([b["cs_v"] for b in bs])
            cs_s = np.std([b["cs_v"] for b in bs])
            pr_m = np.mean([b["pre_v"] for b in bs])
            pr_s = np.std([b["pre_v"] for b in bs])
            wm = np.mean([b["width"] for b in bs])
        else:
            cs_m = np.mean([p["v_p15"] for p in ps])
            cs_s = np.std([p["v_p15"] for p in ps])
            pr_m = np.mean([p["v_p95"] for p in ps])
            pr_s = np.std([p["v_p95"] for p in ps])
            wm = pr_m - cs_m
        print(f"  {sm:5.1f}  | {cs_m:+6.2f} ± {cs_s:4.2f} mm | {pr_m:+6.2f} ± {pr_s:4.2f} mm  |  {wm:5.1f} mm  | {np.mean([p['d_p90'] for p in ps]):4.1f}  | {np.mean([p['z_p95'] for p in ps]):4.1f}")

    # Linear fit of CS_v vs s_mid
    xs = sorted(by_s_b)
    ys_cs = [np.mean([b["cs_v"] for b in by_s_b[x]]) for x in xs]
    ys_pr = [np.mean([b["pre_v"] for b in by_s_b[x]]) for x in xs]
    sl_cs, b_cs = np.polyfit(xs, ys_cs, 1)
    sl_pr, b_pr = np.polyfit(xs, ys_pr, 1)
    print(f"\nLINEAR FIT CS_v(s)    = {b_cs:+.2f} + {sl_cs:+.4f} * s_mm")
    print(f"LINEAR FIT PreCS_v(s) = {b_pr:+.2f} + {sl_pr:+.4f} * s_mm")


if __name__ == "__main__":
    main()
