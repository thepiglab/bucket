#!/usr/bin/env python3
"""Dev-set-only anatomical & geometric audit for designing the non-ML M1 segmenter.

Strictly limited to the 20 frozen dev subjects (sub-stroke0001..0019 + 0188, 0189).
The remaining 129 ISLES'24 subjects are NEVER touched during design or parameter tuning.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geometry as G

# Frozen 20-subject dev split (leaving 129 subjects / 258 scans completely blind for final eval)
DEV_SUBJECTS = [
    "sub-stroke0001", "sub-stroke0002", "sub-stroke0003", "sub-stroke0004", "sub-stroke0005",
    "sub-stroke0006", "sub-stroke0007", "sub-stroke0008", "sub-stroke0009", "sub-stroke0010",
    "sub-stroke0011", "sub-stroke0012", "sub-stroke0013", "sub-stroke0014", "sub-stroke0015",
    "sub-stroke0016", "sub-stroke0017", "sub-stroke0019", "sub-stroke0188", "sub-stroke0189",
]

M1_L, M1_R = 1024, 2024
S1_L, S1_R = 1022, 2022

# Exact same gyrus definition as tools/m1/prepare_m1_dataset.py::GYRI
# (cortex label + <= 5 mm gyral white-matter crown closest to that gyrus)
GYRI_DEF = (
    ("m1_l", 1024, 2, 1000, 2000),
    ("m1_r", 2024, 41, 2000, 3000),
    ("s1_l", 1022, 2, 1000, 2000),
    ("s1_r", 2022, 41, 2000, 3000),
)


def _load_qc_scores(teacher_dir: str) -> dict:
    import glob
    qc = {}
    for p in sorted(glob.glob(os.path.join(teacher_dir, "qc_shard_*.csv"))):
        with open(p) as fp:
            fp.readline()
            for line in fp:
                parts = line.strip().split(",")
                if len(parts) >= 9:
                    try:
                        qc[parts[0]] = float(np.mean([float(x) for x in parts[1:9]]))
                    except ValueError:
                        pass
    return qc


def _build_solid_gyri(arr: np.ndarray, sp: np.ndarray) -> dict:
    """Build solid precentral/postcentral gyrus masks (cortex + <= 5 mm gyral WM crown),
    matching tools/m1/prepare_m1_dataset.py::build_solid_gyri_1mm identically for apples-to-apples eval."""
    out = {}
    for key, ctx_id, wm_id, lo_ctx, hi_ctx in GYRI_DEF:
        ctx = arr == ctx_id
        if ctx.sum() < 200:
            out[key] = np.zeros(arr.shape, dtype=np.float32)
            continue
        other_ctx = (arr >= lo_ctx) & (arr < hi_ctx) & (arr != ctx_id)
        wm = arr == wm_id
        ijk = np.argwhere(ctx)
        pad = np.ceil(8.0 / sp).astype(int)
        lo = np.maximum(ijk.min(axis=0) - pad, 0)
        hi = np.minimum(ijk.max(axis=0) + pad + 1, arr.shape)
        sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
        d_own = ndi.distance_transform_edt(~ctx[sl], sampling=sp)
        d_oth = ndi.distance_transform_edt(~other_ctx[sl], sampling=sp)
        crown_wm = wm[sl] & (d_own <= 5.0) & (d_own < d_oth)
        m = np.zeros(arr.shape, dtype=np.float32)
        m[sl] = (ctx[sl] | crown_wm).astype(np.float32)
        out[key] = m
    return out


def load_teacher_consensus(sub: str, teacher_dir: str, ref_shape: tuple, ref_aff: np.ndarray, solid: bool = True):
    """Load QC-weighted DWI + ADC SynthSeg MRI solid-gyrus consensus resampled to ref CT grid.

    Matches tools/m1/eval_m1_native.py::teacher_on_grid for exact apples-to-apples scoring.
    """
    qc_map = _load_qc_scores(teacher_dir)
    out = {k: np.zeros(ref_shape, dtype=np.float32) for k in ("m1_l", "m1_r", "s1_l", "s1_r")}
    w_tot = 0.0
    for mod in ("dwi", "adc"):
        p = os.path.join(teacher_dir, "segs", f"{sub}_{mod}_synthseg.nii.gz")
        if not os.path.exists(p):
            continue
        q = qc_map.get(f"{sub}_{mod}", 0.75)
        if q < 0.45:
            continue
        img = nib.as_closest_canonical(nib.load(p))
        arr = np.asarray(img.dataobj, dtype=np.int32)
        taff = img.affine.astype(np.float64)
        tsp = np.sqrt((taff[:3, :3] ** 2).sum(axis=0))
        masks = _build_solid_gyri(arr, tsp) if solid else {
            "m1_l": (arr == M1_L).astype(np.float32),
            "m1_r": (arr == M1_R).astype(np.float32),
            "s1_l": (arr == S1_L).astype(np.float32),
            "s1_r": (arr == S1_R).astype(np.float32),
        }
        same_grid = (arr.shape == ref_shape) and np.allclose(taff, ref_aff, atol=1e-2)
        if same_grid:
            for k in out:
                out[k] += q * masks[k]
        else:
            M = np.linalg.inv(taff) @ ref_aff
            for k in out:
                w = ndi.affine_transform(
                    masks[k], M[:3, :3], offset=M[:3, 3],
                    output_shape=ref_shape, order=1, mode="constant", cval=0.0,
                )
                out[k] += q * w
        w_tot += q
    if w_tot <= 0.0:
        return None
    return {k: ((v / w_tot) >= 0.5) for k, v in out.items()}


def analyze_one(args):
    sub, mod, ct_path, teacher_dir, save_plot_dir = args
    t0 = time.time()
    vol, aff, sp = G.load_ct_canonical(ct_path)
    bf = G.build_brain_frame(vol, aff, sp)
    dome = G.unwrap_cortical_dome(vol, aff, bf, n=200)
    teachers = load_teacher_consensus(sub, teacher_dir, vol.shape, aff)
    if teachers is None:
        return {"sub": sub, "mod": mod, "error": "no teacher"}

    # Project teacher M1 & S1 onto the dome across depths 0..22 mm
    Ainv = np.linalg.inv(aff)
    orig_w = bf.brain_to_world(dome.ray_origin_b)
    orig_vox = orig_w @ Ainv[:3, :3].T + Ainv[:3, 3]
    in_disk = dome.valid
    dirs_b = np.stack([dome.ux[in_disk], dome.uy[in_disk], dome.uz[in_disk]], axis=-1).astype(np.float64)
    dirs_vox = (dirs_b @ bf.R) @ Ainv[:3, :3].T
    rp_valid = dome.r_pial[in_disk]
    depths = np.arange(0.0, 24.0, 1.0, dtype=np.float64)

    # Sample teacher labels along dome rays [M, D]
    m_rays = dirs_b.shape[0]
    m1_l_dome = np.zeros((dome.n, dome.n), dtype=np.float32)
    m1_r_dome = np.zeros((dome.n, dome.n), dtype=np.float32)
    s1_l_dome = np.zeros((dome.n, dome.n), dtype=np.float32)
    s1_r_dome = np.zeros((dome.n, dome.n), dtype=np.float32)
    depth_hist = np.zeros(len(depths), dtype=np.float64)

    lab_vol = np.zeros(vol.shape, dtype=np.uint8)
    lab_vol[teachers["s1_l"]] = 3
    lab_vol[teachers["s1_r"]] = 4
    lab_vol[teachers["m1_l"]] = 1
    lab_vol[teachers["m1_r"]] = 2

    idx_flat = np.flatnonzero(in_disk)
    chunk = 4096
    for s0 in range(0, m_rays, chunk):
        s1 = min(m_rays, s0 + chunk)
        r_d = rp_valid[s0:s1, None] - depths[None, :]
        vox = orig_vox[None, None, :] + dirs_vox[s0:s1, None, :] * r_d[:, :, None]
        lv = ndi.map_coordinates(lab_vol, [vox[..., 0], vox[..., 1], vox[..., 2]], order=0, mode="constant", cval=0)
        m1l = (lv == 1)
        m1r = (lv == 2)
        s1l = (lv == 3)
        s1r = (lv == 4)
        depth_hist += (m1l | m1r).sum(axis=0)
        sub_idx = idx_flat[s0:s1]
        m1_l_dome.ravel()[sub_idx] = m1l[:, 1:18].mean(axis=1)
        m1_r_dome.ravel()[sub_idx] = m1r[:, 1:18].mean(axis=1)
        s1_l_dome.ravel()[sub_idx] = s1l[:, 1:18].mean(axis=1)
        s1_r_dome.ravel()[sub_idx] = s1r[:, 1:18].mean(axis=1)

    # Measure M1 geometry in brain-frame coordinates directly from 3D teacher voxels
    vox_cm3 = float(sp[0] * sp[1] * sp[2]) / 1000.0
    m1_all = teachers["m1_l"] | teachers["m1_r"]
    pts_ijk = np.argwhere(m1_all)
    pts_w = pts_ijk @ aff[:3, :3].T + aff[:3, 3]
    pts_b = bf.world_to_brain(pts_w)  # [N, 3]: X (L->R), Y (P->A, 0=AP mid), Z (0=vertex, neg down)

    # Normalized AP (0 = occipital, 1 = frontal) and lateral |X| / (LR_span/2)
    ap_norm = (pts_b[:, 1] - bf.ap_lo) / max(bf.ap_span, 1.0)
    abs_x = np.abs(pts_b[:, 0])
    z_down = -pts_b[:, 2]

    # Bin by lateral distance |X| in 8 bands from 0..64 mm -> measure median AP_norm, AP_width, Z_down
    lat_bins = np.linspace(0.0, 64.0, 9)
    lat_profile = []
    for k in range(len(lat_bins) - 1):
        sel = (abs_x >= lat_bins[k]) & (abs_x < lat_bins[k + 1])
        if sel.sum() >= 20:
            lat_profile.append({
                "x_mid": float(0.5 * (lat_bins[k] + lat_bins[k + 1])),
                "ap_p10": float(np.percentile(ap_norm[sel], 10)),
                "ap_med": float(np.median(ap_norm[sel])),
                "ap_p90": float(np.percentile(ap_norm[sel], 90)),
                "ap_width_mm": float((np.percentile(pts_b[sel, 1], 90) - np.percentile(pts_b[sel, 1], 10))),
                "z_p10": float(np.percentile(z_down[sel], 10)),
                "z_med": float(np.median(z_down[sel])),
                "z_p90": float(np.percentile(z_down[sel], 90)),
                "frac": float(sel.mean()),
            })

    # Measure fraction on medial interhemispheric wall (|X| < 10 mm)
    medial_frac = float((abs_x < 10.0).mean())
    # Measure HU stats of M1 vs S1 vs neighboring parenchyma
    hu_m1 = vol[m1_all] - bf.hu_par
    # Save visual dome overlay for selected subjects
    if save_plot_dir and mod in ("ncct", "cta") and sub in ("sub-stroke0001", "sub-stroke0003", "sub-stroke0007", "sub-stroke0012", "sub-stroke0188", "sub-stroke0189"):
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor="black")
        surf = np.where(dome.valid, np.clip(dome.hu_stack[2:10], -35, 20).mean(axis=0), np.nan)
        vmin, vmax = np.nanpercentile(surf, [5, 92])
        for ax, img_arr, cmap, title in [
            (axes[0], surf, "gray", f"{sub} {mod}: pial 2-9mm HU + M1/S1"),
            (axes[1], np.where(dome.valid, dome.sulc_comb, np.nan), "magma", f"sulc_comb (cta={bf.is_cta}, mad={bf.hu_mad:.1f})"),
            (axes[2], np.where(dome.valid, dome.sulc_deep, np.nan), "inferno", f"sulc_deep (yaw={bf.yaw_deg:+.1f} roll={bf.roll_deg:+.1f} pitch={bf.pitch_deg:+.1f})"),
        ]:
            lo = vmin if cmap == "gray" else 0.0
            hi = vmax if cmap == "gray" else float(np.nanpercentile(img_arr, 98))
            ax.imshow(img_arr, cmap=cmap, vmin=lo, vmax=hi)
            ax.axvline(dome.n / 2, color="cyan", lw=0.6, ls="--", alpha=0.5)
            for m, col, ls in [(m1_l_dome, "#ff4060", "-"), (m1_r_dome, "#40a0ff", "-"),
                               (s1_l_dome, "#ffe000", ":"), (s1_r_dome, "#ffe000", ":")]:
                if m.max() > 0.12:
                    ax.contour(m, levels=[0.12], colors=[col], linewidths=1.3, linestyles=ls)
            ax.set_title(title, color="w", fontsize=9)
            ax.axis("off")
        plt.tight_layout()
        fig.savefig(os.path.join(save_plot_dir, f"{sub}_{mod}_dome.png"), dpi=100, facecolor="black")
        plt.close(fig)

    # Also evaluate sulc_comb right along the M1-S1 boundary (Central Sulcus) vs inside M1!
    m1_2d = (m1_l_dome > 0.15) | (m1_r_dome > 0.15)
    s1_2d = (s1_l_dome > 0.15) | (s1_r_dome > 0.15)
    cs_band = ndi.binary_dilation(m1_2d, iterations=2) & ndi.binary_dilation(s1_2d, iterations=2)
    sulc_on_cs = float(dome.sulc_comb[cs_band].mean()) if cs_band.any() else 0.0
    sulc_in_m1 = float(dome.sulc_comb[m1_2d & (~cs_band)].mean()) if (m1_2d & (~cs_band)).any() else 0.0
    sulc_bg = float(dome.sulc_comb[dome.valid].mean()) if dome.valid.any() else 0.0

    # Measure radial coverage: what fraction of 3D M1 voxels fall within [0..22 mm] below r_pial?
    rel_o = pts_b - dome.ray_origin_b
    rr = np.linalg.norm(rel_o, axis=1)
    # Approximate polar angle
    uz_p = rel_o[:, 2] / np.maximum(rr, 1e-6)
    ang_deg = np.degrees(np.arccos(np.clip(uz_p, -1.0, 1.0)))

    return {
        "sub": sub,
        "mod": mod,
        "sec": round(time.time() - t0, 2),
        "hu_par": round(bf.hu_par, 1),
        "hu_mad": round(bf.hu_mad, 1),
        "is_cta": bf.is_cta,
        "yaw": round(bf.yaw_deg, 2),
        "roll": round(bf.roll_deg, 2),
        "pitch": round(bf.pitch_deg, 2),
        "ap_span": round(bf.ap_span, 1),
        "lr_span": round(bf.lr_span, 1),
        "vent_cm3": round(bf.vent_vol_cm3, 1),
        "vent_ap_lo_norm": round((bf.vent_ap_lo - bf.ap_lo) / bf.ap_span, 3) if bf.vent_ap_lo is not None else None,
        "vent_ap_hi_norm": round((bf.vent_ap_hi - bf.ap_lo) / bf.ap_span, 3) if bf.vent_ap_hi is not None else None,
        "vent_si_top": round(bf.vent_si_top, 1) if bf.vent_si_top is not None else None,
        "m1_cm3_L": round(float(teachers["m1_l"].sum()) * vox_cm3, 2),
        "m1_cm3_R": round(float(teachers["m1_r"].sum()) * vox_cm3, 2),
        "medial_frac": round(medial_frac, 3),
        "m1_ang_p95": round(float(np.percentile(ang_deg, 95)), 1),
        "m1_z_p05_p50_p95": [round(float(x), 1) for x in np.percentile(z_down, [5, 50, 95])],
        "m1_ap_norm_med": round(float(np.median(ap_norm)), 3),
        "m1_hu_rel_p10_p50_p90": [round(float(x), 1) for x in np.percentile(hu_m1, [10, 50, 90])],
        "sulc_on_cs": round(sulc_on_cs, 3),
        "sulc_in_m1": round(sulc_in_m1, 3),
        "sulc_bg": round(sulc_bg, 3),
        "depth_hist": [int(x) for x in depth_hist],
        "lat_profile": lat_profile,
    }


def main():
    base = os.environ.get("BUCKET_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data"))
    teacher_dir = os.path.join(base, "m1_synthseg/isles24_mri")
    out_dir = os.path.join(base, "m1_classical/dev_audit")
    plot_dir = os.path.join(out_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    tasks = []
    for sub in DEV_SUBJECTS:
        ncct = os.path.join(base, f"isles24/train/raw_data/{sub}/ses-01/{sub}_ses-01_ncct.nii.gz")
        cta = os.path.join(base, f"isles24/train/derivatives/{sub}/ses-01/{sub}_ses-01_space-ncct_cta.nii.gz")
        if os.path.exists(ncct):
            tasks.append((sub, "ncct", ncct, teacher_dir, plot_dir))
        if os.path.exists(cta):
            tasks.append((sub, "cta", cta, teacher_dir, plot_dir))

    print(f"Running dev anatomy audit on {len(tasks)} scans ({len(DEV_SUBJECTS)} dev subjects)...", flush=True)
    n_workers = min(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")), len(tasks))
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        rows = list(ex.map(analyze_one, tasks))

    with open(os.path.join(out_dir, "dev_audit.json"), "w") as f:
        json.dump(rows, f, indent=2)

    ok = [r for r in rows if "error" not in r]
    print(f"\nCompleted {len(ok)}/{len(tasks)} scans.")
    for mod in ("ncct", "cta"):
        mr = [r for r in ok if r["mod"] == mod]
        print(f"\n=== {mod.upper()} (n={len(mr)}) ===")
        print(f"  sec/scan: med={np.median([r['sec'] for r in mr]):.2f}s")
        print(f"  sulc_on_cs={np.mean([r['sulc_on_cs'] for r in mr]):.3f} vs sulc_in_m1={np.mean([r['sulc_in_m1'] for r in mr]):.3f} vs bg={np.mean([r['sulc_bg'] for r in mr]):.3f}")
        print(f"  m1_ap_norm_med: mean={np.mean([r['m1_ap_norm_med'] for r in mr]):.3f} std={np.std([r['m1_ap_norm_med'] for r in mr]):.3f}")
        print(f"  medial_frac (|x|<10mm): mean={np.mean([r['medial_frac'] for r in mr]):.3f}")
        print(f"  m1_ang_p95: mean={np.mean([r['m1_ang_p95'] for r in mr]):.1f} deg (max={max(r['m1_ang_p95'] for r in mr):.1f})")
        print(f"  m1_z_p05/50/95: {np.mean([r['m1_z_p05_p50_p95'] for r in mr], axis=0).round(1)}")
        print(f"  m1_hu_rel p10/50/90: {np.mean([r['m1_hu_rel_p10_p50_p90'] for r in mr], axis=0).round(1)}")

    # Aggregate depth distribution across all dev scans
    dh = np.sum([r["depth_hist"] for r in ok], axis=0)
    dh_frac = dh / max(dh.sum(), 1)
    print("\nDepth below r_pial (mm) fraction of M1 voxels:")
    for d_mm, fr in enumerate(dh_frac):
        print(f"  d={d_mm:2d}mm: {fr*100:5.2f}%  (cum={dh_frac[:d_mm+1].sum()*100:5.1f}%)")

    # Aggregate lateral profile (medial -> lateral)
    print("\nLateral profile (|X| mm -> AP_norm p10 / med / p90, width_mm, Z_down p10 / med / p90):")
    by_x = {}
    for r in ok:
        if r["mod"] != "ncct":
            continue
        for b in r["lat_profile"]:
            by_x.setdefault(b["x_mid"], []).append(b)
    for xm in sorted(by_x):
        bs = by_x[xm]
        print(f"  |X|={xm:4.1f}mm (n={len(bs):2d}): AP=[{np.mean([b['ap_p10'] for b in bs]):.3f}, {np.mean([b['ap_med'] for b in bs]):.3f}±{np.std([b['ap_med'] for b in bs]):.3f}, {np.mean([b['ap_p90'] for b in bs]):.3f}] "
              f"W={np.mean([b['ap_width_mm'] for b in bs]):.1f}mm | Z_down=[{np.mean([b['z_p10'] for b in bs]):.1f}, {np.mean([b['z_med'] for b in bs]):.1f}, {np.mean([b['z_p90'] for b in bs]):.1f}]")

    # Check correlation between m1_ap_norm_med and pitch / vent_ap_lo / vent_ap_hi
    nc = [r for r in ok if r["mod"] == "ncct" and r["vent_ap_lo_norm"] is not None]
    if len(nc) >= 8:
        y = np.array([r["m1_ap_norm_med"] for r in nc])
        for feat_name in ("pitch", "vent_ap_lo_norm", "vent_ap_hi_norm", "vent_si_top"):
            x = np.array([r[feat_name] for r in nc])
            corr = float(np.corrcoef(x, y)[0, 1])
            print(f"  corr(m1_ap_norm_med, {feat_name:16s}) = {corr:+.3f}")

    # Check NCCT vs CTA yaw/roll agreement on same subject
    by_sub = {}
    for r in ok:
        by_sub.setdefault(r["sub"], {})[r["mod"]] = r
    dyaw = [abs(v["ncct"]["yaw"] - v["cta"]["yaw"]) for v in by_sub.values() if "ncct" in v and "cta" in v]
    droll = [abs(v["ncct"]["roll"] - v["cta"]["roll"]) for v in by_sub.values() if "ncct" in v and "cta" in v]
    print(f"\nSame-subject NCCT vs CTA alignment diff: yaw med={np.median(dyaw):.2f} max={np.max(dyaw):.2f} deg | roll med={np.median(droll):.2f} max={np.max(droll):.2f} deg")


if __name__ == "__main__":
    main()
