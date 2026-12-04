#!/usr/bin/env python3
"""Test skull-base / Fronto-Occipital pitch alignment on the 20 dev subjects (NCCT vs CTA consistency)
and build the single canonical multi-channel brain template strictly from the 20 dev subjects
for classical non-ML Diffeomorphic Demons registration.

The 129 blind test subjects are NEVER touched here.
"""
from __future__ import annotations

import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geometry as G
from dev_anatomy_audit import DEV_SUBJECTS, load_teacher_consensus


def measure_skull_pitches(ic_d: np.ndarray, aff_d: np.ndarray, R_mid: np.ndarray, orig_mid: np.ndarray):
    """Compute 100% bone-defined (NCCT == CTA) sagittal pitch estimates from intracranial cavity ic_d."""
    pts_ijk = np.argwhere(ic_d)
    pts_w = pts_ijk @ aff_d[:3, :3].T + aff_d[:3, 3]
    pts_m = (pts_w - orig_mid) @ R_mid.T  # X=LR, Y=AP, Z=SI

    z_top = float(np.percentile(pts_m[:, 2], 99.8))
    # Restrict to cranial cavity down to 115 mm below vertex (excludes variable neck/foramen magnum cutoff)
    cr = pts_m[pts_m[:, 2] >= z_top - 115.0]
    if cr.shape[0] < 300:
        cr = pts_m

    # 1) Fronto-Occipital pole line (anterior 2% pole -> posterior 2% pole)
    y_ant = np.percentile(cr[:, 1], 98.5)
    y_pos = np.percentile(cr[:, 1], 1.5)
    z_ant = float(np.median(cr[cr[:, 1] >= y_ant, 2]))
    z_pos = float(np.median(cr[cr[:, 1] <= y_pos, 2]))
    pitch_fo = math.degrees(math.atan2(z_ant - z_pos, max(float(y_ant - y_pos), 1.0)))

    # 2) Whole-cavity PCA major axis in (Y, Z) plane (down to 115 mm below vertex)
    yz = cr[:, 1:3] - cr[:, 1:3].mean(axis=0)
    vals, vecs = np.linalg.eigh(np.cov(yz.T))
    v_maj = vecs[:, int(np.argmax(vals))]
    if v_maj[0] < 0:
        v_maj = -v_maj
    pitch_pca = math.degrees(math.atan2(float(v_maj[1]), float(v_maj[0])))

    # 3) Orbital-roof / skull-base floor slope (10th percentile of Z across central AP bins)
    #    The anterior cranial fossa sits ~25-30mm higher than posterior fossa, giving a strong monotonic tilt!
    ys = np.linspace(np.percentile(cr[:, 1], 12.0), np.percentile(cr[:, 1], 88.0), 9)
    fy, fz = [], []
    for k in range(len(ys) - 1):
        sel = (cr[:, 1] >= ys[k]) & (cr[:, 1] < ys[k + 1]) & (np.abs(cr[:, 0]) < 45.0)
        if sel.sum() >= 15:
            fy.append(float(cr[sel, 1].mean()))
            fz.append(float(np.percentile(cr[sel, 2], 8.0)))
    pitch_floor = math.degrees(math.atan(float(np.polyfit(fy, fz, 1)[0]))) if len(fy) >= 4 else pitch_pca

    return float(pitch_fo), float(pitch_pca), float(pitch_floor)


# Canonical 1.5 mm isotropic grid in 3-axis brain frame (origin = vertex Z=0, midline X=0, fixed pivot Y=0)
# Covers X in [-76, +76] (102), Y in [-92, +88] (120), Z in [-114, +6] (80)
TPL_ISO = 1.5
TPL_LO = np.array([-76.5, -93.0, -114.0], dtype=np.float64)
TPL_SHAPE = (102, 120, 80)


def extract_canonical_channels(vol: np.ndarray, aff: np.ndarray, sp: np.ndarray, bf: G.BrainFrame, return_fov: bool = False):
    """Extract 4 resolution-invariant structural channels on the canonical 1.5 mm brain grid (zero ML!)."""
    nx, ny, nz = TPL_SHAPE
    gx = TPL_LO[0] + np.arange(nx, dtype=np.float64) * TPL_ISO
    gy = TPL_LO[1] + np.arange(ny, dtype=np.float64) * TPL_ISO
    gz = TPL_LO[2] + np.arange(nz, dtype=np.float64) * TPL_ISO
    BX, BY, BZ = np.meshgrid(gx, gy, gz, indexing="ij")
    pts_w = np.stack([BX, BY, BZ], axis=-1) @ bf.R + bf.origin_w

    Ainv = np.linalg.inv(aff)
    pts_v = pts_w @ Ainv[:3, :3].T + Ainv[:3, 3]
    vnx, vny, vnz = vol.shape
    in_bounds = (
        (pts_v[..., 0] >= 1.0) & (pts_v[..., 0] <= vnx - 2.0)
        & (pts_v[..., 1] >= 1.0) & (pts_v[..., 1] <= vny - 2.0)
        & (pts_v[..., 2] >= 1.0) & (pts_v[..., 2] <= vnz - 2.0)
    )
    hu = ndi.map_coordinates(vol, [pts_v[..., 0], pts_v[..., 1], pts_v[..., 2]],
                             order=1, mode="constant", cval=-1000.0).astype(np.float32)

    Ainv_d = np.linalg.inv(bf.aff_d)
    pts_d = pts_w @ Ainv_d[:3, :3].T + Ainv_d[:3, 3]
    ic = ndi.map_coordinates(bf.ic_d.astype(np.float32), [pts_d[..., 0], pts_d[..., 1], pts_d[..., 2]],
                             order=1, mode="constant", cval=0.0) > 0.40

    # Detect clipped scanner FOV cuts inside resampled volumes (e.g. space-ncct_cta):
    # cranial vault brain tissue directly abutting air (<-300 HU) with no bone (>250 HU) nearby.
    air_cut = ndi.binary_dilation(ic, iterations=2) & (hu < -300.0) & (BZ > -85.0) & (~ndi.binary_dilation(hu > 250.0, iterations=3))
    if int(air_cut.sum()) >= 30:
        in_fov = in_bounds & (~ndi.binary_dilation(air_cut, iterations=5))
    else:
        in_fov = in_bounds

    # Channel 0: Signed Distance Field of intracranial cavity (normalized by 25 mm, clipped [-1, 1])
    dt_in = ndi.distance_transform_edt(ic, sampling=TPL_ISO).astype(np.float32)
    dt_out = ndi.distance_transform_edt(~ic, sampling=TPL_ISO).astype(np.float32)
    sdf_ic = np.clip((dt_in - dt_out) / 25.0, -1.0, 1.0).astype(np.float32)

    # CTA-safe normalized brain HU
    rel = hu - bf.hu_par
    if bf.is_cta:
        ves = ic & (rel > max(40.0, 4.5 * bf.hu_mad)) & (hu < 280.0)
        cl = np.where(ves, 0.0, np.clip(rel, -40.0, 50.0)).astype(np.float32)
    else:
        ves = np.zeros_like(ic)
        cl = np.clip(rel, -40.0, 50.0).astype(np.float32)
    sm = ndi.gaussian_filter(cl, sigma=0.75)

    # Channel 1: Normalized brain parenchyma intensity inside cavity (zero outside)
    hu_norm = np.where(ic, np.clip((sm + 30.0) / 45.0, 0.0, 1.0), 0.0).astype(np.float32)

    # Channel 2: Deep CSF / Lateral Ventricle soft mask (dt_in >= 13 mm, smoothed dark CSF)
    csf_prob = np.clip((-sm - 8.0) / 16.0, 0.0, 1.0)
    csf_vent = np.where(ic & (dt_in >= 13.0) & (BZ < -24.0) & (BZ > -98.0), csf_prob, 0.0).astype(np.float32)
    csf_vent = ndi.gaussian_filter(csf_vent, sigma=1.0)

    # Channel 3: 3D Cortical Sulcal Trench field (clean black-tophat CSF, CTA-vessel clamped!)
    sl_cl = np.where(ic, np.clip(sm, -35.0, 12.0), 12.0).astype(np.float32)
    crown_3d = ndi.grey_closing(sl_cl, size=(7, 7, 5))
    trench = np.clip((crown_3d - sl_cl) / max(14.0, 2.0 * bf.hu_mad), 0.0, 1.5)
    sulc_3d = np.where(ic & (dt_in >= 1.5) & (dt_in <= 24.0) & (BZ > -82.0), trench, 0.0).astype(np.float32)
    p96 = float(np.percentile(sulc_3d[ic & (dt_in <= 24.0)], 96.0)) if ic.any() else 1.0
    sulc_3d = np.clip(sulc_3d / max(p96, 0.1), 0.0, 1.2).astype(np.float32)

    ch = np.stack([sdf_ic, hu_norm, csf_vent, sulc_3d], axis=0)
    if return_fov:
        return ch, pts_v, in_fov
    return ch, pts_v


def process_dev_scan(args):
    sub, mod, ct_path, teacher_dir = args
    vol, aff, sp = G.load_ct_canonical(ct_path)
    # Measure raw skull pitches (before pitch rotation)
    ds_xy = max(1, int(round(1.5 / min(sp[0], sp[1]))))
    ds_z = max(1, int(round(1.5 / sp[2])))
    vol_d = vol[::ds_xy, ::ds_xy, ::ds_z]
    aff_d = aff.copy()
    aff_d[:3, 0] *= ds_xy; aff_d[:3, 1] *= ds_xy; aff_d[:3, 2] *= ds_z
    sp_d = np.array([sp[0] * ds_xy, sp[1] * ds_xy, sp[2] * ds_z], dtype=np.float64)
    ic_d = G._fill_ic_slices(vol_d, sp_d)
    hu_par, _, _, _ = G.calibrate_brain_hu(vol_d, ic_d, sp_d)
    orig_mid, yaw_r, roll_r = G.find_midsagittal_plane(ic_d, vol_d, aff_d, hu_par)
    R_mid = G._rot_matrix(yaw_r, roll_r, 0.0)
    p_fo, p_pca, p_fl = measure_skull_pitches(ic_d, aff_d, R_mid, orig_mid)

    # Full brain frame (with current ventricle pitch)
    bf = G.build_brain_frame(vol, aff, sp)
    teachers = load_teacher_consensus(sub, teacher_dir, vol.shape, aff)

    # Measure true M1 AP_norm in un-pitched R_mid frame to correlate against all pitch estimators!
    m1_all = teachers["m1_l"] | teachers["m1_r"]
    pts_w = np.argwhere(m1_all) @ aff[:3, :3].T + aff[:3, 3]
    pts_m = (pts_w - orig_mid) @ R_mid.T
    ic_pts_m = (np.argwhere(ic_d) @ aff_d[:3, :3].T + aff_d[:3, 3] - orig_mid) @ R_mid.T
    z_top_m = float(np.percentile(ic_pts_m[:, 2], 99.8))
    vm = ic_pts_m[ic_pts_m[:, 2] >= z_top_m - 110.0]
    ap_lo_m, ap_hi_m = float(np.percentile(vm[:, 1], 0.5)), float(np.percentile(vm[:, 1], 99.5))
    m1_ap_unpitched = float((np.median(pts_m[:, 1]) - ap_lo_m) / max(ap_hi_m - ap_lo_m, 1.0))

    # For NCCT only, extract canonical 4-channel tensor + teacher labels to build the single dev20 template
    tpl_pack = None
    if mod == "ncct":
        ch, pts_v = extract_canonical_channels(vol, aff, sp, bf)
        labs = np.zeros((4,) + TPL_SHAPE, dtype=np.float32)
        for ci, k in enumerate(("m1_l", "m1_r", "s1_l", "s1_r")):
            labs[ci] = ndi.map_coordinates(
                teachers[k].astype(np.float32), [pts_v[..., 0], pts_v[..., 1], pts_v[..., 2]],
                order=1, mode="constant", cval=0.0,
            )
        # Also mirror L<->R so the canonical template is 100% bilaterally symmetric!
        ch_flip = ch[:, ::-1, :, :]
        labs_flip = labs[[1, 0, 3, 2], ::-1, :, :]
        tpl_pack = (0.5 * (ch + ch_flip), 0.5 * (labs + labs_flip))

    return {
        "sub": sub, "mod": mod,
        "p_vent": round(bf.pitch_deg, 2),
        "p_fo": round(p_fo, 2),
        "p_pca": round(p_pca, 2),
        "p_fl": round(p_fl, 2),
        "m1_ap": round(m1_ap_unpitched, 4),
        "tpl": tpl_pack,
    }


def main():
    base = os.environ.get("BUCKET_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data"))
    teacher_dir = os.path.join(base, "m1_synthseg/isles24_mri")
    tasks = []
    for sub in DEV_SUBJECTS:
        ncct = os.path.join(base, f"isles24/train/raw_data/{sub}/ses-01/{sub}_ses-01_ncct.nii.gz")
        cta = os.path.join(base, f"isles24/train/derivatives/{sub}/ses-01/{sub}_ses-01_space-ncct_cta.nii.gz")
        if os.path.exists(ncct):
            tasks.append((sub, "ncct", ncct, teacher_dir))
        if os.path.exists(cta):
            tasks.append((sub, "cta", cta, teacher_dir))

    n_w = min(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")), len(tasks))
    with ProcessPoolExecutor(max_workers=n_w) as ex:
        rows = list(ex.map(process_dev_scan, tasks))

    nc = [r for r in rows if r["mod"] == "ncct"]
    ct = [r for r in rows if r["mod"] == "cta"]
    by_s = {}
    for r in rows:
        by_s.setdefault(r["sub"], {})[r["mod"]] = r

    print("=== PITCH ESTIMATOR COMPARISON ON 20 DEV SUBJECTS ===")
    y = np.array([r["m1_ap"] for r in nc])
    for key in ("p_vent", "p_fo", "p_pca", "p_fl"):
        xn = np.array([r[key] for r in nc])
        xc = np.array([r[key] for r in ct])
        diffs = [abs(v["ncct"][key] - v["cta"][key]) for v in by_s.values() if "ncct" in v and "cta" in v]
        cn = float(np.corrcoef(xn, y)[0, 1])
        cc = float(np.corrcoef(xc, y)[0, 1])
        print(f"  {key:8s} | corr_NCCT={cn:+.3f} corr_CTA={cc:+.3f} | mean={xn.mean():+5.1f} std={xn.std():4.1f} | NCCT<->CTA diff med={np.median(diffs):.2f} max={np.max(diffs):.2f} deg")

    # Build and save symmetric canonical dev20 brain template
    ch_sum = np.zeros((4,) + TPL_SHAPE, dtype=np.float64)
    lb_sum = np.zeros((4,) + TPL_SHAPE, dtype=np.float64)
    n_t = 0
    for r in nc:
        if r["tpl"] is not None:
            ch_sum += r["tpl"][0]
            lb_sum += r["tpl"][1]
            n_t += 1
    ch_avg = (ch_sum / max(n_t, 1)).astype(np.float32)
    lb_avg = (lb_sum / max(n_t, 1)).astype(np.float32)

    out_path = os.path.join(base, "m1_classical/template_dev20.npz")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(
        out_path,
        channels=ch_avg,
        labels=lb_avg,
        iso=np.float32(TPL_ISO),
        lo=TPL_LO.astype(np.float32),
        n_subjects=np.int32(n_t),
    )
    print(f"\nSaved symmetric dev20 canonical template ({n_t} subjects) -> {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
