#!/usr/bin/env python3
"""Label the bony groove / canal of the middle meningeal artery (sulcus arteriae meningeae
mediae, incl. the bony canal near the pterion where the groove roofs over) on the CTAs.

The groove is the space the vessel occupies *in the bone* of the inner table: the part of the
intracranial-side (non-bone) space that pokes into the bone and is too narrow for a ball of
radius OPEN_MM to enter, kept only within NEAR_MM of mma-label's centreline polylines
(web/labels/<scan>.mma.json). The diploe is excluded because it is not connected to the
intracranial space (the inner table separates them).

  interior = non-bone (HU < BONE_HU) connected component(s) containing the centreline
  groove   = interior & ~opening(interior, ball OPEN_MM) & dist(centreline) <= NEAR_MM
             & dist(opening) <= DEPTH_MM          (HU lightly smoothed first, sigma 0.5 voxel)

Second pass, for segments mma-label traced from the bone alone (their "basis" starts with
"groove"): those grooves are only ~0.2-0.5 mm deep and 1-2 voxels wide, so nothing survives
the opening test. For them the label is the strip of non-bone voxels that touch bone (within
TOUCH_VOX voxels of HU >= BONE_HU) and lie within STRIP_MM of the traced line. That strip
marks the traced groove *location* on the inner table; it is not a measured groove volume.
On scans whose lines were carried over from the CTA by registration (the NCCTs) only this
strip pass runs, with STRIP_REG_MM.

Writes web/data/<scan>_labels_groove.nii.gz (ids 5 = left, 6 = right; same grid / affine /
on-disk order as the scan). Visualisation aid only, not a clinical annotation.
Only covers the course mma-label traced (not foramen spinosum -> pterion).
"""
import json, os
import numpy as np, nibabel as nib
from scipy import ndimage as ndi

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'web')
BONE_HU = 500.0
OPEN_MM = 2.0
NEAR_MM = 3.0
DEPTH_MM = 2.0   # meningeal grooves are ~1-2 mm deep; also keeps out the diploe
STRIP_MM = 1.2  # half-width of the surface strip along bone-only groove traces
STRIP_REG_MM = 2.0  # same, where the line was carried over by registration (NCCT)
TOUCH_VOX = 1.0
IDS = {'left': 5, 'right': 6}

# Reviewed false positives (canonical RAS+ voxel boxes [lo, hi) per scan): gaps that run through
# both skull tables (sutures), not vessel grooves. Found on cross-sections; cross-checked with
# mma-label's suture test (bone 1-3 mm behind the surface not intact).
EXCLUDE = {
    'sub-stroke0188_ses-01_cta': [
        ((160, 345, 196), (176, 363, 221), 'left: suture crossing the frontal branch (coronal suture region)'),
    ],
    # reported by mma-label; the opening pass labels nothing here today (guard for later changes)
    'sub-stroke0189_ses-01_cta': [
        ((356, 363, 194), (365, 381, 241), 'right: frontal branch on/beside the coronal suture'),
        ((324, 388, 350), (337, 393, 363), 'right: frontal branch on/beside the coronal suture'),
    ],
}


def is_registered(seg):
    return str(seg.get('basis', '')).lower().startswith('registered')


def is_groove_trace(seg):
    """Bone-only groove trace? The basis may be prefixed 'registered from the CTA; '."""
    return str(seg.get('basis', '')).lower().split(';')[-1].strip().startswith('groove')


def polyline_seed(doc, side, shape, spacing, groove_traces=False):
    """Rasterise the side's segments; groove_traces=None selects all segments."""
    seed = np.zeros(shape, bool)
    for seg in doc['sides'].get(side, {}).get('segments', []):
        if groove_traces is not None and is_groove_trace(seg) != groove_traces:
            continue
        p = np.asarray(seg['points'], float)
        for a, b in zip(p[:-1], p[1:]):
            n = int(np.ceil(np.abs((b - a) * spacing).max() / (0.3 * spacing.min()))) + 1
            q = np.rint(a + np.linspace(0, 1, n)[:, None] * (b - a)).astype(int)
            q = q[np.all((q >= 0) & (q < shape), 1)]
            seed[tuple(q.T)] = True
    return seed


def groove(v_ras, seed, spacing):
    """v_ras, seed: canonical RAS+ arrays. Returns bool groove mask (same shape)."""
    out = np.zeros(seed.shape, bool)
    if not seed.any():
        return out
    pad = np.ceil((OPEN_MM + NEAR_MM + 3) / spacing).astype(int)
    ij = np.argwhere(seed)
    lo = np.maximum(ij.min(0) - pad, 0); hi = np.minimum(ij.max(0) + pad + 1, seed.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    v, s = ndi.gaussian_filter(v_ras[sl], 0.5), seed[sl]
    nonbone = v < BONE_HU
    lab, n = ndi.label(nonbone)
    keep = np.unique(lab[s & nonbone]); keep = keep[keep > 0]
    interior = np.isin(lab, keep)
    core = ndi.distance_transform_edt(interior, sampling=spacing) > OPEN_MM
    opened = ndi.distance_transform_edt(~core, sampling=spacing) <= OPEN_MM
    near = ndi.distance_transform_edt(~s, sampling=spacing) <= NEAR_MM
    shallow = ndi.distance_transform_edt(~opened, sampling=spacing) <= DEPTH_MM
    g = interior & ~opened & near & shallow
    lab, n = ndi.label(g)
    if n:
        sz = ndi.sum(g, lab, range(1, n + 1))
        g = np.isin(lab, 1 + np.flatnonzero(sz >= 10))
    out[sl] = g
    return out


def surface_strip(v_ras, seed, spacing, strip_mm):
    """Non-bone voxels touching bone within strip_mm of the traced groove line."""
    out = np.zeros(seed.shape, bool)
    if not seed.any():
        return out
    pad = np.ceil((strip_mm + 3) / spacing).astype(int)
    ij = np.argwhere(seed)
    lo = np.maximum(ij.min(0) - pad, 0); hi = np.minimum(ij.max(0) + pad + 1, seed.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    v, s = ndi.gaussian_filter(v_ras[sl], 0.5), seed[sl]
    bone = v >= BONE_HU
    touch = ndi.distance_transform_edt(~bone) <= TOUCH_VOX   # in voxels
    near = ndi.distance_transform_edt(~s, sampling=spacing) <= strip_mm
    out[sl] = ~bone & touch & near
    return out


def main():
    for entry in json.load(open(os.path.join(ROOT, 'scans.json'))):
        scan = os.path.basename(entry['file'])[:-len('.nii.gz')]
        js = os.path.join(ROOT, 'labels', scan + '.mma.json')
        if not os.path.exists(js):
            continue
        img = nib.load(os.path.join(ROOT, entry['file']))
        flips = [a for a, c in enumerate(nib.aff2axcodes(img.affine)) if c in 'LPI']
        v = np.asarray(img.dataobj, np.float32)
        v = np.flip(v, flips) if flips else v
        spacing = np.array(img.header.get_zooms()[:3], float)
        doc = json.load(open(js))
        out = np.zeros(v.shape, np.uint8)
        # lines carried over from the CTA by registration (the NCCTs, 2 mm slices): the slices
        # cannot resolve a <= 2 mm canal, so no opening pass; only the strip along bone-only
        # groove traces, widened by the registration tolerance
        registered = any(is_registered(s) for sd in doc['sides'].values() for s in sd.get('segments', []))
        for side, lab in IDS.items():
            if registered:
                break
            g = groove(v, polyline_seed(doc, side, v.shape, spacing), spacing)
            out[g & (out == 0)] = lab
        for lo, hi, why in EXCLUDE.get(scan, []):
            out[tuple(slice(a, b) for a, b in zip(lo, hi))] = 0
        n_open = {k: int((out == i).sum()) for k, i in IDS.items()}
        for side, lab in IDS.items():
            # Include all groove-traced lines (and connected-tree trunks where shallow)
            use_all = 'Rooted Anisotropic Geodesic' in str(doc.get('method', ''))
            g = surface_strip(v, polyline_seed(doc, side, v.shape, spacing, groove_traces=None if use_all else True), spacing,
                              STRIP_REG_MM if registered else STRIP_MM)
            out[g & (out == 0)] = lab
        out = np.flip(out, flips) if flips else out
        h = img.header.copy(); h.set_data_dtype(np.uint8); h['scl_slope'], h['scl_inter'] = 1, 0
        o = nib.Nifti1Image(out, None, header=h)
        o.set_qform(img.get_qform(), int(img.header['qform_code']))
        o.set_sform(img.get_sform(), int(img.header['sform_code']))
        nib.save(o, os.path.join(ROOT, 'data', scan + '_labels_groove.nii.gz'))
        print(scan, {k: '%d vox (%d groove/canal by opening + %d traced-groove strip)'
                     % ((out == i).sum(), n_open[k], (out == i).sum() - n_open[k]) for k, i in IDS.items()})


if __name__ == '__main__':
    main()
