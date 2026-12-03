#!/usr/bin/env python3
"""Landmark-guided precentral-gyrus (primary motor cortex) masks for head CT.

Visualisation aid only, not a clinical annotation.

Input: an annotation JSON (tools/m1/annotations/<scan>.json) holding, per hemisphere
and per annotated axial slice, rough polylines along the fundus of the central sulcus
("cs") and of the precentral sulcus ("pre"), ordered medial -> lateral, in canonical
RAS+ voxel coordinates [x, y] of the source scan (x -> right, y -> anterior).

Per axial slice between the top and bottom annotated slice:
  1. rough polylines are linearly interpolated between annotated slices;
  2. each is snapped to the sulcal CSF by a minimum-cost path (dark = cheap);
  3. the polygon between the two sulcus paths is filled;
  4. it is restricted to parenchyma (HU 20-55 after light smoothing) inside the
     skull that lies within DEPTH_MM of sulcal/subarachnoid CSF in the same axial
     slice, i.e. the cortical ribbon plus the gyral white-matter core, not deep
     white matter. (Depth is in-plane: with 2 mm slices a 3-D distance let CSF in
     the next slice mark deep white matter as "near".)
Output: uint8 mask in canonical RAS+ order (label value per hemisphere);
tools/m1/make_m1_labels.py writes the NIfTI in the source grid.
"""
import json, sys
import numpy as np
from scipy import ndimage as ndi
from skimage.graph import route_through_array
from skimage.draw import polygon as fill_polygon

DEPTH_MM = 5.0
PAR_LO, PAR_HI = 20.0, 55.0
NPTS = 9


def resample(p, n=NPTS):
    p = np.asarray(p, float)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    t = np.linspace(0, d[-1], n)
    return np.c_[np.interp(t, d, p[:, 0]), np.interp(t, d, p[:, 1])]


def interp_slices(ann_side):
    """{z: {'cs': pts, 'pre': pts}} -> same for every z in [zmin, zmax]."""
    zs = sorted(int(z) for z in ann_side)
    out = {}
    for z in range(zs[0], zs[-1] + 1):
        lo = max(k for k in zs if k <= z)
        hi = min(k for k in zs if k >= z)
        w = 0 if hi == lo else (z - lo) / (hi - lo)
        out[z] = {k: (1 - w) * resample(ann_side[str(lo)][k]) + w * resample(ann_side[str(hi)][k])
                  for k in ('cs', 'pre')}
    return out


def snap_path(sl, ic2, pts):
    """Minimum-cost path through dark (CSF) pixels visiting the rough points in order."""
    v = np.clip(sl, 0, 60)
    cost = 1.0 + (v / 8.0) ** 2
    cost[~ic2] = 1e4
    path = []
    p = np.round(pts).astype(int)
    for a, b in zip(p[:-1], p[1:]):
        seg, _ = route_through_array(cost, tuple(a), tuple(b), fully_connected=True, geometric=True)
        path.extend(seg if not path else seg[1:])
    return np.array(path)


def segment(vol, spacing, ic, ann, labels):
    """vol: canonical RAS+ HU volume; ic: intracranial mask; ann: {'L':{z:...}, 'R':...}."""
    sm = ndi.gaussian_filter(vol, (0.7, 0.7, 0))
    par = ic & (sm >= PAR_LO) & (sm <= PAR_HI)
    csf = ic & (sm < PAR_LO)
    # depth from CSF, measured within each axial slice
    depth = np.stack([ndi.distance_transform_edt(~csf[:, :, z], sampling=spacing[:2])
                      for z in range(vol.shape[2])], 2)
    near = par & (depth <= DEPTH_MM)
    out = np.zeros(vol.shape, np.uint8)
    paths = {}
    for side, lab in labels.items():
        if side not in ann:
            continue
        for z, d in interp_slices(ann[side]).items():
            sl, ic2 = sm[:, :, z], ic[:, :, z]
            cs = snap_path(sl, ic2, d['cs'])
            pre = snap_path(sl, ic2, d['pre'])
            paths[(side, z)] = (cs, pre)
            ring = np.vstack([cs, pre[::-1]])
            rr, cc = fill_polygon(ring[:, 0], ring[:, 1], sl.shape)
            m = np.zeros(sl.shape, bool)
            m[rr, cc] = True
            m &= near[:, :, z]
            # keep the largest component plus anything touching it (drops stray islands)
            lab_, n = ndi.label(m)
            if n > 1:
                sz = ndi.sum(m, lab_, range(1, n + 1))
                m = np.isin(lab_, 1 + np.flatnonzero(sz >= 0.05 * sz.max()))
            out[:, :, z][m & (out[:, :, z] == 0)] = lab
    return out, paths
