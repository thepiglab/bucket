#!/usr/bin/env python3
"""Merge per-structure labels into one shared integer label map per scan.

  web/labels/<scan>.mma.json       MMA centreline polylines (canonical RAS+ voxel indices)
                                   -> rasterised as a 1 mm display tube (not a lumen), ids 1 (left) / 2 (right)
  web/data/<scan>_labels_m1.nii.gz precentral gyrus masks, ids 3 (left) / 4 (right)
  web/data/<scan>_labels_groove.nii.gz  MMA bony groove/canal (tools/m1/mma_groove.py), ids 5 / 6
  ------------------------------------------------------------------------------
  web/data/<scan>_labels.nii.gz    uint8, same grid / affine / qform+sform / on-disk
                                   voxel order as web/data/<scan>.nii.gz; 0 = background

Visualisation aid only, not a clinical annotation. Run: python3 tools/m1/merge_labels.py
"""
import json, os
import numpy as np, nibabel as nib
from scipy import ndimage as ndi

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'web')
TUBE_MM = 1.0  # display tube around the MMA centreline, not a lumen segmentation
MMA_IDS = {'left': 1, 'right': 2}


def rasterise(doc, shape, spacing):
    out = np.zeros(shape, np.uint8)
    for side, lab in MMA_IDS.items():
        seed = np.zeros(shape, bool)
        for seg in doc.get('sides', {}).get(side, {}).get('segments', []):
            p = np.asarray(seg['points'], float)
            for a, b in zip(p[:-1], p[1:]):
                n = int(np.ceil(np.abs((b - a) * spacing).max() / (0.5 * spacing.min()))) + 1
                q = np.rint(a + np.linspace(0, 1, n)[:, None] * (b - a)).astype(int)
                q = q[np.all((q >= 0) & (q < shape), 1)]
                seed[tuple(q.T)] = True
        if seed.any():
            lo = np.maximum(np.argwhere(seed).min(0) - 8, 0)
            hi = np.argwhere(seed).max(0) + 9
            sl = tuple(slice(a, b) for a, b in zip(lo, hi))
            tube = ndi.distance_transform_edt(~seed[sl], sampling=spacing) <= TUBE_MM
            out[sl][tube & (out[sl] == 0)] = lab
    return out


def main():
    for entry in json.load(open(os.path.join(ROOT, 'scans.json'))):
        scan = os.path.basename(entry['file'])[:-len('.nii.gz')]
        img = nib.load(os.path.join(ROOT, entry['file']))
        codes = nib.aff2axcodes(img.affine)
        flips = [a for a, c in enumerate(codes) if c in 'LPI']
        assert [c in 'LR' for c in codes] == [True, False, False], codes
        spacing = np.array(img.header.get_zooms()[:3], float)
        merged = np.zeros(img.shape[:3], np.uint8)
        parts = []
        m1 = os.path.join(ROOT, 'data', scan + '_labels_m1.nii.gz')
        if os.path.exists(m1):
            merged = np.asarray(nib.load(m1).dataobj).astype(np.uint8)
            parts.append('m1')
        js = os.path.join(ROOT, 'labels', scan + '.mma.json')
        if os.path.exists(js):
            doc = json.load(open(js))
            assert list(doc['dims']) == list(np.array(img.shape[:3])[[0, 1, 2]]), (doc['dims'], img.shape)
            mma = rasterise(doc, img.shape[:3], spacing)           # canonical RAS+ order
            mma = np.flip(mma, flips) if flips else mma              # back to on-disk order
            merged[(mma > 0)] = mma[mma > 0]                         # vessel over cortex
            parts.append('mma')
        gr = os.path.join(ROOT, 'data', scan + '_labels_groove.nii.gz')
        if os.path.exists(gr):
            g = np.asarray(nib.load(gr).dataobj).astype(np.uint8)
            merged[g > 0] = g[g > 0]                                 # bony groove: thin, in bone
            parts.append('groove')
        if not parts:
            continue
        h = img.header.copy(); h.set_data_dtype(np.uint8)
        h['scl_slope'], h['scl_inter'] = 1, 0
        out = nib.Nifti1Image(merged, None, header=h)
        out.set_qform(img.get_qform(), int(img.header['qform_code']))
        out.set_sform(img.get_sform(), int(img.header['sform_code']))
        nib.save(out, os.path.join(ROOT, 'data', scan + '_labels.nii.gz'))
        print(scan, '+'.join(parts), {i: int((merged == i).sum()) for i in range(1, 7)})


if __name__ == '__main__':
    main()
