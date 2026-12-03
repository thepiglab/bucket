#!/usr/bin/env python3
"""Copy the middle meningeal artery polylines from each CTA onto the same subject's NCCT.

The lines in web/labels/<cta>.mma.json were traced on the CTA. The NCCT has 2 mm slices and
no contrast, so nothing is traced on it: the CTA lines are carried over with the rigid
CTA<->NCCT registration from tools/m1/register.py and written as web/labels/<ncct>.mma.json
(same format, canonical RAS+ voxel indices of the NCCT). As a check, the script reports how
far the transferred points sit from the NCCT's own inner table.

Visualisation aid only, not a clinical annotation.
Run: python3 tools/mma/transfer_to_ncct.py     (needs numpy, scipy, nibabel)
"""
import json, os, sys
import numpy as np, nibabel as nib
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'm1'))
from register import register            # noqa: E402
from make_m1_labels import intracranial  # noqa: E402

WEB = os.path.join(HERE, '..', '..', 'web')
SUBJECTS = ['0188', '0189']


def main():
    for s in SUBJECTS:
        cta, ncct = f'sub-stroke{s}_ses-01_cta', f'sub-stroke{s}_ses-01_ncct'
        doc = json.load(open(os.path.join(WEB, 'labels', cta + '.mma.json')))
        fix = nib.load(os.path.join(WEB, 'data', cta + '.nii.gz'))
        mov = nib.load(os.path.join(WEB, 'data', ncct + '.nii.gz'))
        fv, mv = np.asarray(fix.dataobj, np.float32), np.asarray(mov.dataobj, np.float32)
        mask = ndi.binary_dilation(intracranial(fv), iterations=8)
        T, cost, p = register(fv, fix.affine, mv, mov.affine, mask)   # CTA world -> NCCT world
        a_fix = nib.as_closest_canonical(fix).affine
        mcan = nib.as_closest_canonical(mov)
        to_ncct = np.linalg.inv(mcan.affine) @ T @ a_fix
        sp = np.array(mcan.header.get_zooms()[:3], float)
        bone = ndi.gaussian_filter(np.asarray(mcan.dataobj, np.float32), (1, 1, 0)) > 300
        dist = ndi.distance_transform_edt(~bone, sampling=sp)          # mm to nearest bone
        out = dict(doc)
        out.update(scan=ncct + '.nii.gz', dims=[int(v) for v in mcan.shape[:3]],
                   spacing_mm=[round(float(v), 6) for v in sp],
                   method='not traced on this scan: lines traced on the CTA of the same subject (%s) and carried over '
                          'with a rigid registration (normalised cross-correlation %.3f). CTA method: %s'
                          % (cta + '.nii.gz', -cost, doc.get('method', '')))
        out['sides'] = {}
        ds = []
        for side, v in doc['sides'].items():
            segs = []
            for seg in v['segments']:
                q = (to_ncct @ np.c_[np.asarray(seg['points'], float), np.ones(len(seg['points']))].T)[:3].T
                inside = np.all((q >= 0) & (q <= np.array(mcan.shape[:3]) - 1), 1)
                if inside.sum() < 2:
                    continue
                q = q[inside]
                d = ndi.map_coordinates(dist, q.T, order=1)
                ds.append(d)
                new = dict(seg)
                new['points'] = [[round(float(x), 1) for x in r] for r in q]
                new['length_mm'] = round(float(np.linalg.norm(np.diff(q * sp, axis=0), axis=1).sum()), 1)
                new['basis'] = 'registered from the CTA; ' + seg.get('basis', '')
                if 'note' in new:
                    new['note'] = 'z values are CTA voxel indices: ' + new['note']
                segs.append(new)
            if segs:
                out['sides'][side] = {'segments': segs}
        json.dump(out, open(os.path.join(WEB, 'labels', ncct + '.mma.json'), 'w'), separators=(',', ':'))
        d = np.concatenate(ds)
        print('%s -> %s  NCC %.3f  points %d  distance to NCCT bone: median %.2f mm, 95th pct %.2f mm, max %.2f mm'
              % (cta, ncct, -cost, len(d), np.median(d), np.percentile(d, 95), d.max()))


if __name__ == '__main__':
    main()
