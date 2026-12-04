#!/usr/bin/env python3
"""Regression test for the head box: holes in the skull must not move it without notice.

The box is hung from the top of the intracranial cavity, and the cavity is found slice by
slice as "inside a closed ring of bone". In real scans a few slices can have a ring that is
not closed (thin or faint bone), which used to cut the cavity into slabs and hang the box
from the wrong one. This test damages a complete scan in three ways and checks that

  - faint bone in a few slices leaves the box where it was (and that the first version of
    the box finder really was wrong on the same input),
  - a small hole (burr hole) leaves the box where it was,
  - a missing bone flap (craniectomy) is refused with an error instead of a wrong box.

The cavity is only bridged over 20 mm, so a defect between those two sizes can leave the box
measured on the closed part of the skull above it; the last case prints what happens then.

  python3 tools/m1/test_box_leaks.py web/data/sub-stroke0189_ses-01_ncct.nii.gz
"""
import sys

import numpy as np

import prepare_m1_dataset as P


def punch(v, slices):
    """Bone -> 300 HU in a strip across the head, in the given slices: both side walls open."""
    e = v.copy()
    ny = v.shape[1]
    for k in slices:
        sl = e[:, int(ny * 0.45):int(ny * 0.55), k]
        sl[sl > 300.0] = 300.0
    return e


def cut_bone(v, A, lo0, hi0, half_ap, z_from, z_to, off):
    """Bone -> brain HU on the left side of the head, `half_ap` mm either side of the middle,
    from `z_from` to `z_to` mm under the top of the box."""
    idx = np.indices(v.shape)
    w = [A[a, 0] * idx[0] + A[a, 1] * idx[1] + A[a, 2] * idx[2] + A[a, 3] for a in range(3)]
    cx, cy = 0.5 * (lo0[0] + hi0[0]), 0.5 * (lo0[1] + hi0[1])
    e = v.copy()
    e[(w[0] < cx - off) & (np.abs(w[1] - cy) < half_ap) & (w[2] > hi0[2] - z_to) & (w[2] < hi0[2] - z_from) & (v > 150.0)] = 45.0
    return e


def first_version(e, A, sp):
    """The box as the first version found it: largest piece, 450 HU only, no bridging, no check."""
    keep = P.PIECE_MIN_FRAC, P.FAINT_BONE_HU, P.BRIDGE_MIN_RISE_MM, P.SKULL_GAP_MAX_MM, P.SLAB_MIN_CM3
    P.PIECE_MIN_FRAC, P.FAINT_BONE_HU, P.BRIDGE_MIN_RISE_MM, P.SKULL_GAP_MAX_MM, P.SLAB_MIN_CM3 = 1.0, (), float("inf"), float("inf"), 0.0
    try:
        return P.find_ic_box(e, A, sp)
    finally:
        P.PIECE_MIN_FRAC, P.FAINT_BONE_HU, P.BRIDGE_MIN_RISE_MM, P.SKULL_GAP_MAX_MM, P.SLAB_MIN_CM3 = keep


def main():
    v, A, sp = P.load_ct(sys.argv[1])
    ref = {}
    lo0, hi0 = P.find_ic_box(v, A, sp, ref)
    assert not ref["vertex_cut"], "use a scan that reaches the top of the head"
    nz = v.shape[2]

    def moved(lo, hi):
        return float(max(np.abs(lo - lo0).max(), np.abs(hi - hi0).max()))

    def slab(frac, mm):  # the slices of a slab `mm` high that starts `frac` of the way up the scan
        k0 = int(nz * frac)
        return list(range(k0, min(nz, k0 + max(1, int(np.ceil(mm / sp[2]))))))

    bad = 0
    for name, ks in {"8 mm": slab(0.62, 8.0), "6 mm and 12 mm": slab(0.55, 6.0) + slab(0.75, 12.0)}.items():
        e = punch(v, ks)
        info = {}
        d_new = moved(*P.find_ic_box(e, A, sp, info))
        d_old = moved(*first_version(e, A, sp))
        # where the head is widest inside a leaking slab, a bridge (straight up and down) can
        # miss the outermost voxel or two: allow 3 mm
        ok = d_new < 3.0 and (info["faint_bone"] or info["bridged"]) and not info["vertex_cut"] and d_old > 5.0
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} faint bone over {name}: box moves {d_new:.2f} mm (first version {d_old:.1f} mm), "
              f"top area {info['top_area_cm2']:.1f} cm2")

    info = {}
    d = moved(*P.find_ic_box(cut_bone(v, A, lo0, hi0, 8.0, 32.0, 48.0, 40.0), A, sp, info))
    ok = d < 3.0
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} burr hole 16 mm: box moves {d:.2f} mm")

    # A defect too tall to bridge: refused when it leaves too little closed skull above it.
    # When enough is left (the last case), the box is measured on that upper part alone, as it
    # is for a scan whose image cuts the skull off; reported here, not counted as a failure.
    for name, half_ap, z_from, z_to, must in (("30 mm", 30.0, 20.0, 50.0, True), ("50 mm", 45.0, 20.0, 70.0, True),
                                              ("80 mm", 55.0, 20.0, 100.0, True), ("110 mm", 55.0, 8.0, 118.0, True),
                                              ("30 mm, 40 mm under the top", 30.0, 40.0, 70.0, False)):
        e = cut_bone(v, A, lo0, hi0, half_ap, z_from, z_to, 15.0)
        try:
            d = moved(*P.find_ic_box(e, A, sp))
            ok, said = d < 3.0, f"box moves {d:.2f} mm, no error"
        except ValueError as err:
            ok, said = True, f"refused ({str(err)[:60]}...)"
        bad += must and not ok
        print(f"{'ok  ' if ok else ('FAIL' if must else 'note')} missing bone flap {name}: {said}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
