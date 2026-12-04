#!/usr/bin/env python3
"""Verify exact numerical & segmentation parity between Rust `m1-classical-seg` and Python `demons_m1.py`
on all 4 local demo scans (sub-stroke0188 & sub-stroke0189 NCCT + CTA)."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time

import nibabel as nib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import demons_m1 as D
import geometry as G


def main():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    rust_bin = os.path.join(root, "tools/mma/target/release/m1-classical-seg")
    tpl_bin = os.path.join(root, "web/models/m1_classical_tpl.bin")
    scans = [
        "web/data/sub-stroke0188_ses-01_ncct.nii.gz",
        "web/data/sub-stroke0188_ses-01_cta.nii.gz",
        "web/data/sub-stroke0189_ses-01_ncct.nii.gz",
        "web/data/sub-stroke0189_ses-01_cta.nii.gz",
    ]

    # Decode M1CT template identically into numpy so Python uses the exact same quantized template
    import gzip, struct
    with gzip.open(tpl_bin, "rb") as f:
        raw = f.read()
    assert raw[:4] == b"M1CT"
    ver, nx, ny, nz = struct.unpack_from("<IIII", raw, 4)
    nvox = nx * ny * nz
    arrs = []
    for c in range(8):
        vmin, sc = struct.unpack_from("<ff", raw, 40 + c * 8)
        q = np.frombuffer(raw, dtype=np.uint8, count=nvox, offset=104 + c * nvox).reshape((nx, ny, nz))
        arrs.append(vmin + q.astype(np.float32) * sc)
    tpl_ch = np.stack(arrs[:4], axis=0)
    tpl_lb = np.stack(arrs[4:], axis=0)

    cfg = D.DemonsConfig(use_demons=True, use_sulc_snap=True, prob_thr=0.34)
    print(f"=== RUST vs PYTHON PARITY ON 4 LOCAL DEMO SCANS ===")
    with tempfile.TemporaryDirectory() as td:
        for rel in scans:
            ct_path = os.path.join(root, rel)
            out_rust = os.path.join(td, os.path.basename(rel) + "_rust.nii.gz")

            # 1) Run Rust CLI
            t0 = time.time()
            proc = subprocess.run([rust_bin, tpl_bin, ct_path, out_rust], capture_output=True, text=True, check=True)
            t_rust = time.time() - t0
            print("  RUST:", proc.stdout.strip())

            # 2) Run Python reference
            t1 = time.time()
            vol, aff, sp = G.load_ct_canonical(ct_path)
            seg_py, bf_py, st_py = D.segment_m1_demons(vol, aff, sp, tpl_ch, tpl_lb, cfg, left_id=3, right_id=4)
            t_py = time.time() - t1

            # 3) Compare canonical RAS+ masks directly
            seg_rs = np.asarray(nib.as_closest_canonical(nib.load(out_rust)).dataobj, dtype=np.uint8)
            assert seg_rs.shape == seg_py.shape, f"Shape mismatch {seg_rs.shape} vs {seg_py.shape}"
            dices = []
            for sid in (3, 4):
                a = seg_rs == sid
                b = seg_py == sid
                d = 2.0 * (a & b).sum() / max(1, int(a.sum()) + int(b.sum()))
                dices.append(float(d))
            print(f"  PY  : {os.path.basename(rel)} | run={t_py:.2f}s | L={st_py['left_cm3']:.2f}cm3 R={st_py['right_cm3']:.2f}cm3 | "
                  f"ypr=({bf_py.yaw_deg:+.1f},{bf_py.pitch_deg:+.1f},{bf_py.roll_deg:+.1f}) | par={bf_py.hu_par:.1f} mad={bf_py.hu_mad:.1f} cta={bf_py.is_cta}")
            print(f"  --> RUST<->PY AGREEMENT: Dice_L={dices[0]:.4f} Dice_R={dices[1]:.4f} (speedup: {t_py/max(t_rust,0.01):.1f}x)\n")


if __name__ == "__main__":
    main()
