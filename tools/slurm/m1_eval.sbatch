#!/bin/bash
# Check one trained motor-cortex run at full resolution with the Rust runtime: m1-seg on the
# run's held-out scans, Rust-vs-Python parity of the box and input grid, Dice / surface
# distance against the teacher on each scan's own grid, and picture sheets.
# Submit from the repo root (logs/ must exist), with numpy scipy nibabel matplotlib available:
#
#   (cd tools/mma && cargo build --release)
#   TAG=final-f0 sbatch -A <account> --qos=<qos> --export=ALL tools/slurm/m1_eval.sbatch
#
# Env overrides:
#   TAG     run folder under data/m1_runs (required)
#   SUBS    subjects to score (default: the run's held-out subjects from metrics.json)
#   TTA=1   also average the mirrored scan
#   SHEETS=0  skip the pictures
#   EVAL_ARGS extra arguments of eval_m1_native.py; the score is against the MRI teachers unless
#           this says otherwise, e.g. "--teacher-dir data/m1_synthseg/isles24_ct --teacher-weight cta=0"
#           scores against SynthSeg on the NCCT alone
#   PYTHON  Python with numpy scipy nibabel matplotlib (default: python3)
#SBATCH --job-name=bucket-m1-eval-native-cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
umask 002
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PY="${PYTHON:-python3}"
RUN="data/m1_runs/${TAG:?set TAG}"
OUT="data/m1_eval/${TAG}${TTA:+-tta}"
mkdir -p "${OUT}"
if [ -z "${SUBS:-}" ]; then
  SUBS=$("${PY}" -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))['val_subs']))" "${RUN}/metrics.json")
fi
# shellcheck disable=SC2086
SCANS=$(cd tools/m1 && "${PY}" -c "
import os, sys
import prepare_m1_dataset as P
root = os.path.abspath('../../data/isles24/train')
for s in sys.argv[1:]:
    for mod, p in P.ct_candidates(root, s):
        if os.path.exists(p):
            print(p)
" ${SUBS})
echo "scans: $(echo "${SCANS}" | wc -l)"
# shellcheck disable=SC2086
tools/mma/target/release/m1-seg --weights "${RUN}/m1_unet3d_f16.bin" --out-dir "${OUT}" --dump \
  ${TTA:+--tta} --threads "${SLURM_CPUS_PER_TASK:-16}" ${SCANS} > "${OUT}/m1_seg.log"
tail -n 3 "${OUT}/m1_seg.log"
echo "== parity: box / input grid, Python vs Rust (first 8 scans)"
# shellcheck disable=SC2046
"${PY}" tools/m1/check_parity.py --rs-dir "${OUT}" $(echo "${SCANS}" | head -n 8) | tail -n 1
# the dumped input grids and probabilities are only needed for that check (about 50 MB a scan)
rm -f "${OUT}"/*_m1_master.f32 "${OUT}"/*_m1_prob.f32
echo "== score at native resolution"
SH=""
[ "${SHEETS:-1}" = "1" ] && SH="--sheets ${OUT}/sheets"
# shellcheck disable=SC2086
"${PY}" tools/m1/eval_m1_native.py --seg-dir "${OUT}" --out "${OUT}/eval.json" ${SH} ${EVAL_ARGS:-} -- ${SUBS} | grep SUMMARY
