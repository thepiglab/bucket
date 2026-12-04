#!/bin/bash
# Motor-cortex teacher labels: FreeSurfer SynthSeg (--parc --robust) on every ISLES'24
# subject, as a Slurm array. Submit from the repo root (logs/ must exist), with
# FreeSurfer >= 7.4 on PATH:
#
#   # the follow-up MRI (DWI and ADC, already registered to the NCCT), on a GPU
#   sbatch -A <account> --qos=<qos> --partition=<gpu partition> --gpus=1 --array=0-3 \
#          tools/slurm/m1_teacher.sbatch
#   # the CT itself (NCCT and CTA, clipped to 0..80 HU), on CPUs
#   export SOURCE=ct NUM_SHARDS=16 CHUNK=6
#   sbatch -A <account> --qos=<qos> -J bucket-m1-synthseg-teacher-ct-cpu --mem=48G --array=0-15 \
#          --export=ALL tools/slurm/m1_teacher.sbatch
#
# Re-submitting only processes volumes that are still missing. Volumes go through
# mri_synthseg in chunks of CHUNK files: its host memory grows with every volume of one
# call, and a whole shard in one call runs out of memory.
#
# Env overrides:
#   SOURCE      mri (default) or ct
#   ISLES_ROOT  dataset root (default: data/isles24/train)
#   OUT         output folder (default: data/m1_synthseg/isles24_$SOURCE)
#   NUM_SHARDS  array size (default: 4)
#   CHUNK       volumes per mri_synthseg call (default: 12)
#   PYTHON      Python with numpy + nibabel, for the input copies (default: python3)
#SBATCH --job-name=bucket-m1-synthseg-teacher-gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%A_%a.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
umask 002

ROOT="$(pwd)/${ISLES_ROOT:-data/isles24/train}"
SOURCE="${SOURCE:-mri}"
BASE="${OUT:-data/m1_synthseg/isles24_${SOURCE}}"
NSHARDS="${NUM_SHARDS:-4}"
SHARD="${SLURM_ARRAY_TASK_ID:-0}"
CHUNK="${CHUNK:-12}"
TAG="${SLURM_ARRAY_JOB_ID:-run}_${SHARD}"
WORK="${BASE}/in_${TAG}"
mkdir -p "${WORK}" "${BASE}/segs"

# 1. my share of the missing volumes. Some ADC maps contain NaNs, which make SynthSeg return
#    an empty parcellation, so every input is copied with NaN / inf set to 0. A CT is clipped
#    to 0..80 HU (what `mri_synthseg --ct` does): bone and air would otherwise take the whole
#    intensity range and leave the brain flat.
"${PYTHON:-python3}" - "${ROOT}" "${BASE}" "${WORK}" "${SHARD}" "${NSHARDS}" "${CHUNK}" "${SOURCE}" <<'PY'
import glob, os, sys
import nibabel as nib
import numpy as np

root, base, work, shard, n_shards, chunk, source = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), sys.argv[7]
SOURCES = {
    "mri": (("dwi", "derivatives/{s}/ses-02/{s}_ses-02_space-ncct_dwi.nii.gz"), ("adc", "derivatives/{s}/ses-02/{s}_ses-02_space-ncct_adc.nii.gz")),
    "ct": (("ncct", "raw_data/{s}/ses-01/{s}_ses-01_ncct.nii.gz"), ("cta", "derivatives/{s}/ses-01/{s}_ses-01_space-ncct_cta.nii.gz")),
}
todo = []
for i, sub_dir in enumerate(sorted(glob.glob(os.path.join(root, "derivatives", "sub-stroke*")))):
    sub = os.path.basename(sub_dir)
    for mod, rel in SOURCES[source]:
        src = os.path.join(root, rel.format(s=sub))
        if i % n_shards == shard and os.path.exists(src) and not os.path.exists(os.path.join(base, "segs", f"{sub}_{mod}_synthseg.nii.gz")):
            todo.append((f"{sub}_{mod}", src))
for k, (name, src) in enumerate(todo):
    d = os.path.join(work, f"chunk_{k // chunk}")
    os.makedirs(d, exist_ok=True)
    img = nib.load(src)
    a = np.nan_to_num(np.asarray(img.dataobj, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if a.ndim == 4:
        a = a[..., 0]
    if source == "ct":
        a = np.clip(a, 0.0, 80.0)
    out = nib.Nifti1Image(a, img.affine, img.header)
    out.set_data_dtype(np.float32)
    nib.save(out, os.path.join(d, name + ".nii.gz"))
print(f"shard {shard}/{n_shards}: {len(todo)} volumes to do")
PY

# 2. SynthSeg, one call per chunk; QC scores land in qc_shard_*.csv (read by prepare_m1_dataset.py)
for d in $(ls -d "${WORK}"/chunk_* 2>/dev/null | sort -t_ -k3 -n); do
  cn=$(basename "${d}")
  echo "== ${cn}: $(ls "${d}" | wc -l) volumes $(date)"
  mri_synthseg --i "${d}" --o "${BASE}/segs" --parc --robust \
    --qc "${BASE}/qc_shard_${TAG}_${cn}.csv" --threads "${SLURM_CPUS_PER_TASK:-8}" \
    || echo "!! ${cn} failed (exit $?); re-submit to retry what is missing"
done
rm -rf "${WORK}"
echo "have $(ls "${BASE}/segs" | grep -c _synthseg.nii.gz) teacher volumes ($(date))"
