#!/bin/bash
# Download ISLES'24 into data/isles24, one array task per train.7z block (0-25).
# Submit from the repo root (logs/ must exist):
#
#   mkdir -p logs
#   sbatch -A <account> --qos=<qos> --array=0-25%8 tools/slurm/isles24_download.sbatch
#
# %8 caps concurrent blocks (each opens $CONNS range requests and decodes on all its
# CPUs). Finished blocks are skipped, so resubmitting resumes. Env: CONNS (default 16), OUT.
#SBATCH --job-name=bucket-isles24-download-train7z-block
#SBATCH --cpus-per-task=8
#SBATCH --mem=6G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
umask 002   # group-writable files in a setgid group folder
args=(--blocks "${SLURM_ARRAY_TASK_ID}" --conns "${CONNS:-16}" --tmp "${TMPDIR:-/tmp}")
[ -n "${OUT:-}" ] && args+=(--out "$OUT")
echo "node $(hostname)  block ${SLURM_ARRAY_TASK_ID}  conns ${CONNS:-16}  tmp ${TMPDIR:-/tmp}"
exec python3 -u tools/isles24_download.py "${args[@]}"
