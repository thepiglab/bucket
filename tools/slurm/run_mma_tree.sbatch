#!/bin/bash
# Run the Rust connected rooted-geodesic MMA arterial tree extractor (`mma-tree`)
# across CT/CTA scans as a Slurm CPU array. Submit from the repo root (logs/ must exist):
#
#   (cd tools/mma && cargo build --release)
#   mkdir -p logs
#   sbatch -A <account> --qos=<qos> --array=0-7 tools/slurm/run_mma_tree.sbatch
#
# Env overrides:
#   MMA_BIN     Path to compiled `mma-tree` binary (default: tools/mma/target/release/mma-tree)
#   SCAN_GLOB   Glob of NIfTI scans (default: data/isles24/train/derivatives/sub-*/ses-01/*_cta.nii.gz)
#   OUT_DIR     Output folder (default: data/mma_connected)
#   NUM_SHARDS  Total array shards (default: 8)
#   EXTRA_ARGS  Additional flags, e.g. "--qc --nifti"
#SBATCH --job-name=bucket-mma-tree-rust-isles24-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
umask 002

BIN="${MMA_BIN:-tools/mma/target/release/mma-tree}"
GLOB="${SCAN_GLOB:-data/isles24/train/derivatives/sub-*/ses-01/*_cta.nii.gz}"
OUT="${OUT_DIR:-data/mma_connected}"
NSHARDS="${NUM_SHARDS:-8}"
SHARD="${SLURM_ARRAY_TASK_ID:-0}"
THREADS="${SLURM_CPUS_PER_TASK:-4}"

echo "node=$(hostname) shard=${SHARD}/${NSHARDS} bin=${BIN} threads=${THREADS} out=${OUT}"
# shellcheck disable=SC2086
exec "${BIN}" \
    --scan-glob "${GLOB}" \
    --out-dir "${OUT}" \
    --shard-id "${SHARD}" \
    --num-shards "${NSHARDS}" \
    --threads "${THREADS}" \
    ${EXTRA_ARGS:---qc}
