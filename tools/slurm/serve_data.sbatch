#!/bin/bash
# Serve a data folder to a local viewer from a cluster compute node.
# Submit from the repo root (logs/ must exist):
#
#   sbatch -A <account> --qos=<qos> tools/slurm/serve_data.sbatch            # serves data/isles24
#   DATA=web/data sbatch -A <account> --qos=<qos> tools/slurm/serve_data.sbatch
#
# The log prints the node name, the ssh tunnel command and the viewer URL (with a
# random path token). Cancel the job when done.
#SBATCH --job-name=bucket-serve-data-viewer-tunnel
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
exec python3 -u tools/serve_data.py "${DATA:-data/isles24}" --bind 0.0.0.0 --port "${PORT:-8174}"
