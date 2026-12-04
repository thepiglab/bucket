#!/bin/bash
# Train the motor-cortex network (tools/m1/train_m1_unet.py) on one GPU. Submit from the repo
# root (logs/ must exist), with a Python that has torch + numpy on PATH (or PYTHON=...):
#
#   python3 tools/m1/prepare_m1_dataset.py --workers 24            # once, CPU: data/m1_dataset
#   export TAG=cv ARGS="--save-val-probs data/m1_oof/cv"           # five folds, with --array=0-4
#   sbatch -A <account> --qos=<qos> --partition=<gpu partition> --gpus=1 --array=0-4 --export=ALL \
#          tools/slurm/m1_train.sbatch
#   export TAG=final ARGS="--train-all --epochs 600 --soft-dir data/m1_oof/cv"   # the shipped network
#   sbatch -A <account> --qos=<qos> --partition=<gpu partition> --gpus=1 --export=ALL \
#          tools/slurm/m1_train.sbatch
#
# (ARGS goes through the environment because sbatch --export splits values at commas.)
# Output: data/m1_runs/$TAG/{m1_net.pt, m1_unet3d_f16.bin, metrics.json}.
# --array=0-4 trains fold $SLURM_ARRAY_TASK_ID of 5 into data/m1_runs/$TAG-f<k>; --save-val-probs keeps
# what each fold predicts for its held-out subjects, which the final run blends into its target.
#SBATCH --job-name=bucket-m1-train-gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
umask 002
TAG="${TAG:-run}"
FOLD=""
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
  FOLD="--fold ${SLURM_ARRAY_TASK_ID}"
  TAG="${TAG}-f${SLURM_ARRAY_TASK_ID}"
fi
# shellcheck disable=SC2086
exec "${PYTHON:-python3}" -u tools/m1/train_m1_unet.py --data-dir "${DATA:-data/m1_dataset}" \
  --out-dir "data/m1_runs/${TAG}" ${FOLD} ${ARGS:-}
