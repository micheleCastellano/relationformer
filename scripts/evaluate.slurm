#!/bin/bash
#SBATCH --job-name=pid2graph-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
# Patch-level and stitched (full plan) evaluation of a checkpoint on the test split.
#   EXP=run1 sbatch scripts/evaluate.slurm            # uses trained_weights/runs/$EXP/best.pt
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p logs
# module load cuda/12.8                         # <-- cluster specific
source .venv/bin/activate

EXP=${EXP:?set EXP=<experiment name>}
CKPT=${CKPT:-trained_weights/runs/$EXP/best.pt}
python evaluate.py --checkpoint "$CKPT" --split test --out "results/$EXP" --save-graphs \
    --workers "${SLURM_CPUS_PER_TASK:-4}"
