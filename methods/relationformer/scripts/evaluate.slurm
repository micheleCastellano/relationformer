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
# Submit from the repository root:
#   EXP=run1 sbatch methods/relationformer/scripts/evaluate.slurm   # uses trained_weights/relationformer/runs/$EXP/best.pt
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
mkdir -p logs
# module load cuda/12.8                         # <-- cluster specific
source .venv/bin/activate

EXP=${EXP:?set EXP=<experiment name>}
CKPT=${CKPT:-trained_weights/relationformer/runs/$EXP/best.pt}
python methods/relationformer/evaluate.py --checkpoint "$CKPT" --split test --out "results/relationformer/$EXP" --save-graphs \
    --workers "${SLURM_CPUS_PER_TASK:-4}"
