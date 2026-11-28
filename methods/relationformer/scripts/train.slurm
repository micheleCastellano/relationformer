#!/bin/bash
#SBATCH --job-name=pid2graph-train
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --output=logs/%x_%j.out
# Training on one node with all its GPUs (torchrun, DistributedDataParallel).
#
# Submit from the repository root:
#   EXP=run1 sbatch methods/relationformer/scripts/train.slurm
#   EXP=run1 BATCH=10 EXTRA="--amp bf16" sbatch methods/relationformer/scripts/train.slurm
#
# BATCH is per GPU: the paper uses 20 on one 48 GB GPU. If the job is resubmitted with the same EXP,
# training resumes from trained_weights/relationformer/runs/$EXP/last.pt.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
mkdir -p logs
# module load cuda/12.8                         # <-- cluster specific
source .venv/bin/activate

EXP=${EXP:?set EXP=<experiment name>}
METHOD_DIR=methods/relationformer
CONFIG=${CONFIG:-$METHOD_DIR/configs/pid2graph.yaml}
BATCH=${BATCH:-20}
EXTRA=${EXTRA:-}
NGPU=${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L | wc -l)}
WORKERS=$(( ${SLURM_CPUS_PER_TASK:-8} / NGPU ))

RESUME=""
LAST="trained_weights/relationformer/runs/$EXP/last.pt"
[ -f "$LAST" ] && RESUME="--resume $LAST"

# requeue the job shortly before the time limit (training resumes from last.pt)
trap 'echo "time limit reached: requeue"; scontrol requeue "$SLURM_JOB_ID"' USR1

torchrun --standalone --nproc_per_node "$NGPU" "$METHOD_DIR/train.py" \
    --config "$CONFIG" --exp-name "$EXP" -b "$BATCH" --workers "$WORKERS" $RESUME $EXTRA &
wait
