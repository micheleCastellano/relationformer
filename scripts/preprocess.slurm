#!/bin/bash
#SBATCH --job-name=pid2graph-prep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# CPU job: PID2Graph/Complete -> patches + train/val/test split.
#   sbatch scripts/preprocess.slurm /path/to/PID2Graph/Complete
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p logs
source .venv/bin/activate

DATA_ROOT=${1:?usage: sbatch scripts/preprocess.slurm /path/to/PID2Graph/Complete [out_dir]}
OUT=${2:-./data/pid2graph_patches}
python preprocess.py --data-root "$DATA_ROOT" --out "$OUT" --workers "${SLURM_CPUS_PER_TASK:-8}"


# cd /mnt/beegfs/mcastellano/relationformer && sbatch scripts/preprocess.slurm /mnt/beegfs/mcastellano/PID2Graph/Complete