#!/bin/bash
# One-time environment setup on the cluster (run on a login node or inside an interactive job).
#
#   bash scripts/setup_env.sh
#
# Adapt the module names to your cluster ("module avail cuda python").
set -euo pipefail
cd "$(dirname "$0")/.."

# module load python/3.12 cuda/12.8            # <-- cluster specific

ENV_DIR=${ENV_DIR:-.venv}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}   # must match the CUDA module
# GPU architectures to compile the deformable attention kernel for (e.g. 8.0 A100, 9.0 H100, 12.0 Blackwell)
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-"8.0;8.6;9.0"}

python -m venv "$ENV_DIR"
source "$ENV_DIR/bin/activate"
pip install --upgrade pip
pip install torch torchvision --index-url "$TORCH_INDEX"
pip install -r requirements.txt ninja

# compiled multi-scale deformable attention (FORCE_CUDA allows building without a visible GPU)
(cd models/ops && FORCE_CUDA=1 python setup.py build install)

# ImageNet weights of the backbone: compute nodes often have no internet access
python -c "import torchvision; torchvision.models.resnet101(weights='IMAGENET1K_V1')"
python -m pytest -q tests
