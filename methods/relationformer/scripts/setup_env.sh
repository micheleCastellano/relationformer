#!/bin/bash
# One-time environment setup on the cluster (run on a login node or inside an interactive job).
#
#   bash methods/relationformer/scripts/setup_env.sh
#
# Adapt the module names to your cluster ("module avail cuda python").
set -euo pipefail
cd "$(dirname "$0")/../../.."   # repository root

module load nvhpc-hpcx-cuda12/25.1
module load gcc/12.4.0
export CUDA_HOME=/share/apps/hpc_sdk/Linux_x86_64/25.1/cuda/12.6
export CC=/share/apps/gcc/12.4.0/bin/gcc
export CXX=/share/apps/gcc/12.4.0/bin/g++
export CUDAHOSTCXX="$CXX"

ENV_DIR=${ENV_DIR:-.venv}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}   # must match the CUDA module
# GPU architectures to compile the deformable attention kernel for (e.g. 8.0 A100, 9.0 H100, 12.0 Blackwell)
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-"8.0;8.6"}

if [ ! -e "$ENV_DIR/bin/python" ]; then
    uv venv --managed-python --python 3.9.21 "$ENV_DIR"
fi
source "$ENV_DIR/bin/activate"
uv pip install --python "$ENV_DIR/bin/python" torch torchvision --index-url "$TORCH_INDEX"
uv pip install --python "$ENV_DIR/bin/python" -r methods/relationformer/requirements.txt ninja setuptools
# shared pid2graph package (editable: changes are picked up without reinstalling)
uv pip install --python "$ENV_DIR/bin/python" --no-build-isolation -e .

# compiled multi-scale deformable attention (FORCE_CUDA allows building without a visible GPU)
(cd methods/relationformer/models/ops && FORCE_CUDA=1 python setup.py build install)

# ImageNet weights of the backbone: compute nodes often have no internet access
python -c "import torchvision; torchvision.models.resnet101(weights='IMAGENET1K_V1')"
python -m pytest -q tests methods/relationformer/tests
