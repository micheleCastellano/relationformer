#!/bin/bash
#SBATCH --job-name=pid2graph-cuda-check
#SBATCH --partition=gpu_a40
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"

module load nvhpc-hpcx-cuda12/25.1
module load gcc/12.4.0
export CUDA_HOME=/share/apps/hpc_sdk/Linux_x86_64/25.1/cuda/12.6
export CC=/share/apps/gcc/12.4.0/bin/gcc CXX=/share/apps/gcc/12.4.0/bin/g++
export CUDAHOSTCXX="$CXX"
export TORCH_CUDA_ARCH_LIST="8.0;8.6"
export MAX_JOBS="${SLURM_CPUS_PER_TASK:-4}"
source .venv/bin/activate

python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print("GPU:", torch.cuda.get_device_name(0), flush=True)'
(cd methods/relationformer/models/ops && FORCE_CUDA=1 python setup.py build install)
(cd methods/relationformer && python - <<'PY'
import torch
from models.ops.functions.ms_deform_attn_func import MSDA, MSDeformAttnFunction, ms_deform_attn_core_pytorch

assert MSDA is not None, "CUDA extension failed to import"
torch.manual_seed(42)
shapes = torch.tensor([[2, 2]], dtype=torch.long, device='cuda')
starts = torch.tensor([0], dtype=torch.long, device='cuda')
value = torch.rand(1, 4, 2, 2, device='cuda', dtype=torch.double, requires_grad=True)
locations = torch.rand(1, 2, 2, 1, 2, 2, device='cuda', dtype=torch.double, requires_grad=True)
weights = torch.rand(1, 2, 2, 1, 2, device='cuda', dtype=torch.double, requires_grad=True)
inputs = (value, locations, weights)
actual = MSDeformAttnFunction.apply(value, shapes, starts, locations, weights, 1)
expected = ms_deform_attn_core_pytorch(value, shapes, locations, weights)
torch.testing.assert_close(actual, expected)
actual_grads = torch.autograd.grad(actual.sum(), inputs)
expected_grads = torch.autograd.grad(expected.sum(), inputs)
for actual_grad, expected_grad in zip(actual_grads, expected_grads):
    torch.testing.assert_close(actual_grad, expected_grad)
print('CUDA extension forward and backward checks passed', flush=True)
PY
)
python -m pytest -q tests methods/relationformer/tests
