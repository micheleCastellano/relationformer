"""Minimal helpers for torch.distributed (torchrun / SLURM)."""
import os

import torch
import torch.distributed as dist


def is_dist_avail_and_initialized():
    return dist.is_available() and dist.is_initialized()


def get_world_size():
    return dist.get_world_size() if is_dist_avail_and_initialized() else 1


def get_rank():
    return dist.get_rank() if is_dist_avail_and_initialized() else 0


def is_main_process():
    return get_rank() == 0


def init_distributed(backend=None):
    """Initialise the process group from the torchrun environment variables.

    Returns (distributed, rank, local_rank, world_size).
    """
    if 'RANK' not in os.environ and 'SLURM_PROCID' in os.environ and int(os.environ.get('SLURM_NTASKS', 1)) > 1:
        raise RuntimeError('launch multi-GPU jobs with torchrun (see scripts/train.slurm)')
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    if world_size <= 1:
        return False, 0, 0, 1
    rank = int(os.environ['RANK'])
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank % torch.cuda.device_count())
    backend = backend or ('nccl' if torch.cuda.is_available() and os.name != 'nt' else 'gloo')
    dist.init_process_group(backend=backend)
    dist.barrier()
    return True, rank, local_rank, world_size


def all_gather_object(obj):
    if not is_dist_avail_and_initialized():
        return [obj]
    out = [None] * get_world_size()
    dist.all_gather_object(out, obj)
    return out


def reduce_mean(value, device):
    t = torch.as_tensor(value, dtype=torch.float64, device=device)
    if is_dist_avail_and_initialized():
        dist.all_reduce(t)
        t /= get_world_size()
    return t.item()
