"""Training of the Relationformer on PID2Graph patches.

Run from the repository root (``DATA.ROOT`` and ``TRAIN.SAVE_PATH`` are relative to it).

Single GPU::

    python methods/relationformer/train.py --exp-name run1

Multi GPU (one node)::

    torchrun --nproc_per_node 4 methods/relationformer/train.py --exp-name run1

Fine-tuning from a previous run (paper: pre-training on synthetic plans, then fine-tuning)::

    python methods/relationformer/train.py --exp-name ft --pretrain trained_weights/relationformer/runs/run1/best.pt
"""
import argparse
import os
import random

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, DistributedSampler, RandomSampler, SequentialSampler, Subset
from torch.utils.tensorboard import SummaryWriter

from engine import (build_model_and_criterion, build_optimizer, evaluate_patches, gather_evaluators, predict,
                    train_one_epoch)
from pid2graph.dataset import PIDAugment, PIDPatchDataset, collate
from util.config import load_config, to_dict
from util.dist import init_distributed, is_main_process, reduce_mean


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'configs', 'pid2graph.yaml'))
    p.add_argument('--exp-name', required=True)
    p.add_argument('-b', '--batch-size', type=int, default=None, help='batch size per GPU')
    p.add_argument('--data-root', default=None)
    p.add_argument('--epochs', type=int, default=None)
    p.add_argument('--workers', type=int, default=None)
    p.add_argument('--resume', default='', help='checkpoint to resume (model, optimizer, scheduler, epoch)')
    p.add_argument('--pretrain', default=None, help='checkpoint to initialise the model from')
    p.add_argument('--amp', default=None, choices=['', 'bf16', 'fp16'])
    p.add_argument('--device', default='cuda')
    p.add_argument('--max-iters', type=int, default=0, help='debug: iterations per epoch')
    p.add_argument('--max-samples', type=int, default=0, help='debug: number of train/val patches')
    return p.parse_args()


def apply_overrides(config, args):
    if args.batch_size is not None:
        config.DATA.BATCH_SIZE = args.batch_size
    if args.data_root is not None:
        config.DATA.ROOT = args.data_root
    if args.epochs is not None:
        config.TRAIN.EPOCHS = args.epochs
    if args.workers is not None:
        config.DATA.NUM_WORKERS = args.workers
    if args.pretrain is not None:
        config.TRAIN.PRETRAIN = args.pretrain
    if args.amp is not None:
        config.TRAIN.AMP = args.amp
    config.log.exp_name = args.exp_name
    return config


def load_weights(model, path):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    state = ckpt.get('model', ckpt)
    own = model.state_dict()
    # heads whose shape differs (e.g. a different number of classes) are re-initialised
    compatible = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    skipped = sorted(set(state) - set(compatible))
    if is_main_process():
        print(f'Loaded {path}: {len(compatible)} tensors, {len(missing)} missing, {len(skipped)} skipped')


def main():
    args = parse_args()
    distributed, rank, local_rank, world_size = init_distributed()
    config = apply_overrides(load_config(args.config), args)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == 'cpu' else 'cpu')
    if device.type == 'cuda':
        device = torch.device('cuda', torch.cuda.current_device())

    seed = int(config.DATA.SEED) + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True

    exp_dir = os.path.join(config.TRAIN.SAVE_PATH, 'runs', config.log.exp_name)
    writer = None
    if is_main_process():
        os.makedirs(exp_dir, exist_ok=True)
        with open(os.path.join(exp_dir, 'config.yaml'), 'w') as f:
            yaml.safe_dump(to_dict(config), f, sort_keys=False)
        writer = SummaryWriter(exp_dir)
        print(f'Experiment dir: {exp_dir} | world size {world_size} | batch/GPU {config.DATA.BATCH_SIZE}')

    augment = PIDAugment(config.AUGMENT, seed=seed) if config.AUGMENT.ENABLED else None
    max_nodes = config.MODEL.DECODER.NUM_QUERIES - 1
    train_ds = PIDPatchDataset(config.DATA.ROOT, 'train', augment=augment, max_nodes=max_nodes,
                               subsets=config.DATA.TRAIN_SUBSETS or None)
    val_ds = PIDPatchDataset(config.DATA.ROOT, 'val', max_nodes=max_nodes)
    train_set, val_set = train_ds, val_ds
    if args.max_samples:
        train_set = Subset(train_ds, range(min(args.max_samples, len(train_ds))))
        val_set = Subset(val_ds, range(min(args.max_samples, len(val_ds))))
    if is_main_process():
        print(f'train patches: {len(train_set)} | val patches: {len(val_set)}')

    train_sampler = DistributedSampler(train_set, shuffle=True) if distributed else RandomSampler(train_set)
    val_sampler = DistributedSampler(val_set, shuffle=False) if distributed else SequentialSampler(val_set)
    loader_kw = dict(batch_size=config.DATA.BATCH_SIZE, num_workers=config.DATA.NUM_WORKERS, collate_fn=collate,
                     pin_memory=device.type == 'cuda', persistent_workers=config.DATA.NUM_WORKERS > 0)
    train_loader = DataLoader(train_set, sampler=train_sampler, drop_last=True, **loader_kw)
    val_loader = DataLoader(val_set, sampler=val_sampler, **loader_kw)

    model, criterion = build_model_and_criterion(config, device)
    if config.TRAIN.PRETRAIN:
        load_weights(model, config.TRAIN.PRETRAIN)
    model_without_ddp = model
    if distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[device.index] if device.type == 'cuda' else None)
    if is_main_process():
        print('trainable parameters:', sum(p.numel() for p in model_without_ddp.parameters() if p.requires_grad))

    optimizer, scheduler = build_optimizer(model_without_ddp, config)
    scaler = torch.amp.GradScaler('cuda', enabled=str(config.TRAIN.AMP).lower() == 'fp16')

    start_epoch, best_val = 0, float('inf')
    if args.resume:
        ckpt = torch.load(args.resume, map_location='cpu', weights_only=False)
        model_without_ddp.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        scaler.load_state_dict(ckpt['scaler'])
        start_epoch, best_val = ckpt['epoch'] + 1, ckpt.get('best_val', best_val)
        if is_main_process():
            print(f'Resumed from {args.resume} at epoch {start_epoch}')

    for epoch in range(start_epoch, config.TRAIN.EPOCHS):
        if distributed:
            train_sampler.set_epoch(epoch)
        train_losses = train_one_epoch(model, criterion, train_loader, optimizer, scaler, config, device, epoch,
                                       writer=writer, max_iters=args.max_iters)
        scheduler.step()

        val_losses, metrics = {}, {}
        if (epoch + 1) % config.TRAIN.VAL_INTERVAL == 0 or epoch + 1 == config.TRAIN.EPOCHS:
            preds, val_losses = predict(model_without_ddp, val_loader, config, device, criterion=criterion,
                                        max_iters=args.max_iters)
            val_losses = {k: reduce_mean(v, device) for k, v in val_losses.items()}
            evaluators = gather_evaluators(evaluate_patches(preds, val_ds, config, by_subset=False),
                                           config.EVAL.IOU_THRESH)
            if is_main_process():
                metrics = evaluators['all'].summarize()

        if is_main_process():
            for k, v in train_losses.items():
                writer.add_scalar(f'train/{k}', v, epoch)
            for k, v in val_losses.items():
                writer.add_scalar(f'val/{k}', v, epoch)
            for k in ('symbol_mAP', 'node_AP', 'edge_mAP'):
                if k in metrics:
                    writer.add_scalar(f'val/{k}', metrics[k], epoch)
            writer.add_scalar('lr', optimizer.param_groups[0]['lr'], epoch)
            summary = ' '.join(f'{k} {metrics[k]:.4f}' for k in ('symbol_mAP', 'node_AP', 'edge_mAP') if k in metrics)
            val_msg = f' | val loss {val_losses["total"]:.4f} | {summary}' if val_losses else ''
            print(f'== epoch {epoch}: train loss {train_losses.get("total", float("nan")):.4f}{val_msg}', flush=True)

            ckpt = {'model': model_without_ddp.state_dict(), 'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(), 'epoch': epoch,
                    'config': to_dict(config), 'metrics': metrics, 'val_losses': val_losses}
            if val_losses and val_losses['total'] < best_val:
                best_val = val_losses['total']
                ckpt['best_val'] = best_val
                torch.save(ckpt, os.path.join(exp_dir, 'best.pt'))
                print(f'   new best validation loss {best_val:.4f} -> best.pt')
            ckpt['best_val'] = best_val
            torch.save(ckpt, os.path.join(exp_dir, 'last.pt'))

    if writer is not None:
        writer.close()
    if distributed:
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
