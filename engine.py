"""Training/evaluation building blocks shared by ``train.py`` and ``evaluate.py``."""
import math
import time
from collections import defaultdict
from contextlib import nullcontext

import numpy as np
import torch

from losses import SetCriterion
from models import build_model
from models.matcher import build_matcher
from pid2graph.inference import graph_infer
from pid2graph.metrics import GraphEvaluator
from pid2graph.stitching import stitch_graphs
from util.dist import all_gather_object, is_main_process, reduce_mean


def build_model_and_criterion(config, device):
    model = build_model(config).to(device)
    criterion = SetCriterion(config, build_matcher(config), model.relation_embed).to(device)
    return model, criterion


def _match(name, keywords):
    return any(k in name for k in keywords)


def build_optimizer(model, config):
    lr = float(config.TRAIN.LR)
    params = [
        {'params': [p for n, p in model.named_parameters()
                    if not _match(n, ['backbone', 'reference_points', 'sampling_offsets']) and p.requires_grad],
         'lr': lr},
        {'params': [p for n, p in model.named_parameters() if _match(n, ['backbone']) and p.requires_grad],
         'lr': float(config.TRAIN.LR_BACKBONE)},
        {'params': [p for n, p in model.named_parameters()
                    if _match(n, ['reference_points', 'sampling_offsets']) and p.requires_grad],
         'lr': lr * 0.1},
    ]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=float(config.TRAIN.WEIGHT_DECAY))
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, int(config.TRAIN.LR_DROP))
    return optimizer, scheduler


def autocast_context(config, device):
    amp = str(config.TRAIN.AMP or '').lower()
    if device.type != 'cuda' or amp not in ('bf16', 'fp16'):
        return nullcontext()
    return torch.autocast('cuda', dtype=torch.bfloat16 if amp == 'bf16' else torch.float16)


def to_device(targets, device):
    return [{k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in t.items()} for t in targets]


def train_one_epoch(model, criterion, loader, optimizer, scaler, config, device, epoch, writer=None, max_iters=0):
    model.train()
    criterion.train()
    sums, count = defaultdict(float), 0
    n_iters = len(loader) if not max_iters else min(max_iters, len(loader))
    t0 = time.time()
    for it, (images, targets) in enumerate(loader):
        if max_iters and it >= max_iters:
            break
        images = [im.to(device, non_blocking=True) for im in images]
        targets = to_device(targets, device)
        with autocast_context(config, device):
            h, out = model(images)
            losses = criterion(h, out, targets)
        loss = losses['total']
        if not math.isfinite(loss.item()):
            raise FloatingPointError(f'non finite loss at epoch {epoch} iteration {it}: {losses}')

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if config.TRAIN.CLIP_MAX_NORM > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.TRAIN.CLIP_MAX_NORM)
        scaler.step(optimizer)
        scaler.update()

        for k in ('total', 'class', 'nodes', 'boxes', 'edges', 'cards'):
            sums[k] += losses[k].item()
        count += 1
        if is_main_process() and (it % config.TRAIN.LOG_INTERVAL == 0 or it == n_iters - 1):
            speed = (time.time() - t0) / (it + 1)
            msg = ' '.join(f'{k} {losses[k].item():.4f}' for k in ('total', 'class', 'nodes', 'boxes', 'edges'))
            print(f'epoch {epoch} [{it + 1}/{n_iters}] {msg} | {speed:.2f}s/it', flush=True)
            if writer is not None:
                step = epoch * n_iters + it
                for k in ('total', 'class', 'nodes', 'boxes', 'edges', 'cards'):
                    writer.add_scalar(f'train_iter/{k}', losses[k].item(), step)
    return {k: reduce_mean(v / max(count, 1), device) for k, v in sums.items()}


def gt_graph(target, size):
    """Target of the dataset -> graph dict in pixel coordinates (xyxy)."""
    b = target['boxes'].cpu().numpy().astype(np.float64) * size
    boxes = np.concatenate((b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2), 1)
    return {'boxes': boxes, 'labels': target['labels'].cpu().numpy(), 'edges': target['edges'].cpu().numpy()}


@torch.no_grad()
def predict(model, loader, config, device, criterion=None, max_iters=0):
    """Run the model on a loader. Returns ({dataset index: (prediction, ground truth)}, mean losses)."""
    model.eval()
    preds = {}
    sums, count = defaultdict(float), 0
    for it, (images, targets) in enumerate(loader):
        if max_iters and it >= max_iters:
            break
        images = [im.to(device, non_blocking=True) for im in images]
        targets = to_device(targets, device)
        with autocast_context(config, device):
            h, out = model(images)
            if criterion is not None:
                losses = criterion(h, out, targets)
                for k in ('total', 'class', 'nodes', 'boxes', 'edges', 'cards'):
                    sums[k] += losses[k].item()
                count += 1
            results = graph_infer(h, out, model.relation_embed, node_thresh=config.EVAL.NODE_THRESH,
                                  edge_thresh=config.EVAL.EDGE_THRESH, max_edges=config.EVAL.MAX_EDGES)
        for img, tgt, res in zip(images, targets, results):
            size = img.shape[-1]
            res['boxes'] = res['boxes'] * size
            preds[tgt['index']] = (res, gt_graph(tgt, size))
    losses = {k: v / max(count, 1) for k, v in sums.items()}
    return preds, losses


def evaluate_patches(preds, dataset, config, by_subset=True):
    """Patch-level metrics, overall and per subset. ``preds`` is the output of ``predict``."""
    evaluators = defaultdict(lambda: GraphEvaluator(config.EVAL.IOU_THRESH))
    for idx, (pred, gt) in preds.items():
        evaluators['all'].add(pred, gt)
        if by_subset:
            evaluators[dataset.samples[idx]['subset']].add(pred, gt)
    return evaluators


def gather_evaluators(evaluators, iou_thr):
    """Merge evaluators of all ranks (only rank 0 gets the result)."""
    states = all_gather_object({k: v.state() for k, v in evaluators.items()})
    merged = {}
    for st in states:
        for k, s in st.items():
            ev = GraphEvaluator.from_state(s, iou_thr)
            if k in merged:
                merged[k].merge(ev)
            else:
                merged[k] = ev
    return merged


def evaluate_stitched(preds, dataset, config, return_graphs=False):
    """Stitch the patch predictions of every plan and evaluate them against the full plan graph."""
    meta = dataset.meta
    scale = meta['out_size'] / meta['patch_size']
    plan_index = dataset.plan_index()
    evaluators = defaultdict(lambda: GraphEvaluator(config.EVAL.IOU_THRESH))
    graphs = {}
    for plan in dataset.plans:
        key = (plan['subset'], plan['plan'])
        idxs = [i for i in plan_index.get(key, []) if i in preds]
        if not idxs:
            continue
        pred = stitch_graphs([preds[i][0] for i in idxs], [dataset.samples[i]['offset'] for i in idxs],
                             meta['patch_size'], scale, config.MODEL.NUM_OBJ_CLS,
                             alpha=config.STITCH.ALPHA, score_thresh=config.STITCH.SCORE_THRESH,
                             nms_iou=config.STITCH.NMS_IOU, wbf_iou=config.STITCH.WBF_IOU,
                             min_match_size=config.STITCH.MIN_MATCH_SIZE,
                             remove_isolated=config.STITCH.REMOVE_ISOLATED)
        gt = {'boxes': np.asarray(plan['boxes'], dtype=np.float64).reshape(-1, 4),
              'labels': np.asarray(plan['labels'], dtype=np.int64),
              'edges': np.asarray(plan['edges'], dtype=np.int64).reshape(-1, 3)}
        evaluators['all'].add(pred, gt)
        evaluators[plan['subset']].add(pred, gt)
        if return_graphs:
            graphs[key] = pred
    return (evaluators, graphs) if return_graphs else evaluators
