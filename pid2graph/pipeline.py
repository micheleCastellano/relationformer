"""Model-agnostic evaluation pipeline: patch predictions -> patch metrics, stitched plans, plan metrics.

Every method only has to produce, for the patches of a ``PIDPatchDataset``, a dict
``{dataset index: (prediction, ground truth)}`` where both are patch graphs::

    {'boxes': [N, 4] xyxy in pixels of the stored patch, 'labels': [N],
     'edges': [K, 3] (i, j, cls) with i < j}

predictions also carry ``'scores'`` [N] and ``'edge_scores'`` [K] (confidences in [0, 1]).
The ground truth of a patch can be obtained with ``target_to_graph``.
"""
import os
from collections import defaultdict

import numpy as np

from .graphml import write_graphml
from .metrics import GraphEvaluator
from .stitching import stitch_graphs

SUMMARY_KEYS = ('symbol_mAP', 'node_AP', 'edge_mAP')


def target_to_graph(target, size):
    """Target of ``PIDPatchDataset`` (normalized cx, cy, w, h) -> patch graph in pixels (xyxy)."""
    b = np.asarray(target['boxes'], dtype=np.float64) * size
    boxes = np.concatenate((b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2), 1)
    return {'boxes': boxes, 'labels': np.asarray(target['labels']), 'edges': np.asarray(target['edges'])}


def stitch_kwargs_from_config(stitch_cfg):
    """``STITCH`` section of a YAML config -> keyword arguments of ``stitch_graphs``."""
    return dict(alpha=stitch_cfg['ALPHA'], score_thresh=stitch_cfg['SCORE_THRESH'], nms_iou=stitch_cfg['NMS_IOU'],
                wbf_iou=stitch_cfg['WBF_IOU'], min_match_size=stitch_cfg['MIN_MATCH_SIZE'],
                remove_isolated=stitch_cfg['REMOVE_ISOLATED'])


def evaluate_patches(preds, dataset, iou_thr, by_subset=True):
    """Patch-level metrics, overall (key ``'all'``) and per subset."""
    evaluators = defaultdict(lambda: GraphEvaluator(iou_thr))
    for idx, (pred, gt) in preds.items():
        evaluators['all'].add(pred, gt)
        if by_subset:
            evaluators[dataset.samples[idx]['subset']].add(pred, gt)
    return evaluators


def evaluate_stitched(preds, dataset, num_classes, iou_thr, stitch_kwargs, return_graphs=False):
    """Stitch the patch predictions of every plan and evaluate them against the full plan graph."""
    meta = dataset.meta
    scale = meta['out_size'] / meta['patch_size']
    plan_index = dataset.plan_index()
    evaluators = defaultdict(lambda: GraphEvaluator(iou_thr))
    graphs = {}
    for plan in dataset.plans:
        key = (plan['subset'], plan['plan'])
        idxs = [i for i in plan_index.get(key, []) if i in preds]
        if not idxs:
            continue
        pred = stitch_graphs([preds[i][0] for i in idxs], [dataset.samples[i]['offset'] for i in idxs],
                             meta['patch_size'], scale, num_classes, **stitch_kwargs)
        gt = {'boxes': np.asarray(plan['boxes'], dtype=np.float64).reshape(-1, 4),
              'labels': np.asarray(plan['labels'], dtype=np.int64),
              'edges': np.asarray(plan['edges'], dtype=np.int64).reshape(-1, 3)}
        evaluators['all'].add(pred, gt)
        evaluators[plan['subset']].add(pred, gt)
        if return_graphs:
            graphs[key] = pred
    return (evaluators, graphs) if return_graphs else evaluators


def format_table(title, results):
    """``{subset: summarize()}`` -> text table (values in %)."""
    lines = [title, f'{"subset":<22}' + ''.join(f'{k:>12}' for k in SUMMARY_KEYS) + f'{"graphs":>8}']
    for name, r in results.items():
        lines.append(f'{name:<22}' + ''.join(f'{100 * r[k]:>12.2f}' for k in SUMMARY_KEYS) + f'{r["n_graphs"]:>8}')
    return '\n'.join(lines)


def write_plan_graphs(graphs, out_dir):
    """Stitched graphs (``evaluate_stitched(..., return_graphs=True)``) -> ``<out_dir>/graphs/<subset>/<plan>.graphml``."""
    for (subset, plan), g in graphs.items():
        folder = os.path.join(out_dir, 'graphs', subset.replace(' ', '_'))
        os.makedirs(folder, exist_ok=True)
        write_graphml(os.path.join(folder, f'{plan}.graphml'), g['boxes'], g['labels'], g['edges'],
                      node_scores=g['scores'], edge_scores=g['edge_scores'])
