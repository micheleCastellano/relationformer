"""Evaluation metrics of Section III-E of the paper.

* symbol mAP: COCO-style AP at IoU 0.5 averaged over the symbol classes (no connectors, crossings
  or border nodes);
* node AP: AP at IoU 0.5 of all symbols, connectors and crossings collapsed to a single class;
* edge mAP: Algorithm A1. GT and predicted nodes are matched with the Hungarian algorithm on the
  GIoU of their boxes; every predicted edge is a TP when the matched GT nodes are connected by an
  edge of the same class, otherwise a FP; GT edges without a predicted counterpart are FN. AP is the
  non-interpolated AP of each edge class, FN count as positives that are never retrieved (giving
  them score 0, as with scikit-learn, would give AP 1 to a model that predicts no edges at all).

Predictions and ground truths are accumulated over the whole dataset before computing AP.
"""
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from .constants import BORDER_ID, EDGE_CLASSES, NODE_CLASSES, SYMBOL_IDS


def box_iou(a, b):
    a, b = np.asarray(a, dtype=np.float64).reshape(-1, 4), np.asarray(b, dtype=np.float64).reshape(-1, 4)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    union = area_a[:, None] + area_b[None] - inter
    return inter / np.maximum(union, 1e-12), union


def generalized_box_iou(a, b):
    a, b = np.asarray(a, dtype=np.float64).reshape(-1, 4), np.asarray(b, dtype=np.float64).reshape(-1, 4)
    iou, union = box_iou(a, b)
    lt = np.minimum(a[:, None, :2], b[None, :, :2])
    rb = np.maximum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    area = wh[..., 0] * wh[..., 1]
    return iou - (area - union) / np.maximum(area, 1e-12)


def coco_ap(scores, tps, n_gt):
    """AP with COCO 101-point interpolation."""
    if n_gt == 0:
        return float('nan')
    order = np.argsort(-np.asarray(scores), kind='mergesort')
    tp = np.asarray(tps, dtype=np.float64)[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-12)
    precision = np.maximum.accumulate(precision[::-1])[::-1] if len(precision) else precision
    ap = 0.0
    for r in np.linspace(0, 1, 101):
        k = np.searchsorted(recall, r, side='left')
        ap += precision[k] if k < len(precision) else 0.0
    return ap / 101


def ranked_ap(scores, tps, n_pos):
    """Non-interpolated AP (area under the step-wise PR curve, as scikit-learn's
    ``average_precision_score``) where ``n_pos`` also counts positives that were never predicted."""
    if n_pos == 0:
        return float('nan')
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind='mergesort')
    tp = np.asarray(tps, dtype=np.float64)[order]
    precision = np.cumsum(tp) / np.arange(1, len(tp) + 1)
    return float(np.sum(precision * tp) / n_pos)


def match_detections(pred_boxes, pred_scores, gt_boxes, iou_thr=0.5):
    """Greedy COCO matching of one image and one class. Returns tp flags in prediction order."""
    tp = np.zeros(len(pred_boxes), dtype=bool)
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return tp
    iou, _ = box_iou(pred_boxes, gt_boxes)
    used = np.zeros(len(gt_boxes), dtype=bool)
    for k in np.argsort(-pred_scores, kind='mergesort'):
        cand = np.where(used, -1.0, iou[k])
        g = int(np.argmax(cand))
        if cand[g] >= iou_thr:
            used[g] = True
            tp[k] = True
    return tp


class GraphEvaluator:
    """Accumulates predictions/ground truths and computes symbol mAP, node AP and edge mAP.

    Graph dicts contain numpy arrays: boxes [N, 4] xyxy, labels [N], edges [E, 3] (i, j, cls) and,
    for predictions, scores [N] and edge_scores [E].
    """

    def __init__(self, iou_thr=0.5):
        self.iou_thr = iou_thr
        self.det = defaultdict(lambda: {'scores': [], 'tp': [], 'n_gt': 0})  # key: class id or 'node'
        self.edge = defaultdict(lambda: {'scores': [], 'tp': [], 'n_fn': 0})  # key: edge class id
        self.n_graphs = 0

    def add(self, pred, gt):
        self.n_graphs += 1
        pb, pl, ps = pred['boxes'], pred['labels'], pred['scores']
        gb, gl = gt['boxes'], gt['labels']
        for c in SYMBOL_IDS:
            self._add_det(c, pb[pl == c], ps[pl == c], gb[gl == c])
        self._add_det('node', pb[pl != BORDER_ID], ps[pl != BORDER_ID], gb[gl != BORDER_ID])
        self._add_edges(pred, gt)

    def _add_det(self, key, boxes, scores, gt_boxes):
        d = self.det[key]
        d['scores'].extend(scores.tolist())
        d['tp'].extend(match_detections(boxes, scores, gt_boxes, self.iou_thr).tolist())
        d['n_gt'] += len(gt_boxes)

    def _add_edges(self, pred, gt):
        gt_edges = {frozenset((int(i), int(j))): int(c) for i, j, c in gt['edges']}
        if len(gt['boxes']) and len(pred['boxes']):
            cost = -generalized_box_iou(gt['boxes'], pred['boxes'])
            rows, cols = linear_sum_assignment(cost)
        else:
            rows = cols = np.zeros(0, dtype=np.int64)
        gt_to_pred = dict(zip(rows.tolist(), cols.tolist()))
        pred_to_gt = dict(zip(cols.tolist(), rows.tolist()))

        pred_edges = set()
        for (u, v, c), s in zip(pred['edges'], pred['edge_scores']):
            u, v, c = int(u), int(v), int(c)
            pred_edges.add(frozenset((u, v)))
            gu, gv = pred_to_gt.get(u), pred_to_gt.get(v)
            hit = gu is not None and gv is not None and gt_edges.get(frozenset((gu, gv))) == c
            self.edge[c]['scores'].append(float(s))
            self.edge[c]['tp'].append(bool(hit))
        for key, c in gt_edges.items():
            a, b = tuple(key)
            pa, pb = gt_to_pred.get(a), gt_to_pred.get(b)
            if pa is None or pb is None or frozenset((pa, pb)) not in pred_edges:
                self.edge[c]['n_fn'] += 1

    def merge(self, other):
        for k, d in other.det.items():
            for f in ('scores', 'tp'):
                self.det[k][f].extend(d[f])
            self.det[k]['n_gt'] += d['n_gt']
        for k, d in other.edge.items():
            for f in ('scores', 'tp'):
                self.edge[k][f].extend(d[f])
            self.edge[k]['n_fn'] += d['n_fn']
        self.n_graphs += other.n_graphs

    def state(self):
        return {'det': {k: dict(v) for k, v in self.det.items()},
                'edge': {k: dict(v) for k, v in self.edge.items()}, 'n_graphs': self.n_graphs}

    @classmethod
    def from_state(cls, state, iou_thr=0.5):
        ev = cls(iou_thr)
        for k, v in state['det'].items():
            ev.det[k] = v
        for k, v in state['edge'].items():
            ev.edge[k] = v
        ev.n_graphs = state['n_graphs']
        return ev

    def summarize(self):
        res = {}
        sym = {}
        for c in SYMBOL_IDS:
            d = self.det[c]
            sym[NODE_CLASSES[c - 1]] = coco_ap(d['scores'], d['tp'], d['n_gt'])
        valid = [v for v in sym.values() if not np.isnan(v)]
        res['symbol_mAP'] = float(np.mean(valid)) if valid else float('nan')
        d = self.det['node']
        res['node_AP'] = coco_ap(d['scores'], d['tp'], d['n_gt'])
        edge = {}
        for c in range(1, len(EDGE_CLASSES) + 1):
            d = self.edge[c]
            edge[EDGE_CLASSES[c - 1]] = ranked_ap(d['scores'], d['tp'], int(np.sum(d['tp'])) + d['n_fn'])
        valid = [v for v in edge.values() if not np.isnan(v)]
        res['edge_mAP'] = float(np.mean(valid)) if valid else float('nan')
        res.update({f'AP_symbol/{k}': v for k, v in sym.items()})
        res.update({f'AP_edge/{k}': v for k, v in edge.items()})
        res['n_graphs'] = self.n_graphs
        return res
