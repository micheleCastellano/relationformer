"""Merging of patch graphs into the graph of the full plan (Section III-B of the paper).

1. confidence of every box lowered near the patch border: c' = c - alpha * exp(-3 |2 d / S|);
2. low-confidence boxes (and border nodes, which only exist inside patches) are discarded;
3. boxes are moved to plan coordinates;
4. class-agnostic NMS with a high IoU threshold removes duplicates;
5. weighted boxes fusion (WBF) with a lower IoU threshold fuses the remaining boxes;
6. edges are mapped onto the fused nodes; self loops and (optionally) isolated nodes are removed.
"""
import numpy as np

from .constants import BORDER_ID
from .metrics import box_iou


def border_decay(boxes, scores, patch_size, alpha):
    d = np.minimum.reduce([boxes[:, 0], boxes[:, 1], patch_size - boxes[:, 2], patch_size - boxes[:, 3]])
    d = np.clip(d, 0, None)
    return scores - alpha * np.exp(-3 * np.abs(d * 2 / patch_size))


def _expand(boxes, min_size):
    """Boxes enlarged (around their center) to at least ``min_size`` for the IoU of the merging steps."""
    if min_size <= 0:
        return boxes
    c = (boxes[:, :2] + boxes[:, 2:]) / 2
    half = np.maximum(boxes[:, 2:] - boxes[:, :2], min_size) / 2
    return np.concatenate((c - half, c + half), 1)


def nms_assign(boxes, scores, iou_thr):
    """Class-agnostic NMS. Returns, for every box, the index of the box that suppressed it (or itself)."""
    order = np.argsort(-scores, kind='mergesort')
    owner = -np.ones(len(boxes), dtype=np.int64)
    for k in order:
        if owner[k] >= 0:
            continue
        free = np.nonzero(owner < 0)[0]
        iou, _ = box_iou(boxes[k:k + 1], boxes[free])
        owner[free[iou[0] >= iou_thr]] = k
        owner[k] = k
    return owner


def weighted_boxes_fusion(boxes, scores, labels, iou_thr, num_classes, match_boxes=None):
    """Class-agnostic WBF. Returns fused boxes/scores/labels and the cluster id of every input box."""
    match_boxes = boxes if match_boxes is None else match_boxes
    order = np.argsort(-scores, kind='mergesort')
    cluster = -np.ones(len(boxes), dtype=np.int64)
    members = []
    fused = np.zeros((len(boxes), 4))
    fused_match = np.zeros((len(boxes), 4))
    for k in order:
        n = len(members)
        if n:
            iou, _ = box_iou(match_boxes[k:k + 1], fused_match[:n])
            best = int(np.argmax(iou[0]))
            if iou[0, best] >= iou_thr:
                members[best].append(k)
                cluster[k] = best
                m = np.asarray(members[best])
                w = scores[m][:, None]
                fused[best] = (boxes[m] * w).sum(0) / w.sum()
                fused_match[best] = (match_boxes[m] * w).sum(0) / w.sum()
                continue
        cluster[k] = n
        members.append([k])
        fused[n] = boxes[k]
        fused_match[n] = match_boxes[k]

    out_scores, out_labels = [], []
    for m in members:
        m = np.asarray(m)
        out_scores.append(scores[m].mean())
        votes = np.bincount(labels[m], weights=scores[m], minlength=num_classes + 1)
        out_labels.append(int(np.argmax(votes)))
    return (fused[:len(members)], np.asarray(out_scores), np.asarray(out_labels, dtype=np.int64), cluster)


def stitch_graphs(patches, offsets, patch_size, scale, num_classes, alpha=0.4, score_thresh=0.3,
                  nms_iou=0.8, wbf_iou=0.55, min_match_size=0.0, remove_isolated=True):
    """
    Args:
        patches: list of patch predictions (``graph_infer`` output, boxes in pixels of the stored patch).
        offsets: list of (x0, y0) offsets of the patches in the plan.
        patch_size: patch size in plan pixels. scale: stored patch size / patch_size.
        min_match_size: boxes smaller than this (plan pixels) are enlarged when computing the IoU of
            NMS/WBF, so that slightly shifted point nodes predicted by different patches are merged.
    Returns:
        plan graph dict (boxes xyxy in plan pixels, labels, scores, edges, edge_scores).
    """
    all_boxes, all_scores, all_labels, owners = [], [], [], []
    local_to_global = []
    for p, (pred, (x0, y0)) in enumerate(zip(patches, offsets)):
        boxes = np.asarray(pred['boxes'], dtype=np.float64).reshape(-1, 4) / scale
        scores = border_decay(boxes, np.asarray(pred['scores'], dtype=np.float64), patch_size, alpha)
        keep = (scores >= score_thresh) & (np.asarray(pred['labels']) != BORDER_ID)
        g = -np.ones(len(boxes), dtype=np.int64)
        g[keep] = np.arange(keep.sum()) + sum(len(b) for b in all_boxes)
        local_to_global.append(g)
        all_boxes.append(boxes[keep] + np.array([x0, y0, x0, y0]))
        all_scores.append(scores[keep])
        all_labels.append(np.asarray(pred['labels'])[keep])

    boxes = np.concatenate(all_boxes) if all_boxes else np.zeros((0, 4))
    scores = np.concatenate(all_scores) if all_scores else np.zeros(0)
    labels = np.concatenate(all_labels).astype(np.int64) if all_labels else np.zeros(0, dtype=np.int64)
    empty = {'boxes': np.zeros((0, 4)), 'labels': np.zeros(0, dtype=np.int64), 'scores': np.zeros(0),
             'edges': np.zeros((0, 3), dtype=np.int64), 'edge_scores': np.zeros(0)}
    if len(boxes) == 0:
        return empty

    match = _expand(boxes, min_match_size)
    owner = nms_assign(match, scores, nms_iou)
    kept = np.nonzero(owner == np.arange(len(owner)))[0]
    f_boxes, f_scores, f_labels, cluster = weighted_boxes_fusion(
        boxes[kept], scores[kept], labels[kept], wbf_iou, num_classes, match_boxes=match[kept])
    kept_pos = -np.ones(len(boxes), dtype=np.int64)
    kept_pos[kept] = np.arange(len(kept))
    node_of = cluster[kept_pos[owner]]  # fused node of every collected box

    edge_best = {}
    for pred, g in zip(patches, local_to_global):
        for (i, j, c), s in zip(pred['edges'], pred['edge_scores']):
            if g[i] < 0 or g[j] < 0:
                continue
            u, v = node_of[g[i]], node_of[g[j]]
            if u == v:
                continue
            key = (min(u, v), max(u, v))
            if key not in edge_best or s > edge_best[key][1]:
                edge_best[key] = (int(c), float(s))

    edges = np.asarray([[u, v, c] for (u, v), (c, _) in edge_best.items()], dtype=np.int64).reshape(-1, 3)
    edge_scores = np.asarray([s for _, s in edge_best.values()], dtype=np.float64)

    if remove_isolated:
        used = np.zeros(len(f_boxes), dtype=bool)
        used[edges[:, :2].reshape(-1)] = True
        remap = -np.ones(len(f_boxes), dtype=np.int64)
        remap[used] = np.arange(used.sum())
        f_boxes, f_scores, f_labels = f_boxes[used], f_scores[used], f_labels[used]
        if len(edges):
            edges = np.stack((remap[edges[:, 0]], remap[edges[:, 1]], edges[:, 2]), 1)
    return {'boxes': f_boxes, 'labels': f_labels, 'scores': f_scores, 'edges': edges, 'edge_scores': edge_scores}
