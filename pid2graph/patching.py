"""Splitting a full P&ID graph into overlapping patches (Section III-A/III-B of the paper).

All coordinates are pixels of the resized plan (default 7000x4500). Inside a patch, a symbol is
kept when a sufficient fraction of its box is visible (its box is clipped to the patch), a point
node (connector/crossing) when its center is inside the patch. Every edge that leaves the patch is
cut where it crosses the patch border and a ``border_node`` is inserted there.
"""
import math

import numpy as np

from .constants import BORDER_ID, POINT_IDS


def grid_positions(length, patch_size, overlap):
    """Evenly spaced patch offsets along one axis so that neighbours overlap by at least ``overlap``."""
    if length <= patch_size:
        return [0]
    max_stride = patch_size * (1.0 - overlap)
    n = int(math.ceil((length - patch_size) / max_stride - 1e-9)) + 1
    return [int(math.floor(v)) for v in np.linspace(0, length - patch_size, n)]


def box_centers(boxes):
    return np.stack(((boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2), 1)


def set_point_boxes(boxes, labels, size):
    """Give point-like nodes (connectors, crossings, border nodes) a uniform square box."""
    boxes = boxes.copy()
    point = np.isin(labels, POINT_IDS)
    c = box_centers(boxes[point])
    boxes[point] = np.concatenate((c - size / 2, c + size / 2), 1)
    return boxes


def clip_segment(p, q, size):
    """Liang-Barsky clipping of segment p->q against [0, size]^2. Returns (t0, t1) or None."""
    d = q - p
    t0, t1 = 0.0, 1.0
    for pk, qk in ((-d[0], p[0]), (d[0], size - p[0]), (-d[1], p[1]), (d[1], size - p[1])):
        if pk == 0:
            if qk < 0:
                return None
        else:
            t = qk / pk
            if pk < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
    if t0 > t1:
        return None
    return t0, t1


def extract_patch(boxes, labels, edges, x0, y0, size, min_visible=0.1, border_box=14.0, min_segment=2.0):
    """Graph of the patch [x0, x0+size) x [y0, y0+size) in patch pixel coordinates.

    Args:
        boxes: [N, 4] xyxy plan coordinates. labels: [N] node class ids. edges: [E, 3] (i, j, cls).
    Returns:
        boxes [M, 4], labels [M], edges [F, 3] of the patch graph.
    """
    b = boxes - np.array([x0, y0, x0, y0], dtype=np.float64)
    centers = box_centers(b)
    clipped = np.clip(b, 0, size)
    area = np.maximum((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 1e-9)
    vis_w = clipped[:, 2] - clipped[:, 0]
    vis_h = clipped[:, 3] - clipped[:, 1]
    visible = np.where((vis_w > 0) & (vis_h > 0), vis_w * vis_h / area, 0.0)

    is_point = np.isin(labels, POINT_IDS)
    center_inside = (centers >= 0).all(1) & (centers < size).all(1)
    keep = np.where(is_point, center_inside, visible >= min_visible)

    new_index = -np.ones(len(boxes), dtype=np.int64)
    new_index[keep] = np.arange(keep.sum())
    out_boxes = [clipped[k] for k in np.nonzero(keep)[0]]
    out_labels = [int(labels[k]) for k in np.nonzero(keep)[0]]
    anchors = box_centers(clipped)  # center of the visible part, always inside the patch for kept nodes

    half = border_box / 2
    border_nodes = {}

    def border_node(pt):
        c = np.clip(pt, half, size - half)
        key = (int(round(pt[0])), int(round(pt[1])))
        if key not in border_nodes:
            border_nodes[key] = len(out_boxes)
            out_boxes.append(np.array([c[0] - half, c[1] - half, c[0] + half, c[1] + half]))
            out_labels.append(BORDER_ID)
        return border_nodes[key]

    out_edges = set()
    for i, j, cls in edges:
        ki, kj = keep[i], keep[j]
        if ki and kj:
            u, v = new_index[i], new_index[j]
        elif ki or kj:
            if kj:
                i, j = j, i
            p, q = anchors[i], centers[j]
            t = clip_segment(p, q, size)
            if t is None:
                continue
            u, v = new_index[i], border_node(p + t[1] * (q - p))
        else:
            p, q = centers[i], centers[j]
            t = clip_segment(p, q, size)
            if t is None or (t[1] - t[0]) * np.linalg.norm(q - p) < min_segment:
                continue
            u, v = border_node(p + t[0] * (q - p)), border_node(p + t[1] * (q - p))
        if u != v:
            out_edges.add((min(u, v), max(u, v), int(cls)))

    out_boxes = np.asarray(out_boxes, dtype=np.float64).reshape(-1, 4)
    out_labels = np.asarray(out_labels, dtype=np.int64)
    out_edges = np.asarray(sorted(out_edges), dtype=np.int64).reshape(-1, 3)
    return out_boxes, out_labels, out_edges
