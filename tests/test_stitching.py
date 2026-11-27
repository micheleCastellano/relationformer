import numpy as np
import pytest

from pid2graph.constants import BORDER_ID, CONNECTOR_ID, NODE_LABEL_TO_ID
from pid2graph.stitching import border_decay, stitch_graphs

VALVE = NODE_LABEL_TO_ID['valve']


def test_border_decay_matches_paper_formula():
    boxes = np.array([[0, 40, 10, 60], [45, 45, 55, 55]], dtype=float)
    out = border_decay(boxes, np.array([0.9, 0.9]), patch_size=100, alpha=0.4)
    assert out[0] == pytest.approx(0.9 - 0.4)
    assert out[1] == pytest.approx(0.9 - 0.4 * np.exp(-3 * 45 * 2 / 100))


def test_duplicates_of_overlapping_patches_are_fused_and_edges_remapped():
    # the same valve and connector seen by two patches with offsets (0, 0) and (50, 0)
    p1 = {'boxes': np.array([[60, 40, 80, 60], [86, 46, 94, 54], [92, 46, 100, 54]], dtype=float),
          'labels': np.array([VALVE, CONNECTOR_ID, BORDER_ID]), 'scores': np.array([0.9, 0.8, 0.9]),
          'edges': np.array([[0, 1, 1], [1, 2, 1]]), 'edge_scores': np.array([0.9, 0.7])}
    p2 = {'boxes': np.array([[11, 41, 31, 61], [36, 46, 44, 54], [70, 46, 78, 54]], dtype=float),
          'labels': np.array([VALVE, CONNECTOR_ID, CONNECTOR_ID]), 'scores': np.array([0.95, 0.85, 0.9]),
          'edges': np.array([[0, 1, 1], [1, 2, 2]]), 'edge_scores': np.array([0.6, 0.8])}
    g = stitch_graphs([p1, p2], [(0, 0), (50, 0)], patch_size=100, scale=1.0, num_classes=10, alpha=0.0,
                      score_thresh=0.3, nms_iou=0.8, wbf_iou=0.5, min_match_size=0)
    assert sorted(g['labels'].tolist()) == sorted([VALVE, CONNECTOR_ID, CONNECTOR_ID])  # border node removed
    assert len(g['edges']) == 2
    valve = int(np.nonzero(g['labels'] == VALVE)[0][0])
    np.testing.assert_allclose(g['boxes'][valve], [60.5, 40.5, 80.5, 60.5], atol=0.6)
    edge_map = {frozenset(e[:2].tolist()): (int(e[2]), s) for e, s in zip(g['edges'], g['edge_scores'])}
    valve_edge = [v for k, v in edge_map.items() if valve in k][0]
    assert valve_edge == (1, pytest.approx(0.9))  # best score of the duplicated edge


def test_isolated_nodes_are_removed():
    p = {'boxes': np.array([[10, 10, 20, 20], [40, 40, 50, 50]], dtype=float), 'labels': np.array([VALVE, VALVE]),
         'scores': np.array([0.9, 0.9]), 'edges': np.zeros((0, 3), dtype=int), 'edge_scores': np.zeros(0)}
    g = stitch_graphs([p], [(0, 0)], patch_size=100, scale=1.0, num_classes=10, alpha=0.0)
    assert len(g['boxes']) == 0
    g = stitch_graphs([p], [(0, 0)], patch_size=100, scale=1.0, num_classes=10, alpha=0.0, remove_isolated=False)
    assert len(g['boxes']) == 2
