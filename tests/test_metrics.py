import numpy as np
import pytest

from pid2graph.constants import CONNECTOR_ID, NODE_LABEL_TO_ID
from pid2graph.metrics import GraphEvaluator, coco_ap, ranked_ap

VALVE = NODE_LABEL_TO_ID['valve']
BOXES = np.array([[0, 0, 10, 10], [20, 0, 30, 10], [40, 0, 50, 10]], dtype=float)
LABELS = np.array([VALVE, CONNECTOR_ID, VALVE])
GT = {'boxes': BOXES, 'labels': LABELS, 'edges': np.array([[0, 1, 1], [1, 2, 1]])}


def pred(edges, edge_scores, order=(0, 1, 2)):
    order = list(order)
    return {'boxes': BOXES[order], 'labels': LABELS[order], 'scores': np.full(3, 0.9),
            'edges': np.asarray(edges).reshape(-1, 3), 'edge_scores': np.asarray(edge_scores, dtype=float)}


def test_perfect_prediction_scores_one():
    ev = GraphEvaluator()
    ev.add(pred([[0, 1, 1], [1, 2, 1]], [0.9, 0.8]), GT)
    res = ev.summarize()
    assert res['symbol_mAP'] == pytest.approx(1.0)
    assert res['node_AP'] == pytest.approx(1.0)
    assert res['edge_mAP'] == pytest.approx(1.0)


def test_edge_map_follows_algorithm_a1():
    # predicted nodes are permuted: the Hungarian matching on the boxes has to undo the permutation
    ev = GraphEvaluator()
    p = pred([[2, 1, 1], [2, 0, 1]], [0.9, 0.8], order=(2, 1, 0))  # (0,1) correct, (0,2) false positive
    ev.add(p, GT)
    # ranking: TP (0.9), FP (0.8); the GT edge (1,2) is missed -> 2 positives
    assert ranked_ap([0.9, 0.8], [True, False], 2) == pytest.approx(0.5)
    assert ev.summarize()['edge_mAP'] == pytest.approx(0.5)


def test_no_predicted_edges_scores_zero():
    ev = GraphEvaluator()
    ev.add(pred(np.zeros((0, 3)), []), GT)
    assert ev.summarize()['edge_mAP'] == 0.0


def test_wrong_edge_class_is_a_false_positive_and_not_a_miss():
    ev = GraphEvaluator()
    ev.add(pred([[0, 1, 2], [1, 2, 1]], [0.9, 0.8]), GT)
    res = ev.summarize()
    assert res['AP_edge/solid'] == pytest.approx(1.0)  # (1,2) found, (0,1) not counted as FN
    assert np.isnan(res['AP_edge/non-solid'])  # no positive of this class: excluded from the mean
    assert res['edge_mAP'] == pytest.approx(1.0)


def test_coco_ap_interpolation():
    assert coco_ap([0.9, 0.8], [True, False], n_gt=1) == pytest.approx(1.0)
    assert coco_ap([0.9, 0.8], [False, True], n_gt=2) == pytest.approx(0.5 * 51 / 101)
