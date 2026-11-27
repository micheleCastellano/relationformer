import numpy as np

from pid2graph.constants import BORDER_ID, CONNECTOR_ID, NODE_LABEL_TO_ID
from pid2graph.patching import extract_patch, grid_positions

VALVE = NODE_LABEL_TO_ID['valve']


def point(x, y, s=14):
    return [x - s / 2, y - s / 2, x + s / 2, y + s / 2]


def test_grid_matches_released_patched_dataset():
    # offsets of "PID2Graph/Patched/Dataset PID" (7000x4500 plans, 1500px patches, 50% overlap)
    assert grid_positions(7000, 1500, 0.5) == [0, 687, 1375, 2062, 2750, 3437, 4125, 4812, 5500]
    assert grid_positions(4500, 1500, 0.5) == [0, 750, 1500, 2250, 3000]
    assert grid_positions(1000, 1500, 0.5) == [0]


def test_edge_leaving_the_patch_gets_a_border_node_on_the_border():
    boxes = np.array([point(100, 50), point(300, 50)], dtype=float)
    labels = np.array([CONNECTOR_ID, CONNECTOR_ID])
    edges = np.array([[0, 1, 2]])
    b, l, e = extract_patch(boxes, labels, edges, 0, 0, 200, border_box=14)
    assert l.tolist() == [CONNECTOR_ID, BORDER_ID]
    assert e.tolist() == [[0, 1, 2]]
    # the line y=50 leaves the patch at x=200: border box inside the patch, centered on the line
    np.testing.assert_allclose(b[1], [186, 43, 200, 57])


def test_edge_crossing_the_patch_gets_two_connected_border_nodes():
    boxes = np.array([point(-100, 80), point(300, 80)], dtype=float)
    labels = np.array([CONNECTOR_ID, CONNECTOR_ID])
    b, l, e = extract_patch(boxes, labels, np.array([[0, 1, 1]]), 0, 0, 200)
    assert l.tolist() == [BORDER_ID, BORDER_ID]
    assert e.tolist() == [[0, 1, 1]]
    assert b[0, 0] == 0 and b[1, 2] == 200


def test_partially_visible_symbols_are_clipped_or_dropped():
    boxes = np.array([[180, 40, 220, 60],   # half visible -> kept and clipped
                      [195, 100, 245, 120],  # 10% visible -> dropped
                      point(100, 110)], dtype=float)
    labels = np.array([VALVE, VALVE, CONNECTOR_ID])
    edges = np.array([[1, 2, 1]])
    b, l, e = extract_patch(boxes, labels, edges, 0, 0, 200, min_visible=0.2)
    assert l.tolist() == [VALVE, CONNECTOR_ID, BORDER_ID]
    np.testing.assert_allclose(b[0], [180, 40, 200, 60])
    assert e.tolist() == [[1, 2, 1]]
