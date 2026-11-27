"""Reading and writing of PID2Graph GraphML annotations."""
import xml.etree.ElementTree as ET

import numpy as np

from .constants import (EDGE_CLASSES, EDGE_LABEL_TO_ID, IGNORED_NODE_LABELS, NODE_CLASSES,
                        NODE_LABEL_TO_ID)

NS = '{http://graphml.graphdrawing.org/xmlns}'


def read_graphml(path):
    """Return (boxes [N,4] xyxy float, labels [N] int, edges [E,3] int (i, j, edge_cls)).

    Nodes with an ignored label are dropped together with their edges. Edges are undirected:
    duplicates and self loops are removed and each edge is stored once with i < j.
    """
    root = ET.parse(path).getroot()
    keys = {k.get('id'): k.get('attr.name') for k in root.iter(NS + 'key')}
    graph = root.find(NS + 'graph')

    index, boxes, labels = {}, [], []
    for node in graph.iter(NS + 'node'):
        data = {keys[d.get('key')]: d.text for d in node.findall(NS + 'data')}
        label = data.get('label')
        if label in IGNORED_NODE_LABELS:
            continue
        if label not in NODE_LABEL_TO_ID:
            raise ValueError(f'{path}: unknown node label {label!r}')
        index[node.get('id')] = len(boxes)
        boxes.append([float(data[k]) for k in ('xmin', 'ymin', 'xmax', 'ymax')])
        labels.append(NODE_LABEL_TO_ID[label])

    edges = {}
    for edge in graph.iter(NS + 'edge'):
        s, t = edge.get('source'), edge.get('target')
        if s not in index or t not in index or s == t:
            continue
        data = {keys[d.get('key')]: d.text for d in edge.findall(NS + 'data')}
        label = data.get('edge_label', 'solid')
        if label not in EDGE_LABEL_TO_ID:
            raise ValueError(f'{path}: unknown edge label {label!r}')
        i, j = sorted((index[s], index[t]))
        edges[(i, j)] = EDGE_LABEL_TO_ID[label]

    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    labels = np.asarray(labels, dtype=np.int64)
    edges = np.asarray([[i, j, c] for (i, j), c in edges.items()], dtype=np.int64).reshape(-1, 3)
    return boxes, labels, edges


def write_graphml(path, boxes, labels, edges, node_scores=None, edge_scores=None):
    """Write a graph in the PID2Graph GraphML layout (plus optional confidence scores)."""
    root = ET.Element('graphml', xmlns='http://graphml.graphdrawing.org/xmlns')
    key_defs = [('d0', 'node', 'label', 'string'), ('d1', 'node', 'xmin', 'double'),
                ('d2', 'node', 'xmax', 'double'), ('d3', 'node', 'ymin', 'double'),
                ('d4', 'node', 'ymax', 'double'), ('d5', 'node', 'score', 'double'),
                ('d9', 'edge', 'edge_label', 'string'), ('d10', 'edge', 'score', 'double')]
    for kid, kfor, name, typ in key_defs:
        ET.SubElement(root, 'key', id=kid, attrib={'for': kfor, 'attr.name': name, 'attr.type': typ})
    graph = ET.SubElement(root, 'graph', edgedefault='undirected')
    for n, (box, lab) in enumerate(zip(boxes, labels)):
        node = ET.SubElement(graph, 'node', id=f'n{n}')
        values = [('d0', NODE_CLASSES[int(lab) - 1]), ('d1', box[0]), ('d2', box[2]), ('d3', box[1]), ('d4', box[3])]
        if node_scores is not None:
            values.append(('d5', node_scores[n]))
        for kid, val in values:
            ET.SubElement(node, 'data', key=kid).text = val if isinstance(val, str) else f'{float(val):.2f}'
    for e, (i, j, c) in enumerate(edges):
        edge = ET.SubElement(graph, 'edge', source=f'n{int(i)}', target=f'n{int(j)}')
        ET.SubElement(edge, 'data', key='d9').text = EDGE_CLASSES[int(c) - 1]
        if edge_scores is not None:
            ET.SubElement(edge, 'data', key='d10').text = f'{float(edge_scores[e]):.4f}'
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding='utf-8', xml_declaration=True)
