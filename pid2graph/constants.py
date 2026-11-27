"""Class definitions shared by preprocessing, training and evaluation.

Label ids are 1-based: 0 is reserved for the "no object" / "no edge" class of the model.
"""

SYMBOL_CLASSES = ['general', 'valve', 'tank', 'pump', 'instrumentation', 'arrow', 'inlet/outlet']
POINT_CLASSES = ['connector', 'crossing', 'border_node']
NODE_CLASSES = SYMBOL_CLASSES + POINT_CLASSES
EDGE_CLASSES = ['solid', 'non-solid']

# Annotated labels that are dropped while reading the graphs.
IGNORED_NODE_LABELS = {'background'}

NODE_LABEL_TO_ID = {name: i + 1 for i, name in enumerate(NODE_CLASSES)}
EDGE_LABEL_TO_ID = {name: i + 1 for i, name in enumerate(EDGE_CLASSES)}

SYMBOL_IDS = [NODE_LABEL_TO_ID[c] for c in SYMBOL_CLASSES]
CONNECTOR_ID = NODE_LABEL_TO_ID['connector']
CROSSING_ID = NODE_LABEL_TO_ID['crossing']
BORDER_ID = NODE_LABEL_TO_ID['border_node']
POINT_IDS = [CONNECTOR_ID, CROSSING_ID, BORDER_ID]

SUBSETS = ['Dataset PID', 'PID2Graph Synthetic', 'PID2Graph OPEN100']
