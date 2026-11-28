"""From Relationformer outputs to an undirected, typed graph for every patch."""
import numpy as np
import torch


@torch.no_grad()
def graph_infer(h, out, relation_embed, node_thresh=0.0, edge_thresh=0.5, max_edges=0, chunk=20000):
    """
    Args:
        h: (object tokens [B, Q, D], relation token [B, Dr]) of the last decoder layer.
        out: model outputs with "pred_logits" [B, Q, C+1] and "pred_boxes" [B, Q, 4] (cx, cy, w, h).
        relation_embed: relation head of the model.
        node_thresh: minimum node confidence (on top of argmax != "no object").
        edge_thresh: an edge exists when 1 - p(no edge) >= edge_thresh.
        max_edges: if > 0, keep only the most confident edges of every image.
    Returns:
        list (one per image) of dicts with numpy arrays: boxes [N, 4] normalized xyxy, labels [N],
        scores [N], edges [K, 3] (i, j, cls) with i < j, edge_scores [K] (probability of cls).
        The edge probability averages both orderings of the pair (the graph is undirected).
    """
    object_token, relation_token = h
    prob = out['pred_logits'].float().softmax(-1)
    scores, labels = prob[..., 1:].max(-1)
    labels = labels + 1
    keep = (prob.argmax(-1) != 0) & (scores >= node_thresh)
    boxes = out['pred_boxes'].float()
    boxes = torch.cat((boxes[..., :2] - boxes[..., 2:] / 2, boxes[..., :2] + boxes[..., 2:] / 2), -1).clamp(0, 1)

    results = []
    for b in range(prob.shape[0]):
        idx = keep[b].nonzero().squeeze(1)
        n = len(idx)
        edges = np.zeros((0, 3), dtype=np.int64)
        edge_scores = np.zeros(0, dtype=np.float32)
        if n >= 2:
            pairs = torch.combinations(torch.arange(n, device=idx.device), 2)
            emb = object_token[b, idx]
            rel = relation_token[b]
            probs = []
            for p in pairs.split(chunk):
                f_ij = torch.cat((emb[p[:, 0]], emb[p[:, 1]], rel.expand(len(p), -1)), 1)
                f_ji = torch.cat((emb[p[:, 1]], emb[p[:, 0]], rel.expand(len(p), -1)), 1)
                probs.append((relation_embed(f_ij).float().softmax(-1) + relation_embed(f_ji).float().softmax(-1)) / 2)
            ep = torch.cat(probs)
            fg_score, fg_cls = ep[:, 1:].max(-1)
            sel = ((1 - ep[:, 0]) >= edge_thresh).nonzero().squeeze(1)
            if max_edges and len(sel) > max_edges:
                sel = sel[fg_score[sel].topk(max_edges).indices]
            edges = torch.cat((pairs[sel], (fg_cls[sel] + 1)[:, None]), 1).cpu().numpy()
            edge_scores = fg_score[sel].cpu().numpy()
        results.append({
            'boxes': boxes[b, idx].cpu().numpy(),
            'labels': labels[b, idx].cpu().numpy(),
            'scores': scores[b, idx].cpu().numpy(),
            'edges': edges,
            'edge_scores': edge_scores,
        })
    return results
