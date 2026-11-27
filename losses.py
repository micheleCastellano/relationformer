"""Set criterion of the Relationformer for undirected, typed P&ID graphs."""
import torch
import torch.nn.functional as F
from torch import nn

from util.box_ops import box_cxcywh_to_xyxy, generalized_box_iou
from util.dist import get_world_size, is_dist_avail_and_initialized


class SetCriterion(nn.Module):
    """Loss of the Relationformer.

    1) Hungarian matching between object queries and ground truth nodes;
    2) node losses on the matched pairs (class, L1 and GIoU of the boxes);
    3) edge loss on pairs of matched queries: every annotated edge is a positive in both directions
       (the graph is undirected), random non-adjacent pairs are negatives (class 0).
    """

    def __init__(self, config, matcher, relation_embed):
        super().__init__()
        self.matcher = matcher
        self.relation_embed = relation_embed
        self.num_classes = config.MODEL.NUM_OBJ_CLS + 1
        self.eos_coef = config.TRAIN.EOS_COEF
        self.fg_edge = config.TRAIN.FG_EDGE_PER_IMG
        self.bg_edge = config.TRAIN.BG_EDGE_PER_IMG
        self.weight_dict = {'boxes': config.TRAIN.W_BBOX,
                            'class': config.TRAIN.W_CLASS,
                            'cards': config.TRAIN.W_CARD,
                            'nodes': config.TRAIN.W_NODE,
                            'edges': config.TRAIN.W_EDGE}
        if config.MODEL.DECODER.AUX_LOSS:
            for i in range(config.MODEL.DECODER.DEC_LAYERS - 1):
                self.weight_dict.update({f'{k}_{i}': v for k, v in list(self.weight_dict.items()) if '_' not in k})
        empty_weight = torch.ones(self.num_classes)
        empty_weight[0] = self.eos_coef
        self.register_buffer('empty_weight', empty_weight)

    @staticmethod
    def _src_idx(indices):
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def loss_class(self, logits, targets, indices):
        idx = self._src_idx(indices)
        target_classes = torch.zeros(logits.shape[:2], dtype=torch.long, device=logits.device)
        target_classes[idx] = torch.cat([t['labels'][j] for t, (_, j) in zip(targets, indices)])
        return F.cross_entropy(logits.transpose(1, 2), target_classes, weight=self.empty_weight)

    @torch.no_grad()
    def loss_cardinality(self, logits, targets):
        """Error on the number of predicted nodes per query (logging only, no gradient)."""
        card_pred = (logits.argmax(-1) != 0).sum(1).float()
        card_tgt = torch.as_tensor([len(t['labels']) for t in targets], dtype=torch.float, device=logits.device)
        return F.l1_loss(card_pred, card_tgt, reduction='sum') / (logits.shape[0] * logits.shape[1])

    def loss_boxes(self, pred_boxes, targets, indices, num_boxes):
        idx = self._src_idx(indices)
        src = pred_boxes[idx]
        tgt = torch.cat([t['boxes'][j] for t, (_, j) in zip(targets, indices)], dim=0)
        l1 = F.l1_loss(src, tgt, reduction='none').sum() / num_boxes
        giou = (1 - torch.diag(generalized_box_iou(box_cxcywh_to_xyxy(src), box_cxcywh_to_xyxy(tgt)))).sum() / num_boxes
        return l1, giou

    def loss_edges(self, object_token, relation_token, targets, indices):
        features, labels = [], []
        for b, (t, (src, tgt)) in enumerate(zip(targets, indices)):
            n = len(src)
            if n < 2:
                continue
            device = object_token.device
            # position of each target node in the matched order
            pos = torch.full((len(t['labels']),), -1, dtype=torch.long, device=device)
            pos[tgt.to(device)] = torch.arange(n, device=device)
            all_e = t['edges']
            all_e = all_e[(pos[all_e[:, 0]] >= 0) & (pos[all_e[:, 1]] >= 0)]
            e = all_e
            if len(e) > self.fg_edge:
                e = e[torch.randperm(len(e), device=device)[:self.fg_edge]]
            u, v, cls = pos[e[:, 0]], pos[e[:, 1]], e[:, 2]
            pos_pairs = torch.cat((torch.stack((u, v), 1), torch.stack((v, u), 1)))
            pos_labels = torch.cat((cls, cls))

            adj = ~torch.eye(n, dtype=torch.bool, device=device)
            adj[pos[all_e[:, 0]], pos[all_e[:, 1]]] = False
            adj[pos[all_e[:, 1]], pos[all_e[:, 0]]] = False
            neg_pairs = adj.nonzero()
            if len(neg_pairs) > self.bg_edge:
                neg_pairs = neg_pairs[torch.randperm(len(neg_pairs), device=device)[:self.bg_edge]]

            pairs = torch.cat((pos_pairs, neg_pairs))
            emb = object_token[b, src.to(device)]
            features.append(torch.cat((emb[pairs[:, 0]], emb[pairs[:, 1]],
                                       relation_token[b].expand(len(pairs), -1)), 1))
            labels.append(torch.cat((pos_labels, torch.zeros(len(neg_pairs), dtype=torch.long, device=device))))

        if not features:
            # keep the relation head in the autograd graph (required by DDP)
            dummy = torch.cat((object_token[0, :1], object_token[0, :1], relation_token[:1]), 1)
            return self.relation_embed(dummy).sum() * 0.0
        logits = self.relation_embed(torch.cat(features))
        return F.cross_entropy(logits.float(), torch.cat(labels))

    def get_loss(self, obj_tkn, rel_tkn, outputs, targets, indices, num_boxes):
        logits = outputs['pred_logits'].float()
        boxes = outputs['pred_boxes'].float()
        losses = {'class': self.loss_class(logits, targets, indices),
                  'cards': self.loss_cardinality(logits, targets)}
        losses['nodes'], losses['boxes'] = self.loss_boxes(boxes, targets, indices, num_boxes)
        losses['edges'] = self.loss_edges(obj_tkn, rel_tkn, targets, indices)
        return losses

    def forward(self, h, outputs, targets):
        """
        Args:
            h: (object tokens, relation token) returned by the model; with auxiliary losses during
               training they are stacked over the decoder layers.
            outputs: model outputs ("pred_logits", "pred_boxes", optional "aux_outputs").
            targets: list of target dicts (see ``pid2graph.dataset.PIDPatchDataset``).
        """
        num_boxes = sum(len(t['labels']) for t in targets)
        num_boxes = torch.as_tensor([num_boxes], dtype=torch.float, device=outputs['pred_logits'].device)
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()

        object_token, relation_token = h
        # in eval mode the model only returns the tokens of the last decoder layer
        aux = 'aux_outputs' in outputs and object_token.dim() == 4
        final_obj, final_rel = (object_token[-1], relation_token[-1]) if aux else (object_token, relation_token)

        indices = self.matcher(outputs, targets)
        losses = self.get_loss(final_obj, final_rel, outputs, targets, indices, num_boxes)
        if aux:
            for i, aux_out in enumerate(outputs['aux_outputs']):
                aux_indices = self.matcher(aux_out, targets)
                l_dict = self.get_loss(object_token[i], relation_token[i], aux_out, targets, aux_indices, num_boxes)
                losses.update({f'{k}_{i}': v for k, v in l_dict.items()})
        losses['total'] = sum(losses[k] * self.weight_dict[k] for k in losses if k in self.weight_dict)
        return losses
