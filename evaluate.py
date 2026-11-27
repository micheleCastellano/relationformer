"""Evaluation on patches and on stitched full plans (Table III of the paper).

    python evaluate.py --checkpoint trained_weights/runs/run1/best.pt --split test --out results/run1

The configuration stored in the checkpoint is used unless ``--config`` is given. Results are printed
per subset and written to ``<out>/metrics.json``; ``--save-graphs`` also writes the stitched graphs
as GraphML files.
"""
import argparse
import json
import os

import torch
from torch.utils.data import DataLoader, Subset

from engine import build_model_and_criterion, evaluate_patches, evaluate_stitched, predict
from pid2graph.dataset import PIDPatchDataset, collate
from pid2graph.graphml import write_graphml
from util.config import _wrap, load_config


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--config', default=None, help='override the configuration stored in the checkpoint')
    p.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    p.add_argument('--data-root', default=None)
    p.add_argument('--subsets', nargs='*', default=None, help='evaluate only these subsets')
    p.add_argument('-b', '--batch-size', type=int, default=4)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--out', default=None, help='output directory for metrics.json and graphs')
    p.add_argument('--save-graphs', action='store_true')
    p.add_argument('--no-stitch', action='store_true')
    p.add_argument('--max-plans', type=int, default=0, help='debug: number of plans per subset')
    p.add_argument('--device', default='cuda')
    return p.parse_args()


def format_table(title, results):
    keys = ['symbol_mAP', 'node_AP', 'edge_mAP']
    lines = [title, f'{"subset":<22}' + ''.join(f'{k:>12}' for k in keys) + f'{"graphs":>8}']
    for name, r in results.items():
        lines.append(f'{name:<22}' + ''.join(f'{100 * r[k]:>12.2f}' for k in keys) + f'{r["n_graphs"]:>8}')
    return '\n'.join(lines)


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    config = load_config(args.config) if args.config else _wrap(ckpt['config'])
    if args.data_root:
        config.DATA.ROOT = args.data_root
    config.MODEL.ENCODER.PRETRAINED = False

    model, _ = build_model_and_criterion(config, device)
    model.load_state_dict(ckpt['model'])

    dataset = PIDPatchDataset(config.DATA.ROOT, args.split, subsets=args.subsets)
    indices = list(range(len(dataset)))
    if args.max_plans:
        plans = {}
        for p in dataset.plans:
            plans.setdefault(p['subset'], []).append(p['plan'])
        chosen = {(s, p) for s, ps in plans.items() for p in ps[:args.max_plans]}
        indices = [i for i, s in enumerate(dataset.samples) if (s['subset'], s['plan']) in chosen]
        dataset.plans = [p for p in dataset.plans if (p['subset'], p['plan']) in chosen]
    loader = DataLoader(Subset(dataset, indices), batch_size=args.batch_size, num_workers=args.workers,
                        collate_fn=collate, pin_memory=device.type == 'cuda')
    print(f'{args.split}: {len(indices)} patches, {len(dataset.plans)} plans')

    preds, _ = predict(model, loader, config, device)
    results = {'patched': {k: v.summarize() for k, v in sorted(evaluate_patches(preds, dataset, config).items())}}
    print(format_table('\nPatched', results['patched']))

    if not args.no_stitch:
        evaluators, graphs = evaluate_stitched(preds, dataset, config, return_graphs=True)
        results['stitched'] = {k: v.summarize() for k, v in sorted(evaluators.items())}
        print(format_table('\nStitched', results['stitched']))
        if args.out and args.save_graphs:
            for (subset, plan), g in graphs.items():
                folder = os.path.join(args.out, 'graphs', subset.replace(' ', '_'))
                os.makedirs(folder, exist_ok=True)
                write_graphml(os.path.join(folder, f'{plan}.graphml'), g['boxes'], g['labels'], g['edges'],
                              node_scores=g['scores'], edge_scores=g['edge_scores'])

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, 'metrics.json'), 'w') as f:
            json.dump(results, f, indent=2)
        print(f'\nMetrics written to {os.path.join(args.out, "metrics.json")}')


if __name__ == '__main__':
    main()
