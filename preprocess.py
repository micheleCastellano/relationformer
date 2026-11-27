"""Preprocessing of PID2Graph "Complete" plans into training/evaluation patches.

Pipeline (Section III-A of Stuermer et al., arXiv:2411.13929):
  1. every plan is resized to TARGET_W x TARGET_H (default 7000x4500);
  2. it is split into PATCH x PATCH patches (default 1500) overlapping by at least 50%;
  3. the graph of each patch gets border nodes where lines leave the patch;
  4. each patch is resized to the network input size (default 512) and stored with its graph.

The split is done per plan (never per patch), so patches of a test plan never reach training.

Output layout (``--out``)::

    images/<subset>/<plan>/<patch>.png
    train.json / val.json / test.json   {"meta", "samples": [...patches], "plans": [...full plans]}

Example::

    python preprocess.py --data-root C:/data/PID2Graph/Complete --out ./data/pid2graph_patches
"""
import argparse
import json
import os
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from PIL import Image

from pid2graph.constants import EDGE_CLASSES, NODE_CLASSES, SUBSETS
from pid2graph.graphml import read_graphml
from pid2graph.patching import extract_patch, grid_positions, set_point_boxes

Image.MAX_IMAGE_PIXELS = None


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-root', required=True, help='PID2Graph/Complete directory')
    p.add_argument('--out', required=True, help='output directory')
    p.add_argument('--subsets', nargs='+', default=SUBSETS)
    p.add_argument('--test-only', nargs='*', default=['PID2Graph OPEN100'],
                   help='subsets used only for testing (real-world plans, as in the paper)')
    p.add_argument('--test-frac', type=float, default=0.1, help='fraction of plans of the other subsets kept for test')
    p.add_argument('--val-frac', type=float, default=0.05, help='fraction of the remaining plans used for validation')
    p.add_argument('--target-size', type=int, nargs=2, default=[7000, 4500], metavar=('W', 'H'))
    p.add_argument('--patch-size', type=int, default=1500)
    p.add_argument('--overlap', type=float, default=0.5, help='minimum overlap between neighbouring patches')
    p.add_argument('--out-size', type=int, default=512, help='stored patch resolution (network input)')
    p.add_argument('--point-box', type=float, default=14.0,
                   help='uniform box size (plan pixels) of connector/crossing/border nodes')
    p.add_argument('--min-visible', type=float, default=0.1,
                   help='minimum visible fraction of a symbol box to keep it in a patch (<= 0.25)')
    p.add_argument('--keep-empty', action='store_true', help='also keep train/val patches without nodes')
    p.add_argument('--max-plans', type=int, default=0, help='debug: limit the number of plans per subset')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) // 2))
    return p.parse_args()


def find_image(stem):
    for ext in ('.png', '.jpg', '.jpeg', '.PNG', '.JPG'):
        if os.path.exists(stem + ext):
            return stem + ext
    raise FileNotFoundError(stem)


def split_plans(args):
    rng = random.Random(args.seed)
    assignment = {}
    for subset in args.subsets:
        folder = os.path.join(args.data_root, subset)
        plans = sorted((f[:-8] for f in os.listdir(folder) if f.endswith('.graphml')), key=lambda s: (len(s), s))
        if args.max_plans:
            plans = plans[:args.max_plans]
        if subset in args.test_only:
            assignment.update({(subset, p): 'test' for p in plans})
            continue
        plans = plans[:]
        rng.shuffle(plans)
        n_test = int(round(args.test_frac * len(plans)))
        n_val = int(round(args.val_frac * (len(plans) - n_test)))
        for k, p in enumerate(plans):
            assignment[(subset, p)] = 'test' if k < n_test else ('val' if k < n_test + n_val else 'train')
    return assignment


def process_plan(subset, plan, split, args):
    stem = os.path.join(args.data_root, subset, plan)
    boxes, labels, edges = read_graphml(stem + '.graphml')
    image = Image.open(find_image(stem)).convert('RGB')
    tw, th = args.target_size
    sx, sy = tw / image.width, th / image.height
    boxes = boxes * np.array([sx, sy, sx, sy])
    boxes = set_point_boxes(boxes, labels, args.point_box)

    slug = subset.replace(' ', '_')
    rel_dir = os.path.join('images', slug, plan)
    os.makedirs(os.path.join(args.out, rel_dir), exist_ok=True)

    P, scale = args.patch_size, args.out_size / args.patch_size
    samples = []
    for y0 in grid_positions(th, P, args.overlap):
        for x0 in grid_positions(tw, P, args.overlap):
            pb, pl, pe = extract_patch(boxes, labels, edges, x0, y0, P, args.min_visible, args.point_box)
            if len(pl) == 0 and split != 'test' and not args.keep_empty:
                continue
            name = f'{len(samples)}.png'
            crop = (x0 / sx, y0 / sy, (x0 + P) / sx, (y0 + P) / sy)
            image.resize((args.out_size, args.out_size), Image.Resampling.LANCZOS, box=crop).save(
                os.path.join(args.out, rel_dir, name))
            samples.append({
                'file': os.path.join(rel_dir, name).replace('\\', '/'),
                'subset': subset, 'plan': plan, 'offset': [x0, y0],
                'boxes': np.round(pb * scale, 2).tolist(), 'labels': pl.tolist(), 'edges': pe.tolist(),
            })
    plan_gt = {'subset': subset, 'plan': plan, 'size': [tw, th], 'boxes': np.round(boxes, 2).tolist(),
               'labels': labels.tolist(), 'edges': edges.tolist()}
    return split, samples, plan_gt


def main():
    args = parse_args()
    assert args.min_visible <= 0.25, 'symbols with their center inside a patch must always be kept'
    os.makedirs(args.out, exist_ok=True)
    assignment = split_plans(args)
    meta = {'node_classes': NODE_CLASSES, 'edge_classes': EDGE_CLASSES, 'patch_size': args.patch_size,
            'out_size': args.out_size, 'target_size': args.target_size, 'overlap': args.overlap,
            'point_box': args.point_box, 'min_visible': args.min_visible, 'seed': args.seed}
    results = defaultdict(lambda: {'samples': [], 'plans': []})

    t = time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(process_plan, s, p, split, args) for (s, p), split in assignment.items()]
        for k, fut in enumerate(as_completed(futures), 1):
            split, samples, plan_gt = fut.result()
            results[split]['samples'].extend(samples)
            results[split]['plans'].append(plan_gt)
            if k % 50 == 0 or k == len(futures):
                print(f'{k}/{len(futures)} plans processed ({time.time() - t:.0f}s)', flush=True)

    for split in ('train', 'val', 'test'):
        data = results[split]
        data['samples'].sort(key=lambda s: (s['subset'], len(s['plan']), s['plan'], s['file']))
        data['plans'].sort(key=lambda p: (p['subset'], len(p['plan']), p['plan']))
        with open(os.path.join(args.out, f'{split}.json'), 'w') as f:
            json.dump({'meta': {**meta, 'split': split}, **data}, f)

        n_nodes = [len(s['labels']) for s in data['samples']]
        labels = Counter(NODE_CLASSES[l - 1] for s in data['samples'] for l in s['labels'])
        edge_lab = Counter(EDGE_CLASSES[e[2] - 1] for s in data['samples'] for e in s['edges'])
        per_subset = Counter(p['subset'] for p in data['plans'])
        print(f'\n[{split}] plans: {dict(per_subset)} | patches: {len(n_nodes)}')
        if n_nodes:
            print(f'  nodes/patch: mean {np.mean(n_nodes):.1f}, max {max(n_nodes)} | '
                  f'edges/patch: mean {np.mean([len(s["edges"]) for s in data["samples"]]):.1f}')
            print(f'  node labels: {dict(labels.most_common())}')
            print(f'  edge labels: {dict(edge_lab)}')


if __name__ == '__main__':
    main()
