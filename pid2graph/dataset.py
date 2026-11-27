"""PyTorch dataset over the patches written by ``preprocess.py``."""
import json
import math
import os
from collections import defaultdict

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import Dataset

from .constants import POINT_IDS

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class PIDPatchDataset(Dataset):
    """Each item is ``(image [3,S,S] normalized, target)`` with target keys:

    boxes [N,4] (cx, cy, w, h) normalized to [0,1]; labels [N] in 1..num_classes;
    edges [E,3] (i, j, edge_cls) undirected with i < j, edge_cls in 1..num_edge_classes; index.
    """

    def __init__(self, root, split, augment=None, max_nodes=None, subsets=None):
        with open(os.path.join(root, f'{split}.json')) as f:
            data = json.load(f)
        self.root = root
        self.meta = data['meta']
        self.samples = data['samples']
        self.plans = data['plans']
        if subsets:
            self.samples = [s for s in self.samples if s['subset'] in subsets]
            self.plans = [p for p in self.plans if p['subset'] in subsets]
        self.augment = augment
        self.max_nodes = max_nodes

    def __len__(self):
        return len(self.samples)

    def plan_index(self):
        """{(subset, plan): [sample indices]} used to stitch patch predictions."""
        index = defaultdict(list)
        for k, s in enumerate(self.samples):
            index[(s['subset'], s['plan'])].append(k)
        return index

    def __getitem__(self, idx):
        s = self.samples[idx]
        image = Image.open(os.path.join(self.root, s['file'])).convert('RGB')
        boxes = np.asarray(s['boxes'], dtype=np.float64).reshape(-1, 4)
        labels = np.asarray(s['labels'], dtype=np.int64)
        edges = np.asarray(s['edges'], dtype=np.int64).reshape(-1, 3)

        if self.max_nodes is not None and len(labels) > self.max_nodes:
            keep = np.sort(np.random.permutation(len(labels))[:self.max_nodes])
            boxes, labels, edges = subset_graph(boxes, labels, edges, keep)

        if self.augment is not None:
            image, boxes = self.augment(image, boxes, labels)

        w, h = image.size
        img = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1)
        img = (img - IMAGENET_MEAN) / IMAGENET_STD

        cxcywh = np.stack(((boxes[:, 0] + boxes[:, 2]) / 2 / w, (boxes[:, 1] + boxes[:, 3]) / 2 / h,
                           (boxes[:, 2] - boxes[:, 0]) / w, (boxes[:, 3] - boxes[:, 1]) / h), 1)
        target = {
            'boxes': torch.as_tensor(cxcywh, dtype=torch.float32).reshape(-1, 4),
            'labels': torch.as_tensor(labels, dtype=torch.long),
            'edges': torch.as_tensor(edges, dtype=torch.long).reshape(-1, 3),
            'index': idx,
        }
        return img, target


def subset_graph(boxes, labels, edges, keep):
    remap = -np.ones(len(labels), dtype=np.int64)
    remap[keep] = np.arange(len(keep))
    e = edges[(remap[edges[:, 0]] >= 0) & (remap[edges[:, 1]] >= 0)]
    e = np.stack((remap[e[:, 0]], remap[e[:, 1]], e[:, 2]), 1) if len(e) else e
    return boxes[keep], labels[keep], e.reshape(-1, 3)


def collate(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)


class PIDAugment:
    """Online augmentation of square patches (flips, 90 deg rotations, small rotations, down-scaling,
    brightness/contrast, blur). Symbol boxes become the enclosing box of the transformed box;
    point nodes keep their size and move with their center."""

    def __init__(self, cfg, seed=None):
        self.flip_prob = cfg.FLIP_PROB
        self.rot90 = cfg.ROT90
        self.max_angle = cfg.MAX_ANGLE
        self.scale = cfg.SCALE
        self.brightness = cfg.BRIGHTNESS
        self.contrast = cfg.CONTRAST
        self.blur_prob = cfg.BLUR_PROB
        self.blur_radius = cfg.BLUR_RADIUS
        self.seed = seed
        self._rng, self._rng_owner = None, None

    @property
    def rng(self):
        # one generator per DataLoader worker: copies of a single generator would repeat the same augmentations
        info = torch.utils.data.get_worker_info()
        owner = (os.getpid(), info.id if info else None)
        if self._rng_owner != owner:
            self._rng = np.random.default_rng(torch.initial_seed() % 2 ** 32 if info else self.seed)
            self._rng_owner = owner
        return self._rng

    def __call__(self, image, boxes, labels):
        rng = self.rng
        size = image.width
        assert image.width == image.height, 'patches are expected to be square'
        is_point = np.isin(labels, POINT_IDS)
        boxes = boxes.copy()

        if rng.random() < self.flip_prob:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            boxes[:, [0, 2]] = size - boxes[:, [2, 0]]
        if rng.random() < self.flip_prob:
            image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            boxes[:, [1, 3]] = size - boxes[:, [3, 1]]
        if self.rot90:
            for _ in range(int(rng.integers(4))):  # 90 deg counter-clockwise: (x, y) -> (y, S - x)
                image = image.transpose(Image.Transpose.ROTATE_90)
                boxes = np.stack((boxes[:, 1], size - boxes[:, 2], boxes[:, 3], size - boxes[:, 0]), 1)

        angle = rng.uniform(-self.max_angle, self.max_angle) if self.max_angle > 0 else 0.0
        scale = rng.uniform(*self.scale)
        if angle != 0.0 or scale != 1.0:
            image, boxes = self._affine(image, boxes, is_point, angle, scale)

        if self.brightness > 0:
            image = ImageEnhance.Brightness(image).enhance(rng.uniform(1 - self.brightness, 1 + self.brightness))
        if self.contrast > 0:
            image = ImageEnhance.Contrast(image).enhance(rng.uniform(1 - self.contrast, 1 + self.contrast))
        if rng.random() < self.blur_prob:
            image = image.filter(ImageFilter.GaussianBlur(rng.uniform(*self.blur_radius)))
        return image, boxes

    @staticmethod
    def _affine(image, boxes, is_point, angle, scale):
        size = image.width
        c = size / 2
        t = math.radians(angle)
        # forward map (image coords, y down): p' = c + scale * R(t) (p - c)
        A = scale * np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])
        Ainv = np.linalg.inv(A)
        off = np.array([c, c]) - Ainv @ np.array([c, c])
        fill = tuple(int(v) for v in np.median(np.asarray(image).reshape(-1, 3), 0))
        image = image.transform((size, size), Image.Transform.AFFINE,
                                data=(Ainv[0, 0], Ainv[0, 1], off[0], Ainv[1, 0], Ainv[1, 1], off[1]),
                                resample=Image.Resampling.BILINEAR, fillcolor=fill)

        def fwd(pts):
            return (pts - c) @ A.T + c

        corners = np.stack((boxes[:, [0, 1]], boxes[:, [2, 1]], boxes[:, [0, 3]], boxes[:, [2, 3]]), 1)
        tc = fwd(corners.reshape(-1, 2)).reshape(-1, 4, 2)
        new = np.concatenate((tc.min(1), tc.max(1)), 1)
        if is_point.any():
            half = (boxes[is_point, 2:] - boxes[is_point, :2]) / 2
            ctr = np.clip(fwd((boxes[is_point, :2] + boxes[is_point, 2:]) / 2), half, size - half)
            new[is_point] = np.concatenate((ctr - half, ctr + half), 1)
        new = np.clip(new, 0, size)
        degenerate = (new[:, 2] - new[:, 0] < 1) | (new[:, 3] - new[:, 1] < 1)
        new[degenerate] = boxes[degenerate]
        return image, new
