from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from pid2graph.constants import CONNECTOR_ID, NODE_LABEL_TO_ID
from pid2graph.dataset import PIDAugment

VALVE = NODE_LABEL_TO_ID['valve']


def make_cfg(**kw):
    cfg = dict(FLIP_PROB=0.5, ROT90=True, MAX_ANGLE=0.0, SCALE=[1.0, 1.0], BRIGHTNESS=0.0, CONTRAST=0.0,
               BLUR_PROB=0.0, BLUR_RADIUS=[0.5, 1.0])
    cfg.update(kw)
    return SimpleNamespace(**cfg)


def dark_bbox(image):
    ys, xs = np.nonzero(np.asarray(image)[..., 0] < 128)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=float)


class _RandomDraws(torch.utils.data.Dataset):
    def __init__(self):
        self.augment = PIDAugment(make_cfg(), seed=0)

    def __len__(self):
        return 4

    def __getitem__(self, idx):
        return float(self.augment.rng.random())


def test_dataloader_workers_draw_different_augmentations():
    draws = list(torch.utils.data.DataLoader(_RandomDraws(), batch_size=None, num_workers=2))
    assert len(set(draws)) == len(draws)


@pytest.mark.parametrize('seed', range(8))
def test_flips_and_rot90_move_boxes_with_the_image(seed):
    arr = np.full((64, 64, 3), 255, dtype=np.uint8)
    arr[10:20, 5:30] = 0
    box = np.array([[5, 10, 30, 20]], dtype=float)
    image, boxes = PIDAugment(make_cfg(), seed=seed)(Image.fromarray(arr), box, np.array([VALVE]))
    np.testing.assert_allclose(boxes[0], dark_bbox(image))


@pytest.mark.parametrize('seed', range(4))
def test_small_rotation_and_scale_keep_symbols_inside_their_box(seed):
    arr = np.full((128, 128, 3), 255, dtype=np.uint8)
    arr[30:50, 40:90] = 0
    box = np.array([[40, 30, 90, 50], [60, 60, 74, 74]], dtype=float)
    aug = PIDAugment(make_cfg(FLIP_PROB=0.0, ROT90=False, MAX_ANGLE=5.0, SCALE=[0.8, 0.9]), seed=seed)
    image, boxes = aug(Image.fromarray(arr), box, np.array([VALVE, CONNECTOR_ID]))
    dark = dark_bbox(image)
    assert (dark[:2] >= boxes[0, :2] - 1.5).all() and (dark[2:] <= boxes[0, 2:] + 1.5).all()
    np.testing.assert_allclose(boxes[1, 2:] - boxes[1, :2], [14, 14])  # point nodes keep their size
