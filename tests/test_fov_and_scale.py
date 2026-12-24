"""Unit tests for RGB-only circular FOV estimation and random scale augmentation."""

from __future__ import annotations

import numpy as np
import pytest

from udgw.config import ConfigError, RunConfig, ScaleAugConfig
from udgw.data import PatchCoord, PatchDataset, _scale_sample_window
from udgw.fov import estimate_fov, fit_circle_interior, resolve_fov


def _synthetic_disc(h=600, w=900, cx=450.0, cy=300.0, r=330.0, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    disc = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    img[disc] = rng.integers(95, 135, size=(int(disc.sum()), 3), dtype=np.uint8)
    img[~disc] = rng.integers(0, 3, size=(int((~disc).sum()), 3), dtype=np.uint8)
    return img


def test_fit_circle_interior_handles_frame_cropping():
    # r=330 > h/2=300 -> circle cropped at top and bottom like HRF
    rgb = _synthetic_disc(h=600, w=900, cx=448.0, cy=301.0, r=330.0)
    cx, cy, r = fit_circle_interior(rgb)
    assert abs(cx - 448.0) < 4.0
    assert abs(cy - 301.0) < 8.0
    assert abs(r - 330.0) < 5.0


def test_estimate_fov_iou_and_fallback():
    rgb = _synthetic_disc(h=600, w=900, cx=450.0, cy=300.0, r=280.0)
    yy, xx = np.mgrid[0:600, 0:900]
    true_fov = (xx - 450.0) ** 2 + (yy - 300.0) ** 2 <= 280.0 ** 2
    est = estimate_fov(rgb)
    iou = (est & true_fov).sum() / (est | true_fov).sum()
    assert iou > 0.97
    assert not est[0, 0] and not est[-1, -1]

    bright = np.full((64, 64, 3), 120, dtype=np.uint8)
    assert estimate_fov(bright).all()

    official = np.zeros((600, 900), dtype=bool)
    official[10:20, 10:20] = True
    assert np.array_equal(resolve_fov(rgb, official), official)


def test_scale_window_identity_and_width():
    rng = np.random.default_rng(0)
    img = rng.random((1, 120, 120)).astype(np.float32)
    mask = np.zeros((120, 120), np.uint8)
    mask[:, 60:64] = 1  # 4 px wide vertical bar
    y, x, p = 30, 35, 32
    out_i, out_m = _scale_sample_window(img, mask, y + 0.5 * (p - 1), x + 0.5 * (p - 1), 1.0, p)
    assert np.allclose(out_i, img[:, y:y + p, x:x + p], atol=1e-5)
    assert np.array_equal(out_m, mask[y:y + p, x:x + p])

    _, m2 = _scale_sample_window(img, mask, 60.0, 61.5, 2.0, p)
    assert 7 <= int(m2[16].sum()) <= 9
    _, m05 = _scale_sample_window(img, mask, 60.0, 61.5, 0.5, p)
    assert int(m05[16].sum()) <= 3


def test_patch_dataset_scale_aug_deterministic_and_default_hash_neutral():
    rng = np.random.default_rng(1)
    images = rng.random((2, 1, 160, 160)).astype(np.float32)
    masks = (rng.random((2, 160, 160)) > 0.95).astype(np.uint8)
    coords = [PatchCoord(0, 20, 30), PatchCoord(1, 50, 40), PatchCoord(0, 60, 70)]
    sa = ScaleAugConfig(mode="uniform", scale_min=0.3, scale_max=1.6)
    a = PatchDataset(images, masks, coords, 32, augment=True, seed=7, epoch=3, scale_aug=sa)
    b = PatchDataset(images, masks, coords, 32, augment=True, seed=7, epoch=3, scale_aug=sa)
    base = PatchDataset(images, masks, coords, 32, augment=True, seed=7, epoch=3)
    for i in range(len(coords)):
        xa, ya = a[i]
        xb, yb = b[i]
        assert np.array_equal(xa.numpy(), xb.numpy())
        assert np.array_equal(ya.numpy(), yb.numpy())
        assert set(np.unique(ya.numpy())).issubset({0.0, 1.0})

    cfg = RunConfig(name="t")
    assert "scale_aug" not in cfg.to_dict()
    assert cfg.config_hash() == RunConfig(name="t", scale_aug=ScaleAugConfig()).config_hash()
    with pytest.raises(ConfigError):
        RunConfig.from_dict({"name": "t", "scale_aug": {"mode": "uniform", "scale_min": 0.0, "scale_max": 1.0}}).validate()
