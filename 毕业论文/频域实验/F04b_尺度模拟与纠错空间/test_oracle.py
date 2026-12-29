"""Small synthetic checks, runnable with python -B test_oracle.py."""

from itertools import product
import unittest

import cv2
import numpy as np

from oracle import oracle_bounds


def exhaustive_f1(scores, gt, fov):
    """Enumerate the attainable binary masks on a tiny field."""
    y = gt[fov]
    alternatives = np.stack([p[fov] >= 0.5 for p in scores], axis=1)
    best = 0.0
    for choice in product(*(set(row) for row in alternatives)):
        pred = np.array(choice)
        denom = int(y.sum() + pred.sum())
        if denom:
            best = max(best, 2 * int((pred & y).sum()) / denom)
    return best


class OracleTests(unittest.TestCase):
    def test_corners_and_disagreement(self):
        # Only excluded pixels carry strong positive residuals in this image.
        a = np.array([[0.48, 0.52, 1.0], [0.5, 0.4, 1.0]], dtype=np.float32)
        b = np.array([[0.48, 0.52, 0.0], [0.4, 0.5, 0.0]], dtype=np.float32)
        gt = np.array([[1, 0, 1], [1, 1, 0]], dtype=bool)
        fov = np.array([[1, 1, 0], [1, 1, 0]], dtype=bool)
        m, d = (a + b) / 2, (a - b) / 2
        low = cv2.GaussianBlur(d, (0, 0), 2.0, borderType=cv2.BORDER_REFLECT_101)
        high = d - low
        corners = [m.astype(float) + i * low - j * high
                   for i, j in product((-1, 1), repeat=2)]
        expected_space = exhaustive_f1([a, b], gt, fov)
        expected_band = exhaustive_f1(corners, gt, fov)
        result = oracle_bounds(a, b, gt, fov)
        self.assertEqual(result, dict(
            f1_space=expected_space, f1_band=expected_band,
            f1_gain=expected_band - expected_space,
            both_wrong=2, extra_fn=1, extra_fp=1, extra_total=2,
            disagree=2, a_correct=1, b_correct=1, fov_pixels=4,
        ))
        self.assertEqual(oracle_bounds(b, a, gt, fov), result)

    def test_threshold_is_positive_and_zero_denominator(self):
        x = np.full((2, 2), 0.5, dtype=np.float32)
        fov = np.ones_like(x, dtype=bool)
        gt = np.eye(2, dtype=bool)
        same = oracle_bounds(x, x, gt, fov)
        self.assertEqual(same["f1_space"], 2 / 3)
        self.assertEqual(same["extra_total"], 0)
        empty = oracle_bounds(x * 0, x * 0, ~fov, fov)
        self.assertEqual(empty["f1_band"], 0.0)
        tied = oracle_bounds(x, x * 0, ~fov, fov)
        self.assertEqual((tied["disagree"], tied["a_correct"], tied["b_correct"]), (4, 0, 4))

    def test_invalid_data(self):
        x = np.ones((2, 2), dtype=np.float32)
        mask = x.astype(bool)
        for a, fov in ((x[:1], mask), (x, ~mask), (x * np.nan, mask), (x * 2, mask)):
            with self.assertRaises(ValueError):
                oracle_bounds(a, x, mask, fov)


if __name__ == "__main__":
    unittest.main()
