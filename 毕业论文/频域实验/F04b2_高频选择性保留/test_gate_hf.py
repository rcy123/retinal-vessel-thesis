"""Synthetic checks for the F04b2 gates, with a direct sampling reference."""
import math
import unittest

import cv2
import numpy as np

from gate_hf import maps


def direct_support(m):
    """NumPy reflect padding and bilinear indexing, independent of filter2D."""
    pad = np.pad(m.astype(np.float64), 5, mode='reflect')
    yy, xx = np.indices(m.shape) + 5
    rays = []
    for j in range(16):
        theta = math.pi * j / 8
        ray = np.zeros_like(m, dtype=np.float64)
        for k in (2, 3, 4):
            x, y = xx + k * math.cos(theta), yy + k * math.sin(theta)
            ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
            tx, ty = x - ix, y - iy
            ray += ((1 - ty) * ((1 - tx) * pad[iy, ix] + tx * pad[iy, ix + 1])
                    + ty * ((1 - tx) * pad[iy + 1, ix] + tx * pad[iy + 1, ix + 1])) / 3
        rays.append(ray)
    return np.minimum(rays[:8], rays[8:]).max(axis=0), np.mean(rays, axis=0)


class GateTests(unittest.TestCase):
    def test_bilinear_support_and_scores(self):
        rng = np.random.default_rng(17)
        a, b = rng.random((2, 23, 31), dtype=np.float32)
        fov = (rng.random(a.shape) > .55)
        scores, weights, audit = maps(a, b, fov)
        self.assertEqual(set(scores), {'M', 'B', 'highB', 'line', 'radial', 'uniform', 'spatial'})
        self.assertEqual(set(weights), {'line', 'radial'})
        for p in (*scores.values(), *weights.values()):
            self.assertEqual(p.dtype, np.float32)
            self.assertTrue(np.all((p >= 0) & (p <= 1)))
        self.assertTrue(all(math.isfinite(v) for v in audit.values()))
        m, d = (a + b) * .5, (a - b) * .5
        low = cv2.GaussianBlur(d, (0, 0), 2., borderType=cv2.BORDER_REFLECT_101)
        h = np.clip(m - (d - low), 0., 1.)
        np.testing.assert_array_equal(scores['M'], m)
        np.testing.assert_array_equal(scores['B'], b)
        np.testing.assert_array_equal(scores['highB'], h)
        w, u = direct_support(m)
        for name, expected in [('line', w), ('radial', u)]:
            np.testing.assert_allclose(weights[name], expected, rtol=0, atol=3e-7)
            np.testing.assert_allclose(scores[name], m + expected * (h-m), rtol=0, atol=3e-7)
        np.testing.assert_allclose(scores['spatial'], m + w * (b-m), rtol=0, atol=3e-7)
        r = np.abs((h-m)[fov]).astype(np.float64)
        c = np.average(w[fov], weights=r)
        self.assertAlmostEqual(audit['c'], c, delta=3e-7)
        np.testing.assert_allclose(scores['uniform'], m + c*(h-m), rtol=0, atol=3e-7)
        for name in ('highB', 'line', 'uniform', 'radial', 'spatial'):
            l1 = np.abs(scores[name][fov]-m[fov]).sum(dtype=np.float64)
            self.assertAlmostEqual(audit[name+'_l1'], l1, places=12)
        self.assertLess(abs(audit['line_l1']-audit['uniform_l1']), fov.sum()*2e-7)

    def test_center_exclusion_two_sides_and_zero_residual(self):
        m = np.zeros((13, 13), np.float32)
        fov = np.zeros_like(m, bool)
        fov[6, 6] = True
        m[6, 6] = 1
        scores, weights, audit = maps(m, m, fov)
        for p in scores.values():
            np.testing.assert_array_equal(p, m)
        self.assertEqual(set(audit.values()), {0.})
        for v in weights.values():
            self.assertAlmostEqual(v[6, 6], 0)
        m[6, 8:11] = 1
        _, one_side, _ = maps(m, m, fov)
        self.assertAlmostEqual(one_side['line'][6, 6], 0)
        self.assertGreater(one_side['radial'][6, 6], 0)
        m[6, 2:5] = 1
        _, both_sides, _ = maps(m, m, fov)
        self.assertAlmostEqual(both_sides['line'][6, 6], 1)
        self.assertLess(both_sides['radial'][6, 6], 1)

    def test_invalid(self):
        x = np.ones((3, 4), dtype=np.float32)
        for a, b, fov in ((x, x.T, x), (x, x, x*0), (x, x*np.nan, x), (x*2, x, x)):
            with self.assertRaises(ValueError):
                maps(a, b, fov)


if __name__ == '__main__':
    unittest.main()
