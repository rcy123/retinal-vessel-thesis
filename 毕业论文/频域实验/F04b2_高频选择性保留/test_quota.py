import unittest

import numpy as np

from quota import quota


class QuotaTests(unittest.TestCase):
    def test_directions_and_two_readers(self):
        # Three additions, five removals and two unchanged positions.
        base = np.array([[0, 0, 0, 1, 1], [1, 1, 1, 1, 0]], dtype=bool)
        high = np.array([[1, 1, 1, 0, 0], [0, 0, 0, 1, 0]], dtype=bool)
        gt = np.array([[1, 0, 0, 1, 0], [1, 0, 1, 0, 1]], dtype=bool)
        w = np.array([[.8, .3, .4, .7, .1], [.9, .2, .6, 0, 1]], dtype=np.float32)
        m = np.array([[.4, .3, .2, .7, .6], [.5, .8, .9, 1, 0]], dtype=np.float32)
        row, second = quota(base, high, w, 1-w, m, (gt, ~gt))
        self.assertEqual((row['reader'], second['reader']), (1, 2))
        self.assertEqual((row['add_n'], row['drop_n'], row['budget']), (3, 5, 3))
        self.assertEqual((row['add_line_correct'], row['drop_line_correct']), (1, 2))
        self.assertEqual((row['line_correct'], row['radial_correct'], row['center_correct']), (3, 0, 2))
        self.assertAlmostEqual(row['random_correct'], 1/3 + 4/5)
        self.assertEqual((row['line_vs_center'], row['line_vs_radial']), (1, 3))
        self.assertAlmostEqual(row['accuracy_gain'], (3-1/3-4/5)/3)
        self.assertEqual(second['line_correct'], 0)
        self.assertAlmostEqual(row['accuracy_gain'] + second['accuracy_gain'], 0.)

    def test_row_order_ties(self):
        base = np.array([[1, 0, 1], [0, 1, 0]], dtype=bool)
        gt = np.array([[0, 1, 1], [0, 1, 0]], dtype=bool)
        tied = np.ones_like(gt, dtype=np.float32)
        row, = quota(base, ~base, tied, tied, tied, (gt,))
        self.assertEqual((row['budget'], row['line_correct']), (2, 2))
        self.assertAlmostEqual(row['random_correct'], 2/3)

    def test_empty_and_singleton(self):
        base = np.zeros((1, 3), dtype=bool)
        s = np.zeros_like(base, dtype=np.float32)
        for high in (base, np.array([[1, 0, 0]], dtype=bool)):
            row, = quota(base, high, s, s, s, (high,))
            self.assertEqual((row['budget'], row['random_correct'], row['accuracy_gain']), (0, 0., 0.))
            self.assertEqual(row['drop_n'], 0)


if __name__ == '__main__':
    unittest.main()
