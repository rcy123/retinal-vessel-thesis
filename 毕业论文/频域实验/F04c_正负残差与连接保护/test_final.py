"""Fast synthetic tests. No checkpoint, annotation, or evaluation image is used."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import infer_final
from edits import Inputs, Pool, Rule, same_area
from solution import segment


class FinalRuleTests(unittest.TestCase):
    def test_identity_swap_cutoff_and_field(self):
        a = np.array([[.25, .75, .5, 1., .125]], np.float32)
        b = np.array([[.75, .125, .5, 1., .75]], np.float32)
        f = np.array([[255, 255, 255, 0, 255]], np.uint8)
        y = segment(a, b, f)
        self.assertEqual(y.dtype, np.bool_)
        np.testing.assert_array_equal(y, [[True, False, True, False, False]])
        np.testing.assert_array_equal(segment(b, a, f), y)
        np.testing.assert_array_equal(segment(a, a, f), (a >= .5) & (f != 0))

    def test_per_view_rounding_then_fp32_mean(self):
        # First pixel would be negative without rounding each input first.
        # Second would be positive if summing with FP16 precision.
        a = np.array([[.4999, .499755859375]], np.float32)
        b = np.full_like(a, .5)
        f = np.ones_like(a, dtype=bool)
        np.testing.assert_array_equal(segment(a, b, f), [[True, False]])
        np.testing.assert_array_equal(segment(a.astype('f2'), b.astype('f2'), f), [[True, False]])

    def test_invalid_scores_and_field(self):
        a = np.ones((2, 2), np.float32)
        for bad in (a[:1], a[..., None], a*1.01, -a, a*np.nan, a*np.inf, a.astype(str)):
            with self.assertRaises(ValueError):
                segment(a, bad, a)
        for bad in (a[:1], a*0, a*2, a*np.nan, a.astype(str)):
            with self.assertRaises(ValueError):
                segment(a, a, bad)
        with self.assertRaises(ValueError):
            segment([], [], [])


def fixture(base, source, weight, mode='fixed'):
    """Isolate routing from filtering by supplying a known change map and support."""
    p = np.array(base, dtype=np.float32)
    x = Inputs(p, p, np.ones_like(p, dtype=bool))
    x.probs['highB'] = np.array(source, dtype=np.float32)
    x.w = np.array(weight, dtype=np.float32)
    return Pool(x, mode=mode)


class InterventionTests(unittest.TestCase):
    def test_signed_rankings_and_fixed_additions(self):
        pool = fixture([[1, 1, 0, 0], [1, 1, 0, 0]],
                       [[0, 0, 1, 1], [0, 0, 1, 1]],
                       [[.4, .1, .8, .2], [.9, .3, .8, .6]])
        before = pool.x.base.copy()
        plus, add, _ = pool.apply(Rule(), protect=False, operation='plus')
        minus, _, _ = pool.apply(Rule(), protect=False, operation='minus')
        both, pre, _ = pool.apply(Rule(), protect=False)
        same, pre_same, _ = pool.apply(Rule(), same=True, protect=False)
        np.testing.assert_array_equal(plus, [[1,1,1,0], [1,1,1,0]])
        np.testing.assert_array_equal(minus, [[1,0,0,0], [1,0,0,0]])
        np.testing.assert_array_equal(both, [[1,0,1,0], [1,0,1,0]])
        np.testing.assert_array_equal(same, [[0,1,1,0], [0,1,1,0]])
        for x in (add, pre, pre_same, pool.apply(Rule())[1]):
            np.testing.assert_array_equal(x, plus)
        np.testing.assert_array_equal(pool.x.base, before)
        with self.assertRaises(ValueError):
            pool.apply(Rule(), operation='bad')

    def test_protection_updates_and_refill(self):
        pool = fixture([[1,1,1], [1,1,1]], [[0,0,1], [1,0,1]],
                       [[.3,.1,1.], [1.,.2,1.]])
        # Either centre deletion alone is safe. After the first, the other
        # centre is a bridge. A refill should then remove the top-left pixel.
        guarded, _, report = pool.apply(Rule(), count=(0,2))
        stopped, _, short = pool.apply(Rule(), count=(0,2), refill=False)
        unguarded, _, _ = pool.apply(Rule(), count=(0,2), protect=False)
        np.testing.assert_array_equal(guarded, [[0,0,1],[1,1,1]])
        np.testing.assert_array_equal(stopped, [[1,0,1],[1,1,1]])
        np.testing.assert_array_equal(unguarded, [[1,0,1],[1,0,1]])
        self.assertEqual((report['skipped'], report['removed'], short['budget_gap']), (1,2,1))

    def test_equal_area_replays_when_only_bridge_would_be_deleted(self):
        pool = fixture([[1,1,1,0,0]], [[1,0,1,0,1]], [[0,.1,0,0,.9]], 'equal')
        result, before, info = pool.apply(Rule(), count=(1,1))
        self.assertEqual((info['replays'], info['added'], info['removed']), (1,0,0))
        np.testing.assert_array_equal(result, pool.x.base)
        np.testing.assert_array_equal(before, pool.x.base)
        raw, _, _ = pool.apply(Rule(), count=(1,1), protect=False)
        np.testing.assert_array_equal(raw, [[1,0,1,0,1]])
        self.assertEqual(raw.sum(), result.sum())
        with self.assertRaises(ValueError):
            pool.apply(Rule(), operation='plus')

    def test_attachments_ties_and_zero_changes(self):
        pool = fixture([[1,0,0,0]], [[1,1,0,1]], [[1,.2,0,.9]])
        y, _, _ = pool.apply(Rule(attach=True))
        np.testing.assert_array_equal(y, [[1,1,0,0]])
        empty = fixture([[0,0,0,0]], [[0,0,0,0]], [[0,0,0,0]], 'equal')
        self.assertFalse(empty.apply(Rule())[0].any())
        fov = np.array([[False, True, True, True]])
        scores = np.full(fov.shape, .5)
        np.testing.assert_array_equal(same_area(scores, fov, 2), [[0,1,1,0]])
        with self.assertRaises(ValueError):
            same_area(scores, fov, 4)


class ProbabilityCLITests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.src = Path(temp.name)/'input.npz'
        self.dst = Path(temp.name)/'out'/'mask.png'
        self.args = ['--probabilities', str(self.src), '--output', str(self.dst)]
        self.data = dict(a=np.array([[.25,.1],[1.,.4999]], np.float32),
                         b=np.array([[.75,.3],[1.,.5]], np.float32),
                         fov=np.array([[255,255],[0,255]], np.uint8))
        np.savez(self.src, **self.data)
        no_model = patch.object(infer_final, '_framework', side_effect=AssertionError('Unexpected model access'))
        no_model.start()
        self.addCleanup(no_model.stop)

    def reject(self, argv):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as failure:
            infer_final.main(argv)
        self.assertEqual(failure.exception.code, 2)

    def test_binary_png_and_refuse_overwrite(self):
        with redirect_stdout(StringIO()):
            infer_final.main(self.args)
        with Image.open(self.dst) as image:
            self.assertEqual((image.format, image.mode), ('PNG', 'L'))
            np.testing.assert_array_equal(np.asarray(image), [[255,0],[0,255]])
        original = self.dst.read_bytes()
        self.reject(self.args)
        self.assertEqual(self.dst.read_bytes(), original)

    def test_invalid_cli_options(self):
        for flag in ('--k','--scale-a','--fov','--rgb','--device'):
            self.reject([*self.args,flag,'cpu' if flag=='--device' else '1'])
        self.reject([*self.args[:-1],str(self.dst.with_suffix('.jpg'))])
        for invalid in ('0','nan','inf','-1'):
            self.reject(['--rgb','unused.png','--k',invalid,'--output',str(self.dst)])
        self.assertFalse(self.dst.exists())

    def test_incomplete_or_invalid_npz(self):
        for bad in ({'a':self.data['a']}, {**self.data, 'fov':np.full((2,2), 2)},
                    {**self.data, 'a':np.ones((3,2))}, {**self.data, 'b':np.full((2,2),np.nan)}):
            np.savez(self.src, **bad)
            with self.assertRaises(ValueError):
                infer_final.main(self.args)
            self.assertFalse(self.dst.exists())


if __name__ == '__main__':
    unittest.main()
