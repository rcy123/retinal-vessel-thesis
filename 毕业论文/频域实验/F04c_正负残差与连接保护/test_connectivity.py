"""Reference checks using independent graph traversal and pair enumeration."""
from itertools import combinations, product
import unittest

import numpy as np

from connectivity import safe_drops, split_audit


def components(mask):
    todo = set(zip(*np.nonzero(mask)))
    parts = []
    while todo:
        start = todo.pop()
        part, stack = {start}, [start]
        while stack:
            y, x = stack.pop()
            for dy, dx in product(range(-1, 2), repeat=2):
                nbr = y + dy, x + dx
                if nbr in todo:
                    todo.remove(nbr)
                    stack.append(nbr)
                    part.add(nbr)
        parts.append(part)
    return parts


def brute_audit(before, after):
    old, new = components(before), components(after)
    children = [sum(bool(group & child) for child in new) for group in old]
    lost = retained = 0
    for group in old:
        survivors = [p for p in group if after[p]]
        for x, y in combinations(survivors, 2):
            if any(x in child and y in child for child in new):
                retained += 1
            else:
                lost += 1
    return dict(split_components=sum(k > 1 for k in children),
                extra_fragments=sum(max(k-1, 0) for k in children),
                vanished_components=children.count(0),
                lost_pairs=lost, retained_pairs=retained)


def brute_drops(base, order, budget, refill):
    mask = base.copy()
    keep, veto = [], []
    for j, p in enumerate(order):
        if len(keep) == budget or (not refill and j >= budget):
            break
        y, x = divmod(int(p), mask.shape[1])
        mask[y, x] = False
        window = mask[max(0, y-1):y+2, max(0, x-1):x+2]
        if len(components(window)) > 1:
            mask[y, x] = True
            veto.append(p)
        else:
            keep.append(p)
    return keep, veto


class ProtectionTests(unittest.TestCase):
    def test_all_neighbour_patterns(self):
        for bits in product([False, True], repeat=8):
            mask = np.array([*bits[:4], True, *bits[4:]]).reshape(3, 3)
            a, r = safe_drops(mask, [4], 1)
            self.assertEqual((a.tolist(), r.tolist()), brute_drops(mask, [4], 1, True))

    def test_all_small_audits(self):
        for states in product(range(3), repeat=6):
            values = np.array(states).reshape(2, 3)
            old, new = values > 0, values == 2
            self.assertEqual(split_audit(old, new), brute_audit(old, new))

    def test_parallel_deletion_would_split(self):
        mask = np.ones((2, 3), dtype=bool)
        for p in (1, 4):
            self.assertEqual(safe_drops(mask, [p], 1)[0].tolist(), [p])
        broken = mask.copy()
        broken.flat[[1, 4]] = False
        self.assertEqual(split_audit(mask, broken),
                         dict(split_components=1, extra_fragments=1,
                              vanished_components=0, lost_pairs=4, retained_pairs=2))
        for refill, expected in [(False, [1]), (True, [1, 0])]:
            a, r = safe_drops(mask, [1, 4, 0], 2, refill=refill)
            self.assertEqual(a.tolist(), expected)
            self.assertEqual(r.tolist(), [4])
        self.assertTrue(mask.all())

    def test_noncontiguous_and_sequential_deletions(self):
        rng = np.random.default_rng(3407)
        for _ in range(100):
            mask = (rng.random((8, 10)) < rng.uniform(.2, .9)).T[::-1]
            frozen = mask.copy()
            ids = rng.permutation(np.flatnonzero(mask))
            n = rng.integers(len(ids)+3)
            for refill in (True, False):
                a, r = safe_drops(mask, ids, n, refill=refill)
                self.assertEqual((a.tolist(), r.tolist()), brute_drops(mask, ids, n, refill))
                np.testing.assert_array_equal(mask, frozen)
                after = mask.copy()
                after.flat[a] = False
                self.assertEqual(split_audit(mask, after)['lost_pairs'], 0)

    def test_empty_isolated_and_large(self):
        mask = np.array([[True, False, True]])
        self.assertEqual(safe_drops(mask, [], 1)[0].size, 0)
        self.assertEqual(safe_drops(mask, [2], 0)[1].size, 0)
        removed, veto = safe_drops(mask, [2, 0], 2)
        self.assertEqual(removed.tolist(), [2, 0])
        self.assertEqual(len(veto), 0)
        self.assertEqual(split_audit(mask, ~np.ones_like(mask))['vanished_components'], 2)
        big = np.ones((300, 300), dtype=bool)
        self.assertEqual(split_audit(big, big)['retained_pairs'], 90000*89999//2)

    def test_bad_inputs(self):
        mask = np.array([[True, False]])
        for ids in ([0, 0], [1], [2], [-1], [0.1], [[0]]):
            with self.assertRaises(ValueError):
                safe_drops(mask, ids, 1)
        with self.assertRaises(ValueError):
            safe_drops(mask, [0], -1)
        with self.assertRaises(ValueError):
            split_audit(mask, ~mask)


if __name__ == '__main__':
    unittest.main()
