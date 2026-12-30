"""Sequential foreground protection and an independent component audit for F04c."""
from operator import index

import cv2
import numpy as np


def _build_lookup():
    """Return the safety of all 256 row-major neighbour patterns."""
    offsets = [(y, x) for y in (-1, 0, 1) for x in (-1, 0, 1) if (y, x) != (0, 0)]
    links = [sum(1 << i for i, (r, c) in enumerate(offsets)
                 if max(abs(r-y), abs(c-x)) == 1) for y, x in offsets]
    safe = bytearray(256)
    for bits in range(256):
        reached = front = bits & -bits
        while front:
            node = front & -front
            adjacent = links[node.bit_length()-1] & bits & ~reached
            reached |= adjacent
            front = (front ^ node) | adjacent
        safe[bits] = reached == bits
    return bytes(safe)


_SAFE = _build_lookup()


def _mask(arr):
    arr = np.asarray(arr)
    if arr.ndim != 2 or not arr.size or arr.dtype != np.bool_:
        raise ValueError('Expected a nonempty 2-D boolean array')
    return arr


def safe_drops(base, order, budget, *, refill=True):
    """Select deletions in priority order without splitting 8-connected foreground.

    Indices are flat, in C order, and refer to distinct foreground pixels in
    base. Return (accepted, rejected) for examined pixels only. If refill is
    false, examine at most budget pixels. Otherwise continue past rejected
    pixels until the accepted count reaches budget or the list is exhausted.

    Every retained neighbour of a deleted pixel has a path to every other
    such neighbour in its 3x3 window, excluding the deleted centre. This
    suffices to replace any old path through the centre. It may also veto
    deletions when a longer path exists outside the window. Singletons can
    vanish. This rule does not preserve holes, endpoints or vessel length.
    """
    base = _mask(base)
    ids = np.asarray(order)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise ValueError('Order must contain integer indices in a 1-D sequence')
    if (np.any(ids < 0) or np.any(ids >= base.size)
            or np.unique(ids).size != ids.size):
        raise ValueError('Indices must be in bounds and distinct')
    ids = ids.astype(np.intp, copy=False)
    if not base.flat[ids].all():
        raise ValueError('All candidates must be foreground pixels')
    if isinstance(budget, (bool, np.bool_)) or index(budget) < 0:
        raise ValueError('Budget must be a nonnegative integer')
    budget = index(budget)
    if not refill:
        ids = ids[:budget]

    # The padded copy is the sole writable buffer. Each test sees all earlier
    # accepted deletions, including candidates in adjacent rows.
    width = base.shape[1]
    stride = width + 2
    pixels = memoryview(np.pad(np.ascontiguousarray(base), 1)).cast('B')
    accepted, rejected = [], []
    for p in ids.tolist():
        if len(accepted) == budget:
            break
        pos = p + 2*(p // width) + stride + 1
        top, bottom = pos - stride, pos + stride
        pattern = (int(bool(pixels[top-1])) | (bool(pixels[top]) << 1)
                   | (bool(pixels[top+1]) << 2) | (bool(pixels[pos-1]) << 3)
                   | (bool(pixels[pos+1]) << 4) | (bool(pixels[bottom-1]) << 5)
                   | (bool(pixels[bottom]) << 6) | (bool(pixels[bottom+1]) << 7))
        if _SAFE[pattern]:
            pixels[pos] = 0
            accepted.append(p)
        else:
            rejected.append(p)
    return np.asarray(accepted, dtype=np.intp), np.asarray(rejected, dtype=np.intp)


def _pairs(counts):
    return int((counts * (counts - 1) // 2).sum(dtype=np.int64))


def split_audit(before, after):
    """Audit only deletions; both masks must include any fixed additions.

    Pair counts use unordered pairs of surviving pixels that were connected
    before deletion. Vanished components are counted separately.
    """
    before, after = _mask(before), _mask(after)
    if before.shape != after.shape or np.any(after & ~before):
        raise ValueError('After must be a subset of before on the same grid')
    n0, old = cv2.connectedComponents(before.astype(np.uint8), connectivity=8)
    n1, new = cv2.connectedComponents(after.astype(np.uint8), connectivity=8)
    src, dst = old[after], new[after]
    # The subset invariant guarantees every new component has one parent.
    parent = np.zeros(n1, dtype=np.int32)
    parent[dst] = src
    children = np.bincount(parent[1:], minlength=n0)[1:]
    original = np.bincount(src, minlength=n0)[1:].astype(np.int64, copy=False)
    final = np.bincount(dst, minlength=n1)[1:].astype(np.int64, copy=False)
    retained = _pairs(final)
    return dict(split_components=int(np.count_nonzero(children > 1)),
                extra_fragments=int(np.maximum(children - 1, 0).sum()),
                vanished_components=int(np.count_nonzero(children == 0)),
                lost_pairs=_pairs(original)-retained, retained_pairs=retained)
