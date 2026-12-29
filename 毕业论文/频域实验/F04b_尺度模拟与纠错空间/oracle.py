"""Label-assisted pixelwise F1 ceilings for the two F04 gate families."""

import cv2
import numpy as np


def _f1(vessels, fn, fp):
    tp = vessels - fn
    total = 2 * tp + fp + fn
    return 2 * tp / total if total else 0.0  # Same empty-mask convention as F04.


def oracle_bounds(a, b, gt, fov):
    """Allow independent weights in [-1, 1] at every pixel, with labels known.

    Correcting every attainable error maximizes F1 at the fixed threshold.
    This relaxation ignores shared network weights and is specific to F1.
    """
    a, b = (np.asarray(x, dtype=np.float32) for x in (a, b))
    gt, fov = (np.asarray(x, dtype=bool) for x in (gt, fov))
    if a.ndim != 2 or not (a.shape == b.shape == gt.shape == fov.shape) or not fov.any():
        raise ValueError("Expected four matching 2-D arrays and a nonempty FOV.")
    if any(not np.all((x >= 0) & (x <= 1)) for x in (a, b)):
        raise ValueError("Probabilities must be finite and in [0, 1].")

    # Decompose the full image before applying the FOV, as in F04.
    m = (a + b) * np.float32(0.5)
    d = (a - b) * np.float32(0.5)
    low = cv2.GaussianBlur(d, (0, 0), 2.0, borderType=cv2.BORDER_REFLECT_101)
    high = d - low
    radius = np.abs(low.astype(np.float64)) + np.abs(high.astype(np.float64))
    left, right = np.minimum(a, b), np.maximum(a, b)
    lower, upper = m - radius, m + radius
    # The band interval contains A and B analytically. Restore endpoints
    # lost to FP32 roundoff, especially for scores exactly equal to 0.5.
    tol = 4 * np.finfo(np.float32).eps
    if np.any(lower - left > tol) or np.any(right - upper > tol):
        raise ArithmeticError("Band interval failed to contain the spatial interval.")
    lower = np.minimum(lower, left)
    upper = np.maximum(upper, right)
    # Clipping scores to [0, 1] does not affect the 0.5 decision.
    disagreement = (left < 0.5) & (right >= 0.5) & fov
    fn = (right < 0.5) & gt & fov
    fp = (left >= 0.5) & ~gt & fov
    extra_fn = np.count_nonzero(fn & (upper >= 0.5))
    extra_fp = np.count_nonzero(fp & (lower < 0.5))

    vessels = np.count_nonzero(gt & fov)
    missed, false = np.count_nonzero(fn), np.count_nonzero(fp)
    space = _f1(vessels, missed, false)
    band = _f1(vessels, missed - extra_fn, false - extra_fp)
    return dict(
        f1_space=space, f1_band=band, f1_gain=band - space,
        both_wrong=missed + false,
        extra_fn=extra_fn, extra_fp=extra_fp, extra_total=extra_fn + extra_fp,
        disagree=np.count_nonzero(disagreement),
        a_correct=np.count_nonzero(disagreement & ((a >= 0.5) == gt)),
        b_correct=np.count_nonzero(disagreement & ((b >= 0.5) == gt)),
        fov_pixels=np.count_nonzero(fov),
    )
