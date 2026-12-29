"""Untrained high-frequency routing by two-sided line support in M."""
import math

import cv2
import numpy as np


def _half_ray(theta):
    """Correlation weights for the three bilinear samples on a half ray."""
    dx, dy = math.cos(theta), math.sin(theta)
    kernel = np.zeros((9, 9), dtype=np.float64)
    for radius in (2, 3, 4):
        x, y = 4 + radius * dx, 4 + radius * dy
        # Avoid a spurious tenth tap at exactly horizontal or vertical angles.
        x, y = round(x, 14), round(y, 14)
        ix, iy = math.floor(x), math.floor(y)
        for j in (iy, iy + 1):
            for i in (ix, ix + 1):
                if i < 9 and j < 9:
                    kernel[j, i] += (1 - abs(x - i)) * (1 - abs(y - j)) / 3
    return kernel.astype(np.float32)


_KERNELS = tuple(_half_ray(j * math.pi / 8) for j in range(8))


def _support(mean):
    line = np.zeros_like(mean)
    radial = np.zeros_like(mean)
    for kernel in _KERNELS:
        plus = cv2.filter2D(mean, cv2.CV_32F, kernel, borderType=cv2.BORDER_REFLECT_101)
        minus = cv2.filter2D(mean, cv2.CV_32F, kernel[::-1, ::-1],
                             borderType=cv2.BORDER_REFLECT_101)
        radial += plus + minus
        np.maximum(line, np.minimum(plus, minus), out=line)
    radial *= 1 / 16
    return np.clip(line, 0, 1), np.clip(radial, 0, 1)


def maps(a, b, fov):
    """Return FP32 prediction maps, the two local supports and an FOV audit.

    Each filter acts on the entire image before any view-field selection.
    The uniform control matches the intended absolute movement in score space.
    The audit measures realized movement after the final FP32 additions.
    """
    a, b = (np.asarray(p, dtype=np.float32) for p in (a, b))
    fov = np.asarray(fov, dtype=bool)
    if a.ndim != 2 or not (a.shape == b.shape == fov.shape) or not fov.any():
        raise ValueError("Expected matching 2-D maps and a nonempty FOV")
    if any(not np.all((p >= 0) & (p <= 1)) for p in (a, b)):
        raise ValueError("Expected finite A and B probabilities in [0,1]")
    m, d = (a + b) * .5, (a - b) * .5
    low = cv2.GaussianBlur(d, (0, 0), 2., borderType=cv2.BORDER_REFLECT_101)
    high_b = np.clip(m - (d - low), 0., 1.)
    residual = high_b - m
    line, radial = _support(m)

    def l1(delta):
        return float(np.sum(np.abs(delta), where=fov, dtype=np.float64))

    delta = line * residual
    scale = l1(residual)
    c = min(1., l1(delta) / scale) if scale else 0.
    scores = {
        'M': m,
        'B': b,
        'highB': high_b,
        'line': np.clip(m + delta, 0., 1.),
        'uniform': np.clip(m + np.float32(c) * residual, 0., 1.),
        'radial': np.clip(m + radial * residual, 0., 1.),
        'spatial': np.clip(m + line * (b - m), 0., 1.),
    }
    weights = {'line': line, 'radial': radial}
    audit = {'c': c, 'highB_l1': scale}
    for name in ('line', 'uniform', 'radial', 'spatial'):
        audit[name + '_l1'] = l1(scores[name] - m)
    return scores, weights, audit
