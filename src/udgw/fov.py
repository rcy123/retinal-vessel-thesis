"""Dark-background circular field-of-view (FOV) estimation from RGB pixels only.

Used only when a sample ships no FOV mask file (notably HRF).  The estimate is a
pure, deterministic function of the RGB image: it never reads ground-truth vessel
annotations and never runs a model.

Method: intensity threshold on the black surround -> morphological closing ->
largest connected component -> hole filling -> least-squares circle fit (Kasa)
on contour points that lie strictly INSIDE the image frame (points on image
edges are cropping chords, not circle arcs, and bias ellipse fits badly on
3:2 sensors such as HRF 3504x2336 whose circular field is cropped top/bottom).
A 2-pass residual trim removes eyelash-shadow outliers.

Fallback: if no dark surround exists (e.g. synthetic unit-test images whose
pixels are bright everywhere, so the bright component covers > 96% of the frame),
the function returns all-True so behaviour matches the historical default.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

# Slight inward margin on fitted optical radius (2%) to exclude the bright rim halo;
# tuned on DRIVE/CHASE official FOV masks (see tools/p0_fov_audit.py).
RADIUS_MARGIN = 0.995


def fit_circle_interior(rgb: np.ndarray) -> tuple[float, float, float]:
    """Fit (cx, cy, r) of the bright fundus disc, ignoring image-border chord pixels."""
    arr = np.asarray(rgb)
    if arr.ndim == 3:
        gray = (arr[:, :, 0] * 0.299 + arr[:, :, 1] * 0.587 + arr[:, :, 2] * 0.114).astype(np.float32)
    else:
        gray = arr.astype(np.float32)
    h, w = gray.shape
    p90 = float(np.percentile(gray, 90))
    thr = float(np.clip(0.15 * p90, 8.0, 40.0))
    binary = (gray > thr).astype(np.uint8)

    k = max(3, int(round(0.012 * min(h, w))) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    labels, n_lab = ndimage.label(closed > 0)
    if n_lab == 0:
        return w / 2.0, h / 2.0, min(h, w) / 2.0
    sizes = ndimage.sum(np.ones_like(labels), labels, index=np.arange(1, n_lab + 1))
    main = labels == (1 + int(np.argmax(sizes)))
    filled = ndimage.binary_fill_holes(main)
    if filled.mean() > 0.96:
        return w / 2.0, h / 2.0, float("inf")  # signals "no dark surround"

    contours, _ = cv2.findContours(filled.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    margin = max(2, int(round(0.004 * min(h, w))))
    keep = (cnt[:, 0] > margin) & (cnt[:, 0] < w - 1 - margin) & (cnt[:, 1] > margin) & (cnt[:, 1] < h - 1 - margin)
    pts = cnt[keep]
    if len(pts) < 32:
        # fully framed circle without heavy clipping: all contour points usable
        pts = cnt

    def _kasa(p: np.ndarray) -> tuple[float, float, float]:
        a = np.column_stack([2 * p[:, 0], 2 * p[:, 1], np.ones(len(p))])
        b = p[:, 0] ** 2 + p[:, 1] ** 2
        sol, *_ = np.linalg.lstsq(a, b, rcond=None)
        cx, cy = float(sol[0]), float(sol[1])
        r = float(np.sqrt(max(sol[2] + cx * cx + cy * cy, 1.0)))
        return cx, cy, r

    cx, cy, r = _kasa(pts)
    for _ in range(2):
        resid = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
        mad = float(np.median(resid))
        inl = resid <= max(5.0, 3.5 * mad)
        if inl.sum() >= 32:
            cx, cy, r = _kasa(pts[inl])
    return cx, cy, r


def estimate_fov(rgb: np.ndarray) -> np.ndarray:
    """Return a boolean [H, W] circular FOV mask estimated from ``rgb`` (uint8/float)."""
    cx, cy, r = fit_circle_interior(rgb)
    if not np.isfinite(r):
        return np.ones(rgb.shape[:2], dtype=bool)
    h, w = rgb.shape[:2]
    out = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(out, (int(round(cx)), int(round(cy))), max(1, int(round(r * RADIUS_MARGIN))), 1, -1)
    return out.astype(bool)


def resolve_fov(rgb: np.ndarray, fov: np.ndarray | None) -> np.ndarray:
    """Official FOV mask when present, otherwise the RGB-derived circular estimate."""
    if fov is None:
        return estimate_fov(rgb)
    mask = np.asarray(fov, dtype=bool)
    if mask.shape != rgb.shape[:2]:
        raise ValueError(f"FOV shape {mask.shape} != image shape {rgb.shape[:2]}")
    return mask
