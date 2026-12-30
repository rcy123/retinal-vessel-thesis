"""Final frozen decision on two original-grid P2 ensemble probabilities.

The historical pipeline caches per-view probabilities as FP16, then evaluates
in FP32. For a single native view pass the same map twice.
"""
import numpy as np


def segment(a, b, fov):
    """Return a binary vessel mask. No annotations or other images are needed."""
    p, q, field = np.asarray(a), np.asarray(b), np.asarray(fov)
    if p.ndim != 2 or not (p.shape == q.shape == field.shape) or not p.size:
        raise ValueError('Expected nonempty 2D maps on the same grid.')
    if any(x.dtype.kind not in 'fiu' or not np.all((x>=0) & (x<=1)) for x in (p,q)):
        raise ValueError('Expected finite probability maps in [0,1].')
    if field.dtype.kind not in 'biuf' or not np.isin(field, (0,1,255)).all() or not field.any():
        raise ValueError('Expected a nonempty binary FOV.')
    p,q = [x.astype(np.float16,copy=False).astype(np.float32) for x in (p,q)]
    return ((p+q)*.5 >= .5) & field.astype(bool,copy=False)
