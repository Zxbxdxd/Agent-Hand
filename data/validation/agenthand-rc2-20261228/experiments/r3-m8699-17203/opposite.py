"""Advisory clearance for a *stationary* opposite-hand proposal only."""
import numpy as np


def per_link(kernel,lo,hi,other):
    if (other.ndim!=3 or other.shape[1:]!=(8,3) or not len(other)
        or not np.isfinite(other).all() or not np.isfinite(lo).all() or not np.isfinite(hi).all()):
        raise ValueError("invalid opposing hand")
    broad=kernel.overlap(lo,hi,other.min((0,1))-.0005,other.max((0,1))+.0005)
    if not broad.any():return broad
    refined=kernel.overlap(lo[...,None,:],hi[...,None,:],
              other.min(1)-.0005,other.max(1)+.0005).any(axis=-1)
    return refined
