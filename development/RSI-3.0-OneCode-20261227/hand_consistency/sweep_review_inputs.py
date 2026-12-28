"""Digest numeric references including their dimensions, without loading any dynamics."""
import hashlib
import numpy as np


def digest_arrays(parts):
    h=hashlib.sha256()
    for part in parts:
        data=np.ascontiguousarray(part,dtype="<f8")
        if not np.isfinite(data).all():raise ValueError("non-finite")
        h.update(np.asarray([data.ndim,*data.shape],dtype="<u8").tobytes())
        h.update(data.tobytes())
    return h.hexdigest()
