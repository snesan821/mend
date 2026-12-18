"""Conservative second alignment on the redistributed mesh."""
from __future__ import annotations

import numpy as np
from .geometry import normal_field,upsample
from .large import Settings,integrate,rays

POLISH=Settings((8,6,5,4),10.,.01,8,1.22,1.16,.05,2.,True,ridge=100.)
DEPTH=20
BLUR=.25
FRACTION=.5


def direction(p):
    return normal_field(upsample(p,2),2.)[::2,::2]


def refine(p,missing,n,raw):
    """A correction is at most four voxels along the updated normal."""
    if (not np.isfinite(raw).all() or raw.shape!=(*missing.shape,2*DEPTH+1)
            or np.any(np.linalg.norm(n,axis=-1)<.99)):
        raise ValueError("Insufficient data for a local correction")
    h,log=integrate(raw,missing,np.zeros_like(missing,dtype=float),POLISH,BLUR)
    return p+n*(FRACTION*h[...,None]),log
