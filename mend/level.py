"""Work on a coarser copy of a fine scan.

Segments on 2.4 µm scans usually keep 20 voxels between points. Level 2 of the
same scan has 9.6 µm voxels, so the grid becomes 5 voxels per point and a
repair needs about 1/64 of the data. Only new points are converted back.
"""
from __future__ import annotations

import numpy as np

from recto.surface import Surface


def down(surface, level):
    """The same surface in voxels of the given pyramid level. Voxel centers are at integers."""
    if not 0 <= level <= 5:
        raise ValueError("Use a pyramid level from 0 to 5")
    f = 2.**level
    missing = (surface.xyz == -1).all(-1)
    xyz = ((surface.xyz.astype(float)+.5)/f-.5).clip(0).astype(np.float32)
    xyz[missing] = -1
    return Surface(xyz, surface.enabled.copy(), [s*f for s in surface.scale_xy], surface.uuid, surface.excluded)


def up(original, repaired, changed, level):
    """Original points bit for bit, new points in full-resolution voxels."""
    f = 2.**level
    xyz = original.xyz.copy()
    xyz[changed] = ((repaired.xyz[changed].astype(float)+.5)*f-.5).astype(np.float32)
    return Surface(xyz, repaired.enabled.copy(), original.scale_xy, original.uuid, original.excluded)
