"""Trim damaged points next to a gap before it is filled.

Automatic tracers often leave a last row of folded or stretched points where a
patch ran out. A fill clamped to them folds as well. Trimming is optional,
stays within a few points of a gap, and is undone wherever no fill is written.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from recto.geometry import usable_spacing
from recto.surface import Surface
from .windings import folded

SHORT, LONG = .5, 1.7     # usable edge lengths in grid steps
BEND = .35                # least cosine between neighboring triangles


def damaged(xyz, valid, step):
    """Points of cells that are folded, sharply bent, or have an edge of unusable length."""
    bad = folded(xyz, valid, BEND)
    out = np.zeros_like(valid)
    for a in (0, 1):
        for b in (0, 1):
            out[a:valid.shape[0]-1+a, b:valid.shape[1]-1+b] |= bad
    for axis in (0, 1):
        p, v, o = (np.moveaxis(k, axis, 0) for k in (xyz, valid, out))
        length = np.linalg.norm(np.diff(p.astype(float), axis=0), axis=-1)/step
        wrong = v[1:] & v[:-1] & ((length < SHORT) | (length > LONG))
        o[1:] |= wrong
        o[:-1] |= wrong
    return out & valid


def open_edge(gap):
    """The gaps, joined over corners, that reach the edge of the grid."""
    labels, _ = ndi.label(gap, np.ones((3, 3), int))
    edge = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    return np.isin(labels, edge[edge > 0])


def walls_between(before, now):
    """Opened points that alone keep an enclosed gap apart from the outside.

    They stay out of the solve like other damaged points, but join no gap.
    """
    now = now.copy()
    start = now.copy()
    enclosed = ~before & ~open_edge(~before)
    for _ in range(8):
        lost = enclosed & open_edge(~now)
        if not lost.any():
            break
        cut = before & ~now
        pieces, _ = ndi.label(cut, np.ones((3, 3), int))
        touching = np.unique(pieces[cut & ndi.binary_dilation(lost, np.ones((3, 3)))])
        if not len(touching):
            break
        now |= np.isin(pieces, touching)
    return now & ~start


def trim(surface, depth=8, passes=3, island=64):
    """Return a surface with damaged rim points opened, and the mask of those points.

    A point is opened only if it lies within `depth` points of an original gap.
    Valid islands smaller than `island` points inside a gap are opened too.
    """
    valid = surface.valid
    if valid.all():
        return surface, np.zeros_like(valid)
    step = usable_spacing(surface.xyz, valid)
    reach = ndi.distance_transform_edt(valid) <= depth
    now = valid.copy()
    for _ in range(passes):
        close = ndi.distance_transform_edt(now) <= 5
        hit = damaged(surface.xyz, now, step) & close & reach
        if not hit.any():
            break
        now &= ~(ndi.binary_dilation(hit, np.ones((3, 3))) & reach)
        # Single-point spurs give no usable rim.
        now &= ndi.binary_opening(now, np.ones((2, 2))) | ~reach
    labels, n = ndi.label(now)
    size = np.bincount(labels.ravel(), minlength=n+1)
    now &= size[labels] >= island
    if not now.any():
        return surface, np.zeros_like(valid)      # too small a piece to judge its rims
    opened = valid & ~now
    aside = walls_between(valid, now)
    if not opened.any():
        return surface, opened
    xyz = surface.xyz.copy()
    xyz[opened] = -1
    return Surface(xyz, surface.enabled.copy(), surface.scale_xy, surface.uuid, surface.excluded,
                   aside if aside.any() else None), opened


def restore(original, repaired, changed, opened):
    """Put back every trimmed point that no fill replaced."""
    back = opened & ~changed
    xyz = repaired.xyz.copy()
    xyz[back] = original.xyz[back]
    out = Surface(xyz, repaired.enabled.copy(), original.scale_xy, original.uuid, original.excluded)
    keep = original.valid & ~(opened & changed)
    if not np.array_equal(out.xyz[keep], original.xyz[keep]):
        raise RuntimeError("A point outside the trimmed rim changed")
    return out
