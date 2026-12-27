"""Use a segment's other windings as walls.

On a rolled sheet every winding lies on one side of the next. Where a surface
passes through its own neighbor, the trace has switched sheets. This module
finds such patches from the grid alone, reopens them, and stops a repair from
creating one.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from recto.geometry import spacing, unit

REACH = 80.       # voxels searched for the neighboring winding
APART = 400.      # voxels along the grid before a point counts as another winding
DEPTH = 4.        # voxels on the wrong side before a point counts
SMALLEST = 640.   # wrong-side area in squared voxels before a patch is reported


def folded(xyz, valid, limit=0.):
    """Grid cells whose two triangles, or a triangle and its neighbor, face opposite ways."""
    p = xyz.astype(float)
    a, b, c, d = p[:-1, :-1], p[:-1, 1:], p[1:, :-1], p[1:, 1:]
    ok = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    u, v = unit(np.cross(b-a, c-a)), unit(np.cross(c-d, b-d))
    out = ok & (np.sum(u*v, -1) <= limit)
    x = (np.sum(v[:, :-1]*u[:, 1:], -1) <= limit) & ok[:, :-1] & ok[:, 1:]
    out[:, :-1] |= x
    out[:, 1:] |= x
    x = (np.sum(v[:-1]*u[1:], -1) <= limit) & ok[:-1] & ok[1:]
    out[:-1] |= x
    out[1:] |= x
    return out


def local_normals(xyz, valid):
    """Normals from the valid points within four of each point, nearer ones counting more."""
    t = np.arange(-4, 5)
    w = np.exp(-t*t/8.)
    p = np.where(valid[..., None], xyz, 0).astype(float)
    v = valid.astype(float)

    def moment(a, along):
        for axis in (0, 1):
            a = ndi.correlate1d(a, w*t if axis == along else w, axis=axis, mode="constant")
        return a
    d = [moment(p, k)-xyz*moment(v, k)[..., None] for k in (0, 1)]
    return unit(np.cross(d[1], d[0]))


class Walls:
    """The visible surface as a set of walls. Built once from the input grid.

    A later winding lies on the same side of an earlier one everywhere, so the
    sign of (offset along the wall's normal) x (grid gap) has one usual value.
    `usable` is False for a single winding or a grid with no clear order.
    """
    def __init__(self, xyz, valid, samples=20_000, forgive=False):
        self.forgive = forgive      # do not count crossings that the trace already has
        self.shape = valid.shape
        self.xyz, self.valid = xyz, valid
        self.step = spacing(xyz, valid)
        self.away = int(np.ceil(APART/self.step))
        stride = max(1, round(8/self.step))
        normals = local_normals(xyz, valid)
        keep = np.zeros_like(valid)
        keep[::stride, ::stride] = True
        self.source = np.argwhere(valid & keep)
        self.places = xyz[tuple(self.source.T)].astype(float)
        self.normals = normals[tuple(self.source.T)]
        self.axis, self.direction, self.agreement = 0, 1., 0.
        if max(self.shape) <= self.away:
            return
        # Whole blocks keep the lookups local. A fixed seed keeps the result repeatable.
        size = max(32, self.away//2)
        corners = np.array([(i, j) for i in range(0, self.shape[0], size) for j in range(0, self.shape[1], size)])
        found = []
        for i, j in np.random.default_rng(0).permutation(corners):
            part = np.argwhere(valid[i:i+size:4, j:j+size:4])*4+(i, j)
            if len(part):
                found.append(self._look(xyz[tuple(part.T)].astype(float), part))
                if sum(len(f[0]) for f in found) > samples:
                    break
        offset, gap = (np.concatenate([f[k] for f in found]) for k in (0, 1))
        if len(offset) < 200:
            return
        self.axis = int(np.median(abs(gap[:, 1])) > np.median(abs(gap[:, 0])))
        side = offset*np.sign(gap[:, self.axis])
        side = side[np.abs(side) > DEPTH]
        if len(side) < 200:
            return
        self.direction = 1. if np.median(side) > 0 else -1.
        self.agreement = float(np.mean(side*self.direction > 0))

    @property
    def usable(self):
        return self.agreement >= .9

    def _look(self, p, part):
        """Offset from, and grid gap to, the nearest point of another winding."""
        lo, hi = part.min(0), part.max(0)
        r, c = self.source.T
        far = (r < lo[0]-self.away) | (r > hi[0]+self.away) | (c < lo[1]-self.away) | (c > hi[1]+self.away)
        far = np.flatnonzero(far)
        q = self.places[far]
        far = far[np.all((q > p.min(0)-REACH) & (q < p.max(0)+REACH), axis=1)]
        if not len(far):
            return np.zeros(0), np.zeros((0, 2), int), np.zeros(0, int)
        d, k = cKDTree(self.places[far]).query(p, distance_upper_bound=REACH)
        hit = np.flatnonzero(np.isfinite(d))
        who = far[k[hit]]
        return (np.sum((p[hit]-self.places[who])*self.normals[who], axis=1),
                part[hit]-self.source[who], hit)

    def side(self, xyz, mask, origin=(0, 0)):
        """Voxels to the neighboring winding, negative on the wrong side, NaN if out of reach."""
        out = np.full(mask.shape, np.nan)
        size = max(32, self.away//2)
        for i in range(0, mask.shape[0], size):
            for j in range(0, mask.shape[1], size):
                part = np.argwhere(mask[i:i+size, j:j+size])+(i, j)
                if not len(part):
                    continue
                offset, gap, hit = self._look(xyz[tuple(part.T)].astype(float), part+np.asarray(origin))
                where = part[hit]
                sign = np.sign(gap[:, self.axis])
                value = np.where(sign == 0, np.nan, offset*sign*self.direction)
                out[tuple(where.T)] = value
        return out

    def __call__(self, xyz, hole, region):
        """(greatest depth, mask) of proposed points behind their neighbor.

        Where the traced points beside the hole are already behind it, the trace
        crosses there with or without a fill. Such places say nothing about the fill.
        """
        if not self.usable:
            return 0., np.zeros_like(hole)
        known = self.valid[region] & ~hole
        q = np.where(known[..., None], self.xyz[region], xyz)
        side = self.side(q, hole | known, [s.start for s in region])
        behind = np.nan_to_num(side, nan=1.) < -DEPTH
        if self.forgive:
            pieces, _ = ndi.label(behind, np.ones((3, 3), int))
            behind &= ~np.isin(pieces, np.unique(pieces[behind & known]))
        behind &= hole
        return (float(-side[behind].min()) if behind.any() else 0.), behind


def switches(walls, xyz, valid):
    """Patches on the wrong side of a neighboring winding, as labels and records."""
    if not walls.usable:
        return np.zeros(valid.shape, np.int32), []
    side = walls.side(xyz, valid)
    wrong = np.nan_to_num(side, nan=1.) < -DEPTH
    labels, n = ndi.label(ndi.binary_opening(wrong, np.ones((2, 2))), np.ones((3, 3), int))
    area = np.bincount(labels.ravel(), minlength=n+1)
    records = [dict(patch=k, area=int(area[k]), box=[s[0].start, s[1].start, s[0].stop, s[1].stop],
                    deepest=float(-np.nanmin(side[s][labels[s] == k])))
               for k, s in enumerate(ndi.find_objects(labels), 1) if area[k]*walls.step**2 >= SMALLEST]
    return labels, sorted(records, key=lambda r: -r["area"])


def reopen(xyz, valid, patch, margin=96.):
    """Mask to cut: the patch, a margin in voxels, and every folded cell touching the edge.

    The margin matters. A trace usually bends off its sheet well before it
    crosses the next one, and a fill started from the bend repeats the mistake.
    """
    n = max(4, int(round(margin/spacing(xyz, valid))))
    box = np.argwhere(patch)
    if not len(box):
        raise ValueError("Nothing to reopen")
    lo = np.maximum(box.min(0)-4*n, 0)
    hi = np.minimum(box.max(0)+4*n+1, patch.shape)
    w = tuple(slice(a, b) for a, b in zip(lo, hi))
    cut = ndi.binary_fill_holes(ndi.distance_transform_edt(~patch[w]) <= n)
    cells = folded(xyz[w], valid[w])
    bad = np.zeros_like(cut)
    for a in (0, 1):
        for b in (0, 1):
            bad[a:bad.shape[0]-1+a, b:bad.shape[1]-1+b] |= cells
    # Rough patches come as many short runs. Join runs up to four points apart.
    groups, _ = ndi.label(ndi.binary_dilation(bad, np.ones((5, 5))), np.ones((3, 3), int))
    near = ndi.distance_transform_edt(~cut) <= 6
    touching = np.unique(groups[near & (groups > 0)])
    cut |= np.isin(groups, touching[touching > 0])
    pad = np.pad(cut, 12)
    cut = ndi.binary_fill_holes(ndi.binary_closing(pad, iterations=8))[12:-12, 12:-12]
    out = np.zeros_like(patch)
    out[w] = cut
    return out
