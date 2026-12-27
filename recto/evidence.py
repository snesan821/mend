"""How far to trust a fill, point by point, from the scan and from the hole's own rim.

A traced rim is an answer the solver already has. So each side of the rim is
let go in turn, the scan carries the fill across from the other three, and the
distance at which it meets the traced points again is measured. Where the two
sides of a hole lie on different sheets, this distance is about one sheet.

Three more measurements go with it: how much the scan changes on the easiest
way from the rim to a point, how far the released fills move there, and how
much the scan across the point looks like the scan across the rim.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy import ndimage as ndi
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import splu

from .geometry import normal_field, sample, upsample
from .registration import MAX_WINDOW, WIDE, profiles, slope_rhs

FINE = 2.25             # voxels between samples, as in the solver
COARSE = 4.5            # for the released fills
CAP = 20                # voxels a released fill may move
DEPTHS = (10, 8, 6, 5, 4, 4)
NEAR = 50.              # voxels of rim that speak for a point
SMOOTH = 20.            # voxels over which the risk of neighboring points is shared

# A logistic model of "more than four voxels off". Fitted on hidden holes in four published segments of
# PHerc. 814, see SPLIT.md there. Order: moved, path, closure near the point, closure of the whole rim, likeness.
CENTER = np.array([.6032, .5767, .8517, .8999, -.6768])
SPREAD = np.array([.3499, .2762, .2953, .2094, .2098])
WEIGHTS = np.array([-5.8915, .9279, .8668, -.0293, .6044, .5295])


def links(shape):
    """Pairs of neighboring samples: down the columns first, then along the rows."""
    index = np.arange(shape[0]*shape[1]).reshape(shape)
    return (index[:-1].ravel(), index[1:].ravel()), (index[:, :-1].ravel(), index[:, 1:].ravel())


def free_laplacian(shape):
    """The graph Laplacian. Nothing is assumed beyond the edge of the window."""
    a, b = (np.concatenate(k) for k in zip(*links(shape)))
    n = shape[0]*shape[1]
    w = sparse.coo_matrix((np.ones(2*len(a)), (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
    return sparse.diags(np.asarray(w.sum(1)).ravel(), format="csr")-w


def unroll(ct, points, factor, reach):
    """The scan along the normals of a surface, as rows x columns x depth."""
    x = upsample(points, factor)
    n = normal_field(x, 2.)
    t = np.arange(-reach, reach+1)[:, None]
    raw = np.empty((*x.shape[:2], 2*reach+1), np.float32)
    for i in range(0, len(x), 24):
        raw[i:i+24] = sample(ct, x[i:i+24, :, None]+n[i:i+24, :, None]*t)
    return raw


def factor_for(step, shape, spacing):
    k = max(1, round(step/spacing))
    while k > 1 and shape[0]*shape[1]*k*k > MAX_WINDOW:
        k -= 1
    return k


def path(ct, points, hole, step):
    """The least total change of the scan on a way from the rim to each point of the hole."""
    k = factor_for(step, hole.shape, FINE)
    reach = 10
    v = ndi.gaussian_filter(unroll(ct, points, k, reach), (1.25, 1.25, 0.))
    v = v-v.mean(-1, keepdims=True)
    power = (v*v).sum(-1)+25.*v.shape[2]
    shape = v.shape[:2]
    inside = (upsample(hole.astype(float), k, order=1) > 1e-8).ravel()
    flat = v.reshape(-1, v.shape[2])
    power = power.ravel()
    parts = []
    for a, b in links(shape):
        keep = inside[a] | inside[b]
        a, b = a[keep], b[keep]
        cost = 1.-(flat[a]*flat[b]).sum(-1)/np.sqrt(power[a]*power[b])
        parts.append((a, b, np.maximum(cost, 0.)*(step/k)/FINE+1e-4))
    a, b, cost = (np.concatenate(q) for q in zip(*parts))
    n = shape[0]*shape[1]
    graph = sparse.coo_matrix((cost, (a, b)), shape=(n, n)).tocsr()
    start = np.unique(np.concatenate((a[~inside[a]], b[~inside[b]])))
    out = dijkstra(graph, directed=False, indices=start, min_only=True).reshape(shape)
    return np.where(np.isfinite(out), out, 0.)[::k, ::k]


def sides(hole):
    """Which of the four sides of the hole each grid point belongs to."""
    at = np.argwhere(hole)
    size = np.ptp(at, axis=0)+1
    r, c = np.indices(hole.shape)
    y, x = ndi.center_of_mass(hole)
    return ((np.arctan2((r-y)/size[0], (c-x)/size[1])+np.pi/4)//(np.pi/2)).astype(int) % 4


def release(ct, points, hole, step):
    """Let go of each side of the rim in turn. Returns the distance to the traced rim, and the moves inside."""
    k = factor_for(step, hole.shape, COARSE)
    raw = unroll(ct, points, k, CAP+12)
    shape = raw.shape[:2]
    side = sides(hole)
    lap = free_laplacian(shape)
    cfg = replace(WIDE, attraction=0., bending=WIDE.bending*(FINE/COARSE)**2)
    closure = np.full(hole.shape, np.nan)
    moves = []
    fill = upsample(hole.astype(float), k, order=1) > 1e-8
    for s in range(4):
        free = fill | (upsample((hole | (side == s)).astype(float), k, order=0) > .5)
        if (~free).sum() < 10:
            continue
        f = free.ravel()
        bend = cfg.bending*(lap @ lap)[f][:, f]
        solve = splu((lap[f][:, f]+bend+1e-4*sparse.eye(int(f.sum()))).tocsc()).solve
        h = np.zeros(shape)
        for depth in DEPTHS:
            h = np.clip(h, -CAP, CAP)
            v = ndi.gaussian_filter(profiles(raw, h, depth), (cfg.across, cfg.across, 0.))
            h[free] += cfg.damping*solve(slope_rhs(v, cfg)[free]-bend @ h[free])
        at = h[::k, ::k]
        w = (side == s) & ~hole
        closure[w] = at[w]
        moves.append(np.abs(at))
    if not moves:
        raise ValueError("No side of the rim can be released")
    return closure, np.where(hole, np.mean(moves, axis=0), 0.)


def measure(ct, points, hole, known, step, support):
    """Five measurements for each point of the hole, larger is worse. `points` in voxels of the scan box."""
    closure, moved = release(ct, points, hole, step)
    near_by = ndi.distance_transform_cdt(~hole, "chessboard") <= (4 if step >= 12. else int(np.ceil(80/step)))
    seen = known & np.isfinite(closure) & near_by
    if not seen.any():
        raise ValueError("No traced rim to compare with")
    miss = np.where(seen, np.abs(np.nan_to_num(closure)), 0.)
    s = NEAR/step
    near = ndi.gaussian_filter(miss, s)/np.maximum(ndi.gaussian_filter(seen.astype(float), s), 1e-6)
    whole = float(miss[seen].mean())
    table = np.stack([np.log1p(moved), np.log1p(path(ct, points, hole, step)), np.log1p(near),
                      np.full(hole.shape, np.log1p(whole)), -support], -1)
    return table, np.where(seen, closure, np.nan)


def risk(table, hole, step):
    """The chance that a point is off its sheet, shared with its neighbors in the hole."""
    p = 1./(1.+np.exp(-(WEIGHTS[0]+(table-CENTER)/SPREAD @ WEIGHTS[1:])))
    s = SMOOTH/step
    w = ndi.gaussian_filter(hole.astype(float), s)
    return np.where(hole, ndi.gaussian_filter(np.where(hole, p, 0.), s)/np.maximum(w, 1e-6), 0.)


def by_side(closure, hole):
    """The median distance, with its sign, at which the followed sheet meets each side of the rim."""
    side = sides(hole)
    seen = np.isfinite(closure)
    return [round(float(np.median(closure[seen & (side == s)])), 2) if (seen & (side == s)).any() else 0. for s in range(4)]
