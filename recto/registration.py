"""Normal-line CT registration. All lengths are in original scan voxels."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy import ndimage as ndi
from scipy import sparse
from scipy.sparse.linalg import splu

from .geometry import laplacian, normal_field, sample, upsample


@dataclass(frozen=True)
class Settings:
    depths: tuple[int, ...]
    bending: float
    attraction: float
    cap: int
    across: float
    gain: float
    attenuation: float
    prior_sd: float
    recenter: bool
    temperature: float = .20
    ridge: float = 300.
    damping: float = .85


FINE = Settings((10, 7, 5, 3), 9., .010, 16, 1.1, 1.14, .12, 1.5, False)
WIDE = Settings((13, 11, 9, 8, 7, 6, 5, 4), 35., .001, 36, 1.25, 1.15, .06, 2., True)


def settings(step, n):
    return WIDE if step >= 12. or step * math.sqrt(n) >= 165. else FINE


MAX_ACTIVE = 160_000    # unknowns in one height-field solve
FINE_ACTIVE = 45_000    # above this, use a coarser internal grid when the input pitch allows it
MAX_WINDOW = 400_000    # samples in the refined window, rim included
COARSEST = 4.5          # voxels between internal samples


def refinement(step, missing=0):
    """Internal samples per grid step. Large gaps on fine grids need fewer.

    Limits are on solver unknowns, not input points, so the same physical hole
    is accepted at 4 and at 20 voxels per point.
    """
    factor = max(1, round(step/2.25))
    while missing*factor**2 > FINE_ACTIVE and factor > 1 and step/(factor-1) <= COARSEST:
        factor -= 1
    return factor


def profiles(raw, height, depth):
    """Sample offsets -depth through depth without extrapolating in the CT crop."""
    z = height + raw.shape[2]//2
    i = np.floor(z).astype(np.int32)
    if i.min() < depth or i.max() + depth + 1 >= raw.shape[2]:
        raise ValueError("Profile exceeds displacement budget")
    idx = i[..., None] + np.arange(-depth, depth+1)
    f = (z-i)[..., None]
    return (np.take_along_axis(raw, idx, axis=2)*(1-f)
            + np.take_along_axis(raw, idx+1, axis=2)*f)


def rim_match(values, observed, cfg):
    """Normalized correlation to the measured rim across eleven local hypotheses.

    The orientation of the mesh need not be known. Flipping the normals flips
    both the reference template and the curves compared to it.
    """
    rim = values[observed][:, 5:-5]
    descriptor = ((rim-rim.mean(-1, keepdims=True))
                  / (rim.std(-1, keepdims=True)+7.)).mean(0)
    template = (descriptor-descriptor.mean())/(descriptor.std()+1e-6)
    signal = ndi.correlate1d(values, template/11., axis=-1)[..., 5:-5]
    variance = (ndi.uniform_filter1d(values**2, 11, axis=-1)
                - ndi.uniform_filter1d(values, 11, axis=-1)**2)
    score = signal / np.sqrt(np.maximum(variance[..., 5:-5], 0)+8.**2)
    t = np.arange(-5, 6)
    w = np.exp((score-score.max(-1, keepdims=True))/cfg.temperature)
    w *= np.exp(-.5*t*t/cfg.prior_sd**2)
    offset = (w*t).sum(-1)/w.sum(-1)
    if cfg.recenter:
        offset -= np.median(offset[observed])
    return offset


def slope_rhs(v, cfg):
    """Scatter each measured differential offset once to each endpoint."""
    grad = np.gradient(v, axis=2)
    rhs = np.zeros(v.shape[:2])
    for axis in (0, 1):
        d = np.diff(np.moveaxis(v, axis, 0), axis=0)
        g = np.moveaxis(grad, axis, 0)
        g = .5*(g[1:]+g[:-1])
        slope = -(d*g).sum(-1) / ((g*g).sum(-1)+cfg.attenuation*(d*d).sum(-1)+cfg.ridge)
        r = np.moveaxis(rhs, axis, 0)
        r[:-1] -= slope
        r[1:] += slope
    return cfg.gain * rhs


def registration(ct, base, missing, factor, diag, cfg, ignore=None):
    """Find a scalar graph over a fixed reference surface with a clamped rim."""
    x = upsample(base, factor)
    active = upsample(missing.astype(float), factor, order=1) > 1e-8
    if active.sum() > MAX_ACTIVE:
        return base, ["oversize"]
    known = ~active
    known[[0,-1]] = False
    known[:,[0,-1]] = False
    original = np.zeros_like(known)
    original[::factor,::factor] = True if ignore is None else ~ignore
    known &= original
    if not known.any():
        return base, ["narrow-rim"]
    n = normal_field(x, 2.)
    if (np.linalg.norm(n, axis=-1) < .99).any():
        return base, ["degenerate"]
    # Bound each center by its own available CT along its positive and
    # negative normal. A narrow clearance at a corner needn't limit the center.
    extent = np.array(ct.shape[::-1])-1
    direction = np.maximum(np.abs(n), 1e-12)
    hi = (np.where(n >= 0, extent-x, x)/direction).min(-1)
    lo = (np.where(n < 0, extent-x, x)/direction).min(-1)
    needed = max(max(cfg.depths),10)+1
    if min(hi.min(),lo.min()) < needed:
        return base, ["short-volume"]
    radius = cfg.cap+needed
    # Only in-range samples can be used below. Build in strips to bound memory.
    t = np.arange(-radius, radius+1)[:, None]
    raw = np.empty((*active.shape, len(t)), dtype=np.float32)
    for i in range(0, len(x), 24):
        sl = slice(i,i+24)
        raw[sl] = sample(ct, x[sl,:,None,:]+n[sl,:,None,:]*t)
    wall = laplacian(active.shape)
    a = active.ravel()
    bending = cfg.bending * (wall @ wall)[a][:, a]
    mat = wall[a][:, a] + bending + cfg.attraction*sparse.eye(a.sum())
    solve = splu(mat.tocsc()).solve
    h = np.zeros(active.shape)
    max_clipped = 0.
    for depth in cfg.depths:
        reach = max(depth, 10)
        h = np.clip(h, -np.minimum(cfg.cap, lo-reach-1), np.minimum(cfg.cap, hi-reach-1))
        v = profiles(raw, h, reach)
        v = ndi.gaussian_filter(v, (cfg.across, cfg.across, 0.))
        rhs = slope_rhs(v[..., reach-depth:reach+depth+1], cfg)
        if cfg.attraction:
            rhs += cfg.attraction*rim_match(v[..., reach-10:reach+11], known, cfg)
        delta = cfg.damping*solve(rhs[active] - bending @ h[active])
        h[active] += delta
        max_clipped = max(max_clipped, float(np.mean(
            ((h > hi-reach-1) | (-h > lo-reach-1) | (np.abs(h)>cfg.cap))[active])))
    h = np.clip(h, -np.minimum(cfg.cap, lo-2), np.minimum(cfg.cap, hi-2))
    u = profiles(raw, h, 1)
    diag.update(bending=cfg.bending, attraction=cfg.attraction, cap=cfg.cap,
                shift_max=float(np.abs(h[active]).max()),
                shift_rms=float(np.sqrt(np.mean(h[active]**2))),
                last_rms=float(np.sqrt(np.mean(delta**2))),
                contrast=float(np.median(np.std(v[active, reach-3:reach+4],axis=1))),
                rim_contrast=float(np.median(np.std(v[known, reach-3:reach+4],axis=1))),
                clip_fraction=max_clipped,
                dark_fraction=float(np.mean(u[active, 1]<55.)),
                rim_dark_fraction=float(np.mean(u[known, 1]<55.)))
    return (x+h[..., None]*n)[::factor, ::factor], []
