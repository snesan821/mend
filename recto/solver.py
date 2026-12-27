"""Local CT-guided repair of interior holes in papyrus surface grids.

Only the damaged grid and a small CT box in the same scan frame enter a solve.
There are no learned parameters or lookups by location.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage as ndi

from .geometry import interpolate, normal_field, sample, spacing
from .plate import stencil
from .registration import MAX_ACTIVE, MAX_WINDOW, registration, refinement, settings
from .redistribute import distribute


@dataclass
class Estimate:
    points: np.ndarray
    metrics: dict
    flags: list[str]
    suspect: np.ndarray | None = None
    support: np.ndarray | None = None


def _edge_lengths(p, missing):
    sizes = []
    for axis in (0, 1):
        v = np.moveaxis(p, axis, 0)
        m = np.moveaxis(missing, axis, 0)
        sizes.append(np.linalg.norm(np.diff(v, axis=0)[m[1:] | m[:-1]], axis=-1))
    return np.concatenate(sizes)


def _checks(p, m, step):
    lengths = _edge_lengths(p, m) / step
    # Internal consistency only. A wrong layer can have perfectly normal spacing.
    a, b, c, d = p[:-1, :-1], p[:-1, 1:], p[1:, :-1], p[1:, 1:]
    touches = m[:-1, :-1] | m[:-1, 1:] | m[1:, :-1] | m[1:, 1:]
    u, v = np.cross(b-a, c-a)[touches], np.cross(c-d, b-d)[touches]
    areas = np.linalg.norm(np.stack([u, v]), axis=2)
    cos = np.sum(u*v, axis=1) / np.maximum(1e-12, areas.prod(axis=0))
    return dict(edge_min=float(lengths.min()), edge_max=float(lengths.max()),
                edge_mad=float(np.abs(lengths-1).mean()), min_cos=float(cos.min()),
                area_min=float(areas.min() / step**2))


HARD = frozenset({"short-volume", "degenerate", "oversize", "distortion", "narrow-rim",
                  "severe-irregularity", "outside-crop", "crosses-winding", "turns-back",
                  "unsound"})


def interior(m):
    seen = ~m
    seen[[0,-1]] = False
    seen[:,[0,-1]] = False
    return seen


def rim_bend(p,m):
    """Measure normal roughness in the known grid, with no missing stencil neighbors."""
    seen = interior(m) & (ndi.distance_transform_edt(~m)>1.)
    if not seen.any():
        return 0.
    residual = np.sum(stencil(p)*normal_field(p,.8),axis=-1)
    return float(np.std(residual[seen]))


def caution(metrics,flags):
    """Reasons to request review. Numerical thresholds are descriptive, not probabilities."""
    if metrics["min_cos"]<.5 or metrics["edge_min"]<.6 or metrics["edge_max"]>1.5:
        flags.append("distortion")
    if metrics.get("rim_scatter",0.)>.20:
        flags.append("severe-irregularity")
    elif metrics.get("rim_scatter",0.)>.10:
        flags.append("irregular-rim")
    if metrics.get("rim_bend",0.)>max(3.,.42*metrics["step"]):
        flags.append("rough-rim")
    if metrics.get("contrast",0.)<6.:
        flags.append("low-contrast")
    if metrics.get("last_rms",0.)>.36:
        flags.append("unstable")
    if metrics.get("clip_fraction",0.)>0:
        flags.append("search-limit")
    if metrics.get("disagree95",0.)>3.:
        flags.append("disagreement")
    dark=metrics.get("dark",0.)
    # A surface traced along the face of a sheet is dark all over. Only a gap darker than its rim is news.
    if dark>max(.20,metrics.get("rim_dark",0.)+.16):
        flags.append("dark")
    return flags


def inspect_layer(profiles,m,metrics,flags,ignore=None):
    """Compare central CT with the material six voxels on either side. Central point at index 6."""
    visible=interior(m if ignore is None else m|ignore)
    mid=profiles[...,6]
    strength=mid-.5*(profiles[...,0]+profiles[...,-1])
    spread=float(np.median(np.std(profiles[visible],axis=-1)))
    centre=float(np.median(mid[visible]))
    support=float(strength[m].mean())
    rim_support=float(strength[visible].mean())
    metrics.update(dark=float(np.mean(mid[m]<55.)),rim_dark=float(np.mean(mid[visible]<55.)),
                   support=support,rim_support=rim_support,profile_spread=spread)
    caution(metrics,flags)
    if support < -max(5.,.5*spread):
        flags.append("trough")
    if rim_support-support>max(10.,spread):
        flags.append("lost-profile")
    # This local overlay is a request for inspection. A well-aligned wrong layer can still pass.
    return m & ((mid<max(35.,.5*centre)) | (strength<-max(12.,spread)))


def agreement(stack,observed,step):
    """How much the CT across each point looks like the CT across the traced rim, 0 to 1.

    Correlation of a 17-voxel profile with the rim's average, best of five
    offsets, averaged over about 32 voxels of surface.
    """
    values=ndi.gaussian_filter(stack.astype(float),(1.,1.,0.))
    rim=values[observed].mean(0)[4:21]
    rim=rim-rim.mean()
    best=np.full(stack.shape[:2],-1.)
    for offset in range(-2,3):
        x=values[...,4+offset:21+offset]
        x=x-x.mean(-1,keepdims=True)
        best=np.maximum(best,(x*rim).sum(-1)/np.sqrt((x*x).sum(-1)*(rim*rim).sum()+17*25.))
    return ndi.gaussian_filter(best,32./step)


def finish(damaged,origin,x,m,diag,flags,profile,ignore=None):
    result=damaged.copy()
    result[m]=x[m]+origin
    if not np.isfinite(result).all() or (result<0).any():
        raise ValueError("Nonphysical proposal")
    diag.update(_checks(result.astype(float),m,diag["step"]))
    if profile is None:
        caution(diag,flags)
        suspect=m.copy()
    else:
        suspect=inspect_layer(profile,m,diag,flags,ignore)
    diag["suspect"]=int(suspect.sum())
    return Estimate(result,diag,flags,suspect)


def estimate(damaged, ct, origin_xyz, ignore=None, go_on=False):
    """Propose replacement XYZ for one interior gap. Never move any other point.

    Input XYZ is float32, holes are (-1,-1,-1), CT is native uint8 ZYX.
    The caller decides whether to accept flagged proposals. Nodes in `ignore`
    hold stand-in geometry for other gaps. They stay fixed and give no evidence.
    With `go_on`, a solve that ran into its search limit starts again from where it stopped.
    """
    if damaged.dtype != np.float32 or damaged.ndim != 3 or damaged.shape[2] != 3:
        raise ValueError("Require float32 XYZ grid")
    if ct.dtype != np.uint8 or ct.ndim != 3:
        raise ValueError("Require uint8 ZYX CT")
    m = damaged[..., 0] == -1
    if not m.any() or m.all() or not (damaged[m] == -1).all():
        raise ValueError("Require missing data encoded as -1 triplets")
    if not np.isfinite(damaged).all() or (damaged[~m] < 0).any():
        raise ValueError("Invalid coordinates")
    if not np.all(m[2:-2, 2:-2].sum() == m.sum()):
        raise ValueError("Require two observed rings")
    origin = np.asarray(origin_xyz, dtype=np.float64)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("Invalid volume origin")
    step = spacing(damaged, ~m if ignore is None else ~(m|ignore))
    if not np.isfinite(step) or step < .5 or step > 24:
        raise ValueError("Unsupported lattice spacing")
    factor=refinement(step,int(m.sum()))
    if damaged.shape[0]*damaged.shape[1]*factor**2>MAX_WINDOW or m.sum()*factor**2>MAX_ACTIVE:
        raise ValueError("Local repair window too large")
    base=interpolate(damaged-origin,m)
    cfg=settings(step,int(m.sum()))
    diag=dict(step=step,factor=factor,mode="local",
              rim_bend=rim_bend(base,m if ignore is None else m|ignore))
    x,flags=registration(ct,base,m,factor,diag,cfg,ignore)
    if flags:
        return finish(damaged,origin,base,m,diag,flags,None)
    if go_on and diag["clip_fraction"]>0:
        further,problems=registration(ct,x,m,factor,{},cfg,ignore)
        if not problems:
            x=further
            diag["went_on"]=True
    # Smooth geometry can be more reliable than contrast on faint, tightly packed layers.
    trust=1.-.6*np.exp(-(diag['rim_bend']/.2)**2-(diag['shift_rms']/.5)**2)
    diag["ct_weight"]=float(trust)
    if trust<1.:
        x=base+trust*(x-base)
    # Deliberately withhold the rim-matching term from a second solve.
    alternative=replace(cfg,attraction=0.,gain=1.,bending=cfg.bending*2.,attenuation=.15)
    other,problems=registration(ct,base,m,factor,{},alternative,ignore)
    if problems:
        flags.append("no-crosscheck")
    delta=np.linalg.norm(other-x,axis=-1)
    diag["disagree95"]=float(np.quantile(delta[m],.95))
    x=distribute(x,m,diag)
    n=normal_field(x,.8)
    room=np.minimum(x,np.asarray(ct.shape[::-1])-1-x)
    if np.any(room<6*np.abs(n)):
        flags.append("outside-crop")
        return finish(damaged,origin,x,m,diag,flags,None)
    wide=sample(ct,x[...,None,:]+n[...,None,:]*np.arange(-12,13)[:,None])
    stack=wide[...,6:19]
    out=finish(damaged,origin,x,m,diag,flags,stack,ignore)
    out.support=agreement(wide,~m if ignore is None else ~(m|ignore),step)
    out.suspect|=m&(delta>3)
    diag["suspect"]=int(out.suspect.sum())
    return out
