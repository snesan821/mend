"""Long-range extension on rectangular gaps with unit physical depth sampling."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

from .band import check_reach
from .geometry import normal_field,sample
from .plate import box,Clamped,fill
from .registration import Settings,profiles,slope_rhs,rim_match

COARSE = Settings(tuple(range(14,3,-1)),6.,0.,80,.8,1.25,.025,2.,True,ridge=120.)
RADIUS = 96


def rays(ct, x, normal, depths):
    values=np.empty((*x.shape[:2],len(depths)),dtype=np.float32)
    for i in range(0,len(x),16):
        sl=slice(i,i+16)
        values[sl]=sample(ct,x[sl,:,None,:]+normal[sl,:,None,:]*depths[:,None])
    return values


def integrate(raw, m, h, cfg, blur, limits=None):
    """Update a single-valued height field with a clamped boundary."""
    system=Clamped(box(m),cfg.bending,gradient=1.,pull=cfg.attraction)
    h=h.copy()
    if limits is None:
        lo=-cfg.cap
        hi=cfg.cap
    else:
        lo,hi=limits
    known=~m
    known[[0,-1]]=False
    known[:,[0,-1]]=False
    stats=[]
    for depth in cfg.depths:
        reach=max(depth,10 if cfg.attraction else 0)
        v=profiles(raw,h,reach)
        v=ndi.gaussian_filter(v,(cfg.across,cfg.across,blur))
        rhs=slope_rhs(v[...,reach-depth:reach+depth+1],cfg)
        if cfg.attraction:
            rhs+=cfg.attraction*rim_match(v[...,reach-10:reach+11],known,cfg)
        move=cfg.damping*system.solve(rhs[m]-system.apply_bend(h[m]))
        h[m]+=move
        stats.append(dict(depth=depth,rms=float(np.sqrt(np.mean(move**2))),
                          peak=float(np.abs(h).max()),clipped=int(((h>hi)|(h<lo)).sum())))
        h=np.clip(h,lo,hi)
    return h,stats


@dataclass
class SurfaceField:
    base: np.ndarray
    normal: np.ndarray
    missing: np.ndarray
    raw: np.ndarray
    height: np.ndarray
    log: list

    def xyz(self):
        return self.base+self.normal*self.height[...,None]


def initialize(damaged,ct,origin):
    m=damaged[...,0]<0
    if box(m) is None or not np.all(damaged[m]==-1):
        raise ValueError("Expected interior rectangle")
    base=fill(damaged-origin,m)
    normal=normal_field(base,2.)
    if (np.linalg.norm(normal,axis=-1)<.99).any():
        raise ValueError("Degenerate initial normal")
    check_reach(base,base,RADIUS)
    margin=np.minimum(base,np.array(ct.shape[::-1])-1-base)
    if (margin<RADIUS*np.abs(normal)).any():
        raise ValueError("Insufficient volume margin")
    raw=rays(ct,base,normal,np.arange(-RADIUS,RADIUS+1))
    h,log=integrate(raw,m,np.zeros_like(m,dtype=float),COARSE,.7)
    return SurfaceField(base,normal,m,raw,h,log)


LONG_RADIUS=208


def extensions(field,origin):
    """Request one-sided wings where a neighborhood has displaced by over 40 voxels."""
    for side in (-1,1):
        use=(ndi.maximum_filter(side*field.height,size=13)>40.)&field.missing
        idx=np.nonzero(use)
        z=side*np.arange(RADIUS+1,LONG_RADIUS+1)
        for i in range(0,len(idx[0]),2048):
            where=tuple(c[i:i+2048] for c in idx)
            points=field.base[where][:,None,:]+origin+field.normal[where][:,None,:]*z[:,None]
            yield where,z,points.reshape(-1,3)


def explore(field,origin,sample_points):
    """Only samples present in the first band or the explicit ray extension may contribute."""
    t=LONG_RADIUS
    raw=np.full((*field.height.shape,2*t+1),np.nan,dtype=np.float32)
    raw[...,t-RADIUS:t+RADIUS+1]=field.raw
    hi=np.full_like(field.height,COARSE.cap)
    lo=-hi.copy()
    for (i,j),z,points in extensions(field,origin):
        raw[i[:,None],j[:,None],z+t]=sample_points(points).reshape(-1,len(z))
        if z[0]<0:
            lo[i,j]=-(t-16)
        else:
            hi[i,j]=t-16
    return raw,(lo,hi)


REFINE=Settings(COARSE.depths,4.,0.,192,.65,1.32,.018,2.,True,ridge=70.)


def expand(field,origin,get_samples):
    """If the first solve exhausted the band, refine with additional real CT samples."""
    if not any(s["clipped"] for s in field.log):
        return field.height,[]
    values,limits=explore(field,origin,get_samples)
    h,log=integrate(values,field.missing,field.height,REFINE,.4,limits)
    if not np.isfinite(h).all():
        raise ValueError("Invalid extended displacements")
    return h,log
