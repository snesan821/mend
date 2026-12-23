"""Select raw blocks near a predicted surface, without consulting hidden coordinates."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .geometry import interpolate
from .volume import MAX_SCAN, READING

BLOCK = 16
RADIUS = 104
MAX_TILES = (MAX_SCAN-READING)//BLOCK**3     # the whole box is held in memory


def layout(damaged, *, xy=False):
    """Return XYZ limits and a ZYX block mask with a guaranteed sampling radius."""
    missing = damaged[..., 0] == -1
    if not missing.any() or not np.all(damaged[missing] == -1):
        raise ValueError("Expect a damaged surface")
    q = interpolate(damaged, missing)
    if not np.isfinite(q).all():
        raise ValueError("Invalid initial surface")
    anchors = q.reshape(-1,3)
    lo = np.floor((anchors.min(0)-RADIUS)/BLOCK).astype(int)
    hi = np.ceil((anchors.max(0)+RADIUS+1)/BLOCK).astype(int)
    shape = tuple((hi-lo)[::-1])
    if max(shape) > 144 or np.prod(shape) > MAX_TILES:
        raise ValueError("Band exceeds memory budget")
    # A 16³ block that intersects any radius-R sphere is at most half
    # the block diagonal farther from the corresponding node at its center.
    centers = (np.indices(shape).reshape(3,-1)[::-1].T+lo)*BLOCK+(BLOCK-1)/2
    limit = RADIUS + np.sqrt(3)*(BLOCK-1)/2
    d, _ = cKDTree(anchors).query(centers, distance_upper_bound=limit+1e-6, workers=1)
    mask = np.isfinite(d).reshape(shape)
    if xy:
        plane = int(round(float(np.median(q[missing,2]))))
        mask[plane//BLOCK-lo[2]] = True
    return lo*BLOCK,hi*BLOCK,mask


def check_reach(base, dense, radius):
    """Prove every trilinear stencil lies in the band using the triangle inequality."""
    gap = cKDTree(base.reshape(-1,3)).query(dense.reshape(-1,3),workers=1)[0].max()
    if not np.isfinite(gap) or gap+radius+np.sqrt(3)>RADIUS:
        raise ValueError("Requested displacement outside the saved band")
    return float(gap)


def neighborhood(points):
    """Block coordinates (ZYX) needed for exact linear interpolation of XYZ points."""
    low=np.floor(points).astype(np.int32)
    idx=low//BLOCK
    cross=(low%BLOCK)==BLOCK-1
    start=idx.min(0)
    extent=idx.max(0)-start+2
    if np.any(extent>200):
        raise ValueError("Block span too large")
    mask=np.zeros(extent,bool)
    mask[tuple((idx-start).T)]=True
    for offset in np.ndindex(2,2,2):
        if not any(offset):
            continue
        subset=cross[:,np.array(offset,bool)].all(axis=1)
        mask[tuple((idx[subset]-start+offset).T)]=True
    return (np.argwhere(mask)+start)[:,::-1]


class Tiles:
    """Gather trilinear samples across tile seams. Unavailable voxels are an error."""
    def __init__(self,keys,values):
        if not len(keys) or keys.shape!=(len(values),3) or values.shape[1:]!=(BLOCK,)*3:
            raise ValueError("Corrupt block array")
        self.lo=keys.min(0)
        shape=keys.max(0)-self.lo+1
        if np.any(shape>200):
            raise ValueError("Block span too large")
        self.index=np.full(shape,-1,dtype=np.int32)
        self.index[tuple((keys-self.lo).T)]=np.arange(len(keys))
        self.vox=values

    def sample(self,points):
        a=points[:,::-1]-self.lo*BLOCK
        b=np.floor(a).astype(np.int32)
        if b.min()<0 or np.any(b.max(0)+1>=np.asarray(self.index.shape)*BLOCK):
            raise ValueError("Samples outside available blocks")
        f=a-b
        out=np.zeros(len(points))
        for corner in np.ndindex(2,2,2):
            ijk=b+np.asarray(corner,dtype=np.int32)
            idx=self.index[tuple((ijk//BLOCK).T)]
            if np.any(idx<0):
                raise ValueError("Sampling an absent block")
            values=self.vox[(idx,*(ijk%BLOCK).T)]
            w=np.prod(np.where(corner,f,1-f),axis=1)
            out+=w*values
        return out.astype(np.float32)
