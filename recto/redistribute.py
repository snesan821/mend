"""Redistribute grid points on the recovered surface without extrapolating the rim."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse.linalg import splu

from .geometry import laplacian,spacing
from .plate import Clamped,box,stencil,transform,restrictions


def systems(m,stiffness):
    """Poisson interpolation of a local metric, and a regularized gradient solve."""
    shape=box(m)
    if shape:
        y,_=restrictions(shape[0])
        x,_=restrictions(shape[1])
        denom=y[:,None]+x
        def harmonic(rhs):
            value=transform(rhs.reshape(*shape,-1))/denom[...,None]
            return transform(value).reshape(rhs.shape)
        solve=Clamped(shape,stiffness,gradient=1.).solve
    else:
        L=laplacian(m.shape)
        mask=m.ravel()
        D=L[mask][:,mask].tocsc()
        harmonic=splu(D).solve
        solve=splu((D+stiffness*(L@L)[mask][:,mask]).tocsc()).solve
    return harmonic,solve


def rim_irregularity(q,m,step):
    lengths=[]
    for axis in (0,1):
        ok=~np.moveaxis(m,axis,0)
        p=np.moveaxis(q,axis,0)
        lengths.append(np.linalg.norm(np.diff(p,axis=0)[ok[1:]&ok[:-1]],axis=-1))
    return float(np.std(np.concatenate(lengths))/step)


def strain(q,step):
    """Components of (J'J)^(-1/2) minus identity, in nominal grid units."""
    a=ndi.gaussian_filter(q,(.8,.8,0.),mode="nearest")
    y,x=np.gradient(a,axis=(0,1))
    u=(y*y).sum(-1)/step**2
    v=(x*x).sum(-1)/step**2
    w=(y*x).sum(-1)/step**2
    det=np.sqrt(np.maximum(u*v-w*w,1e-4))
    k=1/(det*np.sqrt(u+v+2*det))
    return np.stack([k*(v+det)-1,k*(u+det)-1,-1.4*w*k],axis=-1)


def min_determinant(uv):
    r,s,t,u=uv[:-1,:-1],uv[:-1,1:],uv[1:,:-1],uv[1:,1:]
    def det(a,b):
        return a[...,0]*b[...,1]-a[...,1]*b[...,0]
    return float(min(det(t-r,s-r).min(),det(s-u,t-u).min()))


def distribute(q,m,diag,passes=3):
    """Project the local stretching correction onto a smooth, rim-fixed change of parameters."""
    q=q.astype(np.float64)
    step=spacing(q,~m)
    scatter=rim_irregularity(q,m,step)
    diag.update(rim_scatter=scatter,redistributions=0)
    if scatter>.10 or m.sum()<4:
        return q
    extension,solve=systems(m,6.)
    lattice=np.moveaxis(np.indices(m.shape,dtype=float),0,2)
    distance=ndi.distance_transform_edt(m)[m]
    for i in range(passes):
        need=strain(q,step)
        observed=need.copy()
        observed[m]=0.
        need[m]-=extension(-stencil(observed)[m])
        a,d,b=np.moveaxis(np.clip(need,-.24,.24),-1,0)
        rhs=-np.stack([np.gradient(a,axis=0)+np.gradient(b,axis=1),
                       np.gradient(d,axis=1)+np.gradient(b,axis=0)],axis=-1)
        shift=solve(rhs[m])*(1.31 if i==0 else 1.05)
        if not np.isfinite(shift).all():
            break
        # A displacement shorter than the distance to the nearest known node
        # stays inside the grid. Check the oriented map on both cell triangles.
        factor=min(1.,float(np.min(.65*distance/np.maximum(1e-12,np.linalg.norm(shift,axis=1)))))
        uv=lattice.copy()
        while factor>=.125:
            uv[m]=lattice[m]+factor*shift
            det=min_determinant(uv)
            if det>=.5:
                break
            factor*=.5
        else:
            break
        diag["redistributions"]+=1
        diag["min_map_det"]=min(diag.get("min_map_det",1.),det)
        coords=uv[m].T
        for axis in range(3):
            q[m,axis]=ndi.map_coordinates(q[...,axis],coords,order=3,mode="mirror")
    return q
