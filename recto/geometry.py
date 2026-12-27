"""Numerics on a regular surface grid. xyz vectors are always in scan-voxel units."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy import sparse
from scipy.sparse.linalg import splu


def unit(v):
    return v / np.maximum(1e-12,np.linalg.norm(v,axis=-1,keepdims=True))


def normal_field(mesh, sigma):
    a = ndi.gaussian_filter(mesh, (sigma,sigma,0), mode="nearest")
    dy, dx = np.gradient(a, axis=(0,1))
    return unit(np.cross(dx,dy))


def spacing(mesh, observed):
    sizes=[]
    for axis in (0,1):
        a=np.moveaxis(mesh,axis,0)
        ok=np.moveaxis(observed,axis,0)
        sizes.append(np.linalg.norm(np.diff(a,axis=0)[ok[1:]&ok[:-1]],axis=-1))
    sizes=np.concatenate(sizes)
    return float(np.median(sizes)) if len(sizes) else float("nan")


def usable_spacing(mesh, observed):
    """The grid spacing, or one clear line when there is none."""
    step=spacing(mesh,observed)
    if not (np.isfinite(step) and step>0):
        raise ValueError("No usable grid. Neighboring points are missing or lie at the same place")
    return step


def laplacian(shape):
    def difference(n):
        return sparse.diags([-1.,2.,-1.],[-1,0,1],shape=(n,n),format="csr")
    return sparse.kronsum(difference(shape[1]),difference(shape[0]),format="csr")


def interpolate(mesh, missing, tension=0.0):
    """Minimize grid curvature plus tension with all known nodes fixed."""
    L=laplacian(missing.shape)
    m=missing.ravel()
    A=L if np.isinf(tension) else L @ L + tension*L
    rhs=-(A[m][:,~m] @ mesh[~missing])
    base=mesh.astype(np.float64)
    base[missing]=splu(A[m][:,m].tocsc()).solve(rhs)
    return base


def sample(ct, xyz):
    """Trilinear sample of local positions. Caller supplies finite positions."""
    if hasattr(ct,"sample"):
        return ct.sample(xyz)      # recto.volume.Blocks
    return ndi.map_coordinates(ct,np.moveaxis(xyz,-1,0)[::-1],
                               output=np.float32,order=1,mode="nearest")


def upsample(image, step, order=3):
    if step==1:
        return image.copy()
    h,w=image.shape[:2]
    grid=np.mgrid[:step*(h-1)+1,:step*(w-1)+1]/step
    def interp(a):
        return ndi.map_coordinates(a,grid,order=order,mode='mirror')
    if image.ndim==2:
        return interp(image)
    return np.stack([interp(a) for a in np.moveaxis(image,-1,0)],axis=-1)


def bridge(mesh, missing):
    """Harmonic values at missing nodes, with free outer boundaries.

    Used only as stand-in geometry for other gaps in a repair window. The
    values never count as observations and are never written.
    """
    h,w=missing.shape
    index=np.arange(h*w).reshape(h,w)
    a=np.concatenate([index[:-1].ravel(),index[:,:-1].ravel()])
    b=np.concatenate([index[1:].ravel(),index[:,1:].ravel()])
    links=sparse.coo_matrix((np.ones(2*len(a)),(np.r_[a,b],np.r_[b,a])),shape=(h*w,h*w)).tocsr()
    L=sparse.diags(np.asarray(links.sum(1)).ravel(),format="csr")-links
    m=missing.ravel()
    out=mesh.astype(np.float64)
    out[missing]=splu(L[m][:,m].tocsc()).solve(-(L[m][:,~m] @ mesh[~missing].astype(np.float64)))
    return out


def extend(mesh, missing):
    """Values at missing nodes that carry the slope of the known ones on, also past the last of them.

    Least squares on the second differences. Between two sides this is close to the smooth fill.
    Beyond a strip of known points it goes straight on, where `bridge` would stop dead.
    """
    h,w=missing.shape
    index=np.arange(h*w).reshape(h,w)
    rows=[]
    for a,b,c in ((index[:-2],index[1:-1],index[2:]),(index[:,:-2],index[:,1:-1],index[:,2:])):
        rows.append(((a,1.),(b,-2.),(c,1.)))
    a,b,c,d=index[:-1,:-1],index[:-1,1:],index[1:,:-1],index[1:,1:]
    r=np.sqrt(2.)
    rows.append(((a,r),(b,-r),(c,-r),(d,r)))
    parts,at=[],0
    for terms in rows:
        n=terms[0][0].size
        for k,v in terms:
            parts.append((np.arange(at,at+n),k.ravel(),np.full(n,v)))
        at+=n
    i,j,v=(np.concatenate(q) for q in zip(*parts))
    D=sparse.coo_matrix((v,(i,j)),shape=(at,h*w)).tocsc()
    m=missing.ravel()
    A=D[:,m]
    out=mesh.astype(np.float64)
    # The small pull only decides cases the known points leave open, such as a single known line.
    out[missing]=splu((A.T@A+1e-9*sparse.eye(int(m.sum()))).tocsc()).solve(-(A.T@(D[:,~m]@mesh[~missing].astype(np.float64))))
    return out
