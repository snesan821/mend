"""An exact clamped grid solve using sine transforms and a small boundary correction.

For a rectangular free set M let D be the five-point Dirichlet Laplacian
restricted to M. The principal submatrix of L² is D² + UU', where U inserts
the four inner edges. The four corners appear twice, once for each neighbor
outside M. Dropping UU' changes the boundary condition. Diagonalize D via
the type-I sine transform, then restore precisely this term with Woodbury.
"""
from __future__ import annotations

import numpy as np
from scipy.fft import dstn
from scipy.linalg import cho_factor, cho_solve


def box(mask):
    i,j=np.where(mask)
    if not len(i):
        return None
    shape=int(i.max()-i.min()+1),int(j.max()-j.min()+1)
    return shape if shape[0]*shape[1]==len(i) else None


def transform(x):
    return dstn(x,type=1,norm="ortho",axes=(0,1),workers=1)


def restrictions(n):
    theta=np.arange(1,n+1)*np.pi/(n+1)
    first=np.sin(theta)*np.sqrt(2./(n+1))
    last=first.copy()
    last[1::2]*=-1
    return 4*np.sin(.5*theta)**2, (first,last)


def boundary_inverse(weights, y, x):
    """Edge-to-edge Green's function of the uncorrected solve, in spatial order."""
    h,w=weights.shape
    # Equal-axis blocks factor as S diag(d) S. Adjacent sides need a 2D transform.
    out=np.empty((2*(h+w),)*2)
    for start,n,a,f in ((0,w,weights,y),(2*w,h,weights.T,x)):
        same=transform(np.diag((f[0]*f[0])@a))
        other=transform(np.diag((f[0]*f[1])@a))
        for i in range(2):
            for j in range(2):
                r=start+i*n
                c=start+j*n
                out[r:r+n,c:c+n]=same if i==j else other
    for i in range(2):
        for j in range(2):
            r=i*w
            c=2*w+j*h
            a=transform((weights*y[i][:,None]*x[j]).T)
            out[r:r+w,c:c+h]=a
            out[c:c+h,r:r+w]=a.T
    return out


def stencil(u):
    result=4.*u
    result[1:]-=u[:-1]
    result[:-1]-=u[1:]
    result[:,1:]-=u[:,:-1]
    result[:,:-1]-=u[:,1:]
    return result


class Clamped:
    """Factor once, solve a vector of hidden values or n-XYZ right-hand sides."""
    def __init__(self,shape,bending=1.,gradient=0.,pull=0.):
        h,w=shape
        if min(h,w)<1 or h+w>2400 or bending<=0 or min(gradient,pull)<0:
            raise ValueError("Unsupported plate operator")
        self.shape=(h,w)
        self.bending=bending
        y,fy=restrictions(h)
        x,fx=restrictions(w)
        e=y[:,None]+x
        self.weights=1./(e*(bending*e+gradient)+pull)
        core=boundary_inverse(self.weights,fy,fx)
        core[np.diag_indices(len(core))]+=1./bending
        self.fact=cho_factor(core,lower=True,overwrite_a=True)

    def apply_bend(self,rhs):
        u=rhs.reshape((*self.shape,*rhs.shape[1:]))
        a=stencil(stencil(u))
        a[0]+=u[0]
        a[-1]+=u[-1]
        a[:,0]+=u[:,0]
        a[:,-1]+=u[:,-1]
        return self.bending*a.reshape(rhs.shape)

    def solve(self,rhs):
        h,w=self.shape
        f=np.asarray(rhs,dtype=np.float64).reshape(h,w,-1)
        def base(r):
            return transform(self.weights[...,None]*transform(r))
        g=base(f)
        b=np.concatenate([g[0],g[-1],g[:,0],g[:,-1]],axis=0)
        edge=cho_solve(self.fact,b)
        fix=np.zeros_like(f)
        fix[0]=edge[:w]
        fix[-1]+=edge[w:2*w]
        fix[:,0]+=edge[2*w:2*w+h]
        fix[:,-1]+=edge[2*w+h:]
        return (g-base(fix)).reshape(rhs.shape)


def fill(mesh,missing):
    """Minimum squared discrete Laplacian. The caller supplies an interior rectangle."""
    shape=box(missing)
    if shape is None:
        raise ValueError("Expected one rectangular gap")
    p=mesh.astype(np.float64)
    p[missing]=0.
    rhs=-stencil(stencil(p))[missing]
    # Iterative refinement stabilizes the fourth-order solve on large rectangles.
    factor=Clamped(shape)
    q=factor.solve(rhs)
    q+=factor.solve(rhs-factor.apply_bend(q))
    p[missing]=q
    return p
