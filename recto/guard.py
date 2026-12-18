"""Evidence on measured rim vertices and internal consistency of mesh edits.

A score can warn that a volume and its mesh may disagree. It cannot establish
the identity of a scan, the intended sheet, or that a hole should be filled.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .geometry import sample, unit
from .solver import estimate, interior


def rim_evidence(ct, d, origin):
    """Check only visible, unmodified vertices with four measured neighbors."""
    m = d[...,0] < 0
    ok = interior(m) & (ndi.distance_transform_edt(~m)>1.)
    if not np.any(ok):
        raise ValueError("Missing intact rim stencils")
    p = d-np.asarray(origin,dtype=float)
    y,x = np.gradient(p,axis=(0,1))
    n = unit(np.cross(x[ok],y[ok]))
    u = unit(x[ok])
    v = np.cross(n,u)
    pts = p[ok]
    if np.min(np.minimum(pts,np.asarray(ct.shape[::-1])-1-pts)) < 10:
        raise ValueError("Short CT margin at rim")
    ray = pts[:,None,:] + np.arange(-10,11)[None,:,None]*n[:,None,:]
    raw = sample(ct,ray).astype(float)

    # Dominant orientation of the local 3D structure tensor. Downweight weak
    # contrast and pairs of nearly equal eigenvalues, both directionally ambiguous.
    centers = ray[:,3:-3:2]
    def diff(axis):
        offset = axis[:,None,:]*1.6
        return (sample(ct,centers+offset)-sample(ct,centers-offset)).astype(float)
    g = np.stack([diff(axis) for axis in (n,u,v)],axis=-1)
    eig,vec = np.linalg.eigh(g.transpose(0,2,1)@g)
    orientation = np.mean(np.square(vec[:,0,-1])*(eig[:,2]-eig[:,1])/(eig[:,2]+200.))

    # A radial material profile shared by a substantial part of the rim gives
    # a larger amplitude after averaging the centered, normalized differences.
    def consistency(profiles):
        a = profiles-profiles.mean(-1,keepdims=True)
        return np.std((a/(profiles.std(-1,keepdims=True)+3.)).mean(0))
    smoothed = ndi.uniform_filter1d(raw,3,axis=-1)
    grad = smoothed[:,2:]-smoothed[:,:-2]
    coherence = .5*(consistency(grad)+consistency(grad[:,4:-4]))
    return dict(rim_orientation=float(orientation),rim_coherence=float(coherence),
                rim_stencils=int(ok.sum()))


def weak_frame(metrics):
    """Descriptive thresholds from development data, conditional on grid spacing."""
    a = metrics["rim_orientation"]
    c = metrics["rim_coherence"]
    if metrics["step"] >= 12:
        return a < .4 or (a < .51 and c < .09)
    return a < .32 or c < .16


def neighbors(points, m):
    """Compare triangle normals across all shared edges, including between quads."""
    a,b,c,d = points[:-1,:-1],points[:-1,1:],points[1:,:-1],points[1:,1:]
    u,v = unit(np.cross(b-a,c-a)),unit(np.cross(c-d,b-d))
    f = m[:-1,:-1] | m[:-1,1:] | m[1:,:-1]
    g = m[1:,1:] | m[:-1,1:] | m[1:,:-1]
    dot = lambda x,y: np.sum(x*y,axis=-1).ravel()
    values = np.concatenate((dot(u,v),dot(v[:-1],u[1:]),dot(v[:,:-1],u[:,1:])))
    touched = np.concatenate(((f|g).ravel(),(g[:-1]|f[1:]).ravel(),(g[:,:-1]|f[:,1:]).ravel()))
    return dict(adjacent_min_cos=float(values[touched].min(initial=1.)),
                opposite_edges=int(np.sum(values[touched]<=0)),
                rim_opposite_edges=int(np.sum(values[~touched]<=0)))


def review(proposal, d, ct, lo):
    data = proposal.metrics
    data.update(neighbors(proposal.points.astype(float),d[...,0]<0))
    if data["opposite_edges"] and "distortion" not in proposal.flags:
        proposal.flags.append("distortion")
    if data["rim_opposite_edges"]:
        proposal.flags.append("folded-rim")
    try:
        data.update(rim_evidence(ct,d,lo))
    except ValueError:
        proposal.flags.append("inadequate-rim")
    else:
        if weak_frame(data):
            proposal.flags.append("check-frame")
    return proposal


def propose(d,ct,lo):
    return review(estimate(d,ct,lo),d,ct,lo)
