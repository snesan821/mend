"""CT band mode for large rectangular holes. Always requires human review."""
from __future__ import annotations

import numpy as np

from .band import BLOCK, RADIUS, Tiles, neighborhood
from .geometry import spacing
from .guard import review
from .large import expand, extensions, initialize, rays
from .polish import DEPTH, direction, refine
from .redistribute import distribute
from .solver import finish, rim_bend
from .surface import digest


def extra_tiles(volume, batches, arrays):
    keys = np.unique(np.concatenate(list(arrays)), axis=0)
    values, record = volume.read_tiles(keys)
    batches.append(record)
    return Tiles(keys, values).sample


def band_repair(damaged, volume, lo, hi, mask, record):
    """Register a height field, restore spacing, then refine along updated normals.

    The bounding box is only an address space. Every used interpolation stencil
    comes from the certified band or a separately gathered set of source tiles.
    """
    keys = np.argwhere(mask)+lo[::-1]//BLOCK
    values, source = volume.read_tiles(keys)
    batches = record["batches"] = [source]
    ct = np.zeros((hi-lo)[::-1], dtype=np.uint8)
    blocks = ct.reshape(tuple(i for n in ct.shape for i in (n//BLOCK,BLOCK)))
    blocks.transpose(0,2,4,1,3,5)[mask] = values
    del values, blocks

    field = initialize(damaged, ct, lo)
    m = field.missing
    step = spacing(damaged, ~m)
    diag = dict(mode="band", step=step, rim_bend=rim_bend(field.base,m),
                initial=field.log, profile_sha256=digest(field.raw))
    sampler = None
    if any(x["clipped"] for x in field.log):
        sampler = extra_tiles(volume, batches, (neighborhood(pts) for _,_,pts in extensions(field,lo)))
    h, log = expand(field, lo, sampler)
    del sampler
    diag["extension"] = log
    p = distribute(field.base+field.normal*h[...,None], m, diag)
    # The two stages exchange standard float32 absolute mesh coordinates.
    p = (p+lo).astype(np.float32)-lo
    n = direction(p)
    depths = np.arange(-DEPTH,DEPTH+1)
    raw = rays(ct, p, n, depths)
    far = np.linalg.norm(p-field.base,axis=-1)+DEPTH+np.sqrt(3) > RADIUS
    if far.any():
        pts = p[far][:,None,:]+lo+n[far][:,None,:]*depths[:,None]
        flat = pts.reshape(-1,3)
        sampler = extra_tiles(volume, batches, [neighborhood(flat)])
        raw[far] = sampler(flat).reshape(-1,len(depths))
    q, polish = refine(p,m,n,raw)
    diag.update(polish=polish, refinement_sha256=digest(raw),
                shift_max=float(np.abs(h[m]).max()), shift_rms=float(np.sqrt(np.mean(h[m]**2))),
                last_rms=polish[-1]["rms"],
                clip_fraction=max(x["clipped"] for x in (log or field.log)+polish)/int(m.sum()))
    # Evaluate a local support diagnostic on the same rays as the final solve.
    # The additional shift is bounded by 4 voxels, so center ±6 is in the saved range.
    from .registration import profiles
    delta = np.sum((q-p)*n, axis=-1)
    stack = profiles(raw, delta, 6)
    diag["contrast"] = float(np.median(np.std(stack[m],axis=1)))
    return review(finish(damaged,lo,q,m,diag,["large-gap"],stack), damaged, ct, lo)
