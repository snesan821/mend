"""Matched flattened CT projections for the two local alternatives in review.svg."""
from __future__ import annotations

import base64
from html import escape

import imagecodecs
import numpy as np
from scipy import ndimage as ndi

from . import DISPLAY_NAME
from .sections import scale
from recto.surface import digest

DEPTHS = (-1, 0, 1)
MAX_SIDE = 1024


def chart(xyz, missing):
    """Use the visible edges only to choose a common chart sampling rate."""
    if (missing.dtype != bool or missing.ndim != 2 or min(missing.shape) < 3 or
            xyz.shape != (*missing.shape, 3) or not missing.any() or missing.all()):
        raise ValueError("Expected one local grid and a nonempty repair mask")
    lengths = []
    for k in (0, 1):
        holes = np.moveaxis(missing, k, 0)
        edges = np.diff(np.moveaxis(xyz.astype(float), k, 0), axis=0)
        good = ~(holes[1:] | holes[:-1])
        if not good.any():
            raise ValueError("Missing intact edges for texture scale")
        lengths.append(float(np.median(np.linalg.norm(edges[good], axis=1))))
    if not np.isfinite(lengths).all() or min(lengths) <= 0:
        raise ValueError("Degenerate texture scale")
    span = np.array(lengths)*(np.array(missing.shape)-1)
    rescale = max(1., float(span.max())/(MAX_SIDE-1))
    dims = np.clip(np.round(span/rescale).astype(int)+1, 2, MAX_SIDE)
    axes = [np.linspace(0, n-1, k) for n, k in zip(missing.shape, dims)]
    return axes, np.asarray(lengths)


def through(array, ij):
    return ndi.map_coordinates(array, ij, order=1, mode="constant", cval=0.,
                               output="f8", prefilter=False)


def unit(field):
    length = np.linalg.norm(field, axis=-1)
    return field/np.maximum(1e-12, length)[..., None]


def sample(xyz, ct, origin, axes, valid=None):
    """Trilinear CT, centered along bilinearly interpolated unit mesh normals."""
    p = xyz.astype(float) - np.asarray(origin, dtype=float)
    if p.ndim != 3 or p.shape[2] != 3 or not np.isfinite(p).all():
        raise ValueError("Texture requires a complete, finite surface")
    if (ct.ndim != 3 or ct.dtype != np.uint8 or
            (valid is not None and (valid.shape != ct.shape or valid.dtype != bool))):
        raise ValueError("Expected uint8 ZYX and a matching optional CT support mask")
    row, col = np.gradient(p, axis=(0, 1))
    normals = unit(np.cross(col, row))
    gray = np.zeros(tuple(map(len, axes)), np.float32)
    active = np.zeros_like(gray, bool)
    extent = np.array(ct.shape[::-1])-1
    for y in range(0, len(gray), 64):
        slab = slice(y, y+64)
        ij = np.meshgrid(axes[0][slab], axes[1], indexing="ij")

        def fields(v):
            return np.stack([through(v[..., j], ij) for j in range(3)], axis=2)

        centers, n = fields(p), fields(normals)
        keep = np.linalg.norm(n, axis=-1) > 1e-7
        n = unit(n)
        for offset in DEPTHS:
            points = centers+n*offset
            keep &= ((points >= 0) & (points <= extent)).all(axis=-1)
            zyx = np.moveaxis(points[..., ::-1], -1, 0)
            gray[slab] += through(ct, zyx)/len(DEPTHS)
            if valid is not None:
                # A single missing contributor to a trilinear sample invalidates it.
                low = np.floor(zyx).astype(int)
                high = np.ceil(zyx).astype(int)
                for corner in np.ndindex(2, 2, 2):
                    coords = tuple(np.clip((high if c else low)[k], 0, ct.shape[k]-1)
                                   for k, c in enumerate(corner))
                    keep &= valid[coords]
        active[slab] = keep
    gray[~active] = 0
    return gray, active


def compare(box, xyz, baseline, missing, valid=None):
    if xyz.shape != baseline.shape or not np.array_equal(xyz[~missing], baseline[~missing]):
        raise ValueError("Texture comparison requires the same observed points")
    ct, origin = box
    axes, lengths = chart(xyz, missing)
    values = [sample(q, ct, origin, axes, valid) for q in (xyz, baseline)]
    (a, ok), (b, other) = values
    # Normals at immediate neighbors also use proposed coordinates. Blank these
    # as well as the hole in the first panel, before deriving the shared scale.
    edited = ndi.binary_dilation(missing, structure=ndi.generate_binary_structure(2, 1))
    ij = np.meshgrid(*axes, indexing="ij")
    outside = through(edited, ij) == 0
    if not np.array_equal(ok[outside], other[outside]) or not np.array_equal(a[outside], b[outside]):
        raise ValueError("Changed texture in the fully observed region")
    seen = outside & ok
    if not seen.any():
        raise ValueError("No shared visible CT for texture scale")
    lo, hi = np.rint(np.quantile(a[seen], [.01, .995])).astype(int)
    if hi <= lo:
        lo, hi = 0, 255
    stats = dict(shape=list(a.shape), offsets_voxels=list(DEPTHS), window=[int(lo), int(hi)],
                 step_rc_voxels=lengths.tolist(), nominal_span_rc_voxels=((np.array(missing.shape)-1)*lengths).tolist(),
                 visible_pixels=int(seen.sum()), changed_support=int((~outside).sum()),
                 mend_unsupported=int((~ok).sum()), biharmonic_unsupported=int((~other).sum()),
                 common_pixels=int((ok & other).sum()), mask_sha256=digest(missing))
    return [(a, seen), *values], stats


def colors(gray, support, window):
    lo, hi = window
    u = np.rint((gray.astype(float)-lo)*255/(hi-lo)).clip(0, 255).astype("u1")
    rgb = np.repeat(u[..., None], 3, axis=2)
    rgb[~support] = [24, 68, 83]
    return rgb


def render(images, stats, pitch=None, source=None, origin_rc=(0, 0)):
    """Static image triptych with a shared contrast range and chart frame."""
    h, w = stats["shape"]
    height, width = stats["nominal_span_rc_voxels"]
    factor = min(528./width, 612./height)
    dw, dh = width*factor, height*factor
    foot = dh+194
    bottom = foot+133
    pieces = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
              f'width="1712" height="{bottom:.2f}" viewBox="0 0 1712 {bottom:.2f}" '
              'font-family="DejaVu Sans,sans-serif"><title>Flattened CT comparison</title>',
              '<rect width="100%" height="100%" fill="#f7f7f2"/>']

    def text(x, y, value, size=18, weight="normal", fill="#213b3f", anchor="start"):
        pieces.append(f'<text x="{x}" y="{y:.2f}" fill="{fill}" font-size="{size}" '
                      f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(value))}</text>')

    text(36, 46, DISPLAY_NAME+"   /   Flattened surface comparison", 28, "bold")
    r, c = origin_rc
    scan = source.get("scan", "Local volume") if source else "Local volume"
    text(1676, 45, scan, 20, "bold", anchor="end")
    low, high = stats["window"]
    text(36, 82, f"From row {r}, column {c}   ·   {w} × {h} samples   ·   Common contrast {low}–{high} of 255")
    text(1676, 82, "Columns →     Rows ↓", anchor="end")
    titles = ("Visible support", DISPLAY_NAME+" proposal", "Biharmonic interpolation")
    for k, ((gray, ok), title) in enumerate(zip(images, titles, strict=True)):
        x = 36+556*k
        text(x, 129, title, 21, "bold")
        png = imagecodecs.png_encode(colors(gray, ok, stats["window"]))
        raw = base64.b64encode(png).decode("ascii")
        pieces.append(f'<image x="{x+(528-dw)/2:.3f}" y="151" width="{dw:.3f}" height="{dh:.3f}" '
                      f'preserveAspectRatio="none" xlink:href="data:image/png;base64,{raw}"/>')
        text(x, foot-9, f"{int(ok.sum()):,} of {w*h:,} samples shown", 17)
    n, unit_label = scale(width, pitch)
    # For very narrow charts the integer fallback in scale() can be zero.
    if width >= 4 and n > 0:
        left = 36
        pieces.append(f'<path d="M{left} {foot+25:.2f}h{n*factor:.3f}" stroke="#213b3f" stroke-width="4"/>')
        text(left+n*factor+12, foot+31, unit_label+" nominal", 17)
    text(592, foot+31, "Each pixel averages three CT samples along the normal, one voxel apart.", 17)
    pieces.append(f'<rect x="36" y="{foot+54:.2f}" width="18" height="18" fill="#184453"/>')
    text(65, foot+69, "Blue means unavailable. The left view also hides every sample whose position or normal uses proposed points.", 18)
    text(36, foot+104, "Check fiber continuity against review.svg. Local scale can vary across the grid. A smooth texture cannot establish sheet identity.", 17)
    pieces.append("</svg>\n")
    return "".join(pieces)
