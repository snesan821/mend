"""Local diagnostic from two raw CT cuts and exact piecewise-linear mesh intersections."""
from __future__ import annotations

import base64
from html import escape

import numpy as np

from . import DISPLAY_NAME

COLORS = ("#42e4e3", "#ffcd48", "#ff7384")
LABELS = ("Observed", "Proposed", "Review")
AXES = "XYZ"


class Capture:
    """Hold one existing array until the optional review figure has been encoded."""
    def __init__(self, source):
        self.source = source
        self.box = None

    def __getattr__(self, key):
        return getattr(self.source, key)

    def read_blocks(self, lo, hi, keys):
        raise ValueError("The scan box is too large for --sections")

    def read(self, lo, hi):
        if self.box is not None:
            raise ValueError("Choose one local gap for sections")
        a, record = self.source.read(lo, hi)
        self.box = a, np.asarray(lo)
        return a, record


def segments(xyz, labels, axis, level):
    """Cut the 00–11 triangulation. A triangle inherits its highest review priority."""
    h, w = labels.shape
    if xyz.shape != (h,w,3) or not np.isfinite(xyz).all() or xyz.min() < 0:
        raise ValueError("A section requires a fully populated local mesh")
    q = np.arange(h*w).reshape(h,w)[:-1,:-1].ravel()[:,None]
    faces = np.vstack([q+[0,1,w+1], q+[0,w+1,w]])
    a = xyz.reshape(-1,3)[faces].astype(float)
    b = np.roll(a, -1, axis=1)
    hit = (a[...,axis] < level) != (b[...,axis] < level)
    left, right = a[hit], b[hit]
    weight = (level-left[:,axis])/(right[:,axis]-left[:,axis])
    pairs = (left+weight[:,None]*(right-left)).reshape(-1,2,3)
    active = np.flatnonzero(hit.any(1))
    marks = labels.ravel()[faces[active]].max(axis=1)
    ok = np.linalg.norm(pairs[:,1]-pairs[:,0],axis=-1)>1.e-8
    return np.delete(pairs[ok],axis,axis=-1), marks[ok]


def window(size, center, extent):
    length = min(int(size),int(extent))
    a = max(0,min(int(size)-length,int(center)-length//2))
    return slice(a,a+length)


def cut(ct, origin, xyz, labels, target, axis):
    """Display at most 448 by 448 voxels, centered where the requested node lies."""
    point = np.rint(target).astype(int)
    t = point-origin
    if np.any(t<0) or np.any(t>=np.array(ct.shape[::-1])):
        raise ValueError("The requested vertex lies outside the available CT")
    u,v = [j for j in range(3) if j!=axis]
    a = window(ct.shape[2-u],t[u],448)
    b = window(ct.shape[2-v],t[v],448)
    img = np.take(ct,t[axis],axis=2-axis)[b,a]
    xy, marks = segments(xyz,labels,axis,point[axis])
    offset = np.array([origin[u]+a.start,origin[v]+b.start])
    # The TIFF coordinate of voxel (0,0) is its center, not its upper left corner.
    return img,xy-offset+.5,marks,point[axis],offset


def scale(width, pitch):
    if pitch:
        for mm in (1.,.5,.25,.1,.05):
            if mm*1000/pitch <= width*.63:
                return mm*1000/pitch, f"{mm:g} mm"
    n = max(1,min(50,width//3))
    return n, f"{n} voxels"


def baseline(original, changed, proposal, origin):
    """Fit the damaged grid using visible XYZ only. No CT values or proposed points enter the fit."""
    from recto.geometry import interpolate
    from recto.surface import digest
    mask = original[...,0] < 0
    if not np.any(mask) or not np.array_equal(mask, changed):
        raise ValueError("The comparison needs one fully proposed local gap")
    if not np.array_equal(original[~mask],proposal[~mask]):
        raise ValueError("The proposal changed an observed point")
    reference = (interpolate(original-origin, mask)+origin).astype("f4")
    if not np.isfinite(reference).all() or np.any(reference < 0):
        raise ValueError("Interpolation left the scan coordinate system")
    delta = np.linalg.norm(reference[mask].astype(float)-proposal[mask],axis=-1)
    info = dict(method="biharmonic", unit="scan voxels", measure="Euclidean disagreement",
                count=int(delta.size), mean=float(delta.mean()), maximum=float(delta.max()),
                proposed_sha256=digest(proposal[mask]), biharmonic_sha256=digest(reference[mask]))
    return reference, info


def render(box, xyz, changed, suspect, node, pitch=None, origin_rc=(0,0), source=None, comparison=None):
    """Self-contained static SVG with grayscale scan samples and clipped vector lines."""
    import imagecodecs
    ct, origin = box
    if not changed[node] or not np.all(suspect<=changed):
        raise ValueError("The selected gap must have a proposal before review")
    labels = changed.astype("u1")+suspect.astype("u1")
    i,j = node
    normal = np.cross(xyz[i+1,j]-xyz[i-1,j],xyz[i,j+1]-xyz[i,j-1])
    axes = (2,int(np.argmin(np.abs(normal[:2]))))
    sections = [cut(ct,origin,xyz,labels,xyz[node],ax) for ax in axes]
    sides = 2 if comparison is None else 3
    width = 1378+666*(sides-2)
    values = np.concatenate([q[0].ravel() for q in sections])
    lo,hi = np.rint(np.quantile(values,[.01,.995])).astype(int)
    if hi<=lo:
        lo,hi = 0,255
    body = []
    add = body.append
    def text(x,y,value,size=19,color="#243438",weight="normal"):
        add(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}">{escape(str(value))}</text>')
    def rule(x,y,w,color,thick=4):
        add(f'<path d="M{x} {y}h{w:.3f}" stroke="{color}" stroke-width="{thick}"/>')
    text(36,46,DISPLAY_NAME+"   /   CT sections",29,weight="bold")
    text(36,81,f"Row {i+origin_rc[0]}   ·   Column {j+origin_rc[1]}   ·   Shared window {lo}–{hi} of 255",18)
    for k,(label,color) in enumerate(zip(LABELS,COLORS)):
        x = 758+188*k
        rule(x,47,31,"#283838",10)
        rule(x,47,31,color,6)
        text(x+41,53,label,18)
    text(36,132,"Raw CT",22,weight="bold")
    text(702,132,"Same CT with surface" if sides==2 else DISPLAY_NAME+" proposal",22,weight="bold")
    if comparison is not None:
        base,info=comparison
        text(1368,132,"Biharmonic interpolation",22,weight="bold")
        text(1368,51,f'Mean separation   {info["mean"]:.2f} voxels',19,weight="bold")
        text(1368,81,"Distance between estimates. Check both against the scan.",18)
    y = 151
    for axis,(img,paths,marks,level,corner) in zip(axes,sections):
        name = AXES.replace(AXES[axis],"")
        layers = [(paths,marks)]
        if comparison is not None:
            # Both alternatives use exactly the same CT plane and viewport.
            alt,tag = segments(base,changed.astype("u1"),axis,level)
            layers.append((alt-corner+.5,tag))
        if img.shape[0] > img.shape[1]:
            img,corner,name = img.T,corner[::-1],name[::-1]
            layers = [(xy[...,::-1],tag) for xy,tag in layers]
        h,w = img.shape
        zoom = min(640/w,464/h)
        ww,hh = zoom*w,zoom*h
        gray = np.clip((img.astype(float)-lo)*(255./(hi-lo)),0,255).round().astype("u1")
        data = base64.b64encode(imagecodecs.png_encode(np.ascontiguousarray(gray))).decode("ascii")
        add(f'<defs><image id="raw{axis}" width="{ww:.4f}" height="{hh:.4f}" preserveAspectRatio="none" '
            f'xlink:href="data:image/png;base64,{data}"/></defs>')
        for side in range(sides):
            left = 36+666*side+(640-ww)/2
            add(f'<g transform="translate({left:.4f},{y:.4f})">')
            add(f'<use xlink:href="#raw{axis}"/>')
            if side:
                paths,marks = layers[side-1]
                clip = f"bound{axis}" if side==1 else f"base{axis}"
                add(f'<clipPath id="{clip}"><rect width="{ww:.4f}" height="{hh:.4f}"/></clipPath>')
                add(f'<g clip-path="url(#{clip})" fill="none" stroke-linecap="round">')
                lines = []
                for priority,color in enumerate(COLORS):
                    parts = [f"M{x1:.3f} {y1:.3f}L{x2:.3f} {y2:.3f}" for (x1,y1),(x2,y2) in
                             paths[marks==priority]*zoom]
                    if parts:
                        lines.append(("".join(parts),color))
                for path,_ in lines:
                    add(f'<path d="{path}" stroke="#102227" stroke-width="4.6" opacity=".88"/>')
                for path,color in lines:
                    add(f'<path d="{path}" stroke="{color}" stroke-width="3.1"/>')
                add("</g>")
            add("</g>")
        y += hh+30
        text(36,y,f"{name[0]} →   {name[1]} ↓   ·   {AXES[axis]} = {level}   ·   Top left ({corner[0]}, {corner[1]})",17)
        for side,(xy,_) in enumerate(layers):
            if not len(xy):
                text(540+side*666,y,"No crossing at this section",16)
        span,unit = scale(w,pitch)
        bar = span*zoom
        rule(1220-bar,y-6,bar,"#243438")
        text(1233,y,unit,16)
        y += 44
    text(36,y,"The lines follow triangle intersections. A red segment touches a vertex marked for review.",17)
    text(36,y+27,"The two cuts show a local sample. Inspect neighboring sections before accepting any change.",17)
    if source and "scan" in source:
        scan = source["scan"].split("-")[0]
        volume = source["url"].split("/")[-2][:14]
        y += 28
        text(36,y+27,f"Vesuvius Challenge   ·   {scan}   ·   {volume}   ·   {pitch:g} µm per voxel   ·   Sources and use conditions in NOTICE.md",16)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'width="{width}" height="{y+57:.2f}" viewBox="0 0 {width} {y+57:.2f}" font-family="DejaVu Sans,sans-serif">'
            f'<title>{escape(DISPLAY_NAME)} raw CT and proposed mesh</title>'
            '<rect width="100%" height="100%" fill="#f7f7f2"/>'+"".join(body)+"</svg>\n")
