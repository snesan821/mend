"""Before / smooth / Mend pictures: flattened papyrus above, the same CT cross-section below."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from mend.sections import segments
from recto.geometry import normal_field, sample

INK, PAPER, MUTED = (24, 24, 27), (255, 255, 255), (96, 100, 108)
TRACED, FILLED = (64, 224, 208), (255, 176, 32)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans{}.ttf"


def font(size, bold=False):
    from PIL import ImageFont
    return ImageFont.truetype(FONT.format("-Bold" if bold else ""), size)


def flatten(ct, origin, xyz, shown, per_step, step, depth=1):
    """CT on the surface, averaged over a few voxels of depth. NaN where nothing is shown."""
    h, w = shown.shape
    r = np.linspace(0, h-1, int((h-1)*per_step)+1)
    c = np.linspace(0, w-1, int((w-1)*per_step)+1)
    grid = np.stack(np.meshgrid(r, c, indexing="ij"))
    local = xyz.astype(float)-origin
    n = normal_field(local, 1.)
    up = lambda a, o=1: ndi.map_coordinates(a, grid, order=o, mode="nearest")
    p = np.stack([up(local[..., k]) for k in range(3)], -1)
    q = np.stack([up(n[..., k]) for k in range(3)], -1)
    q /= np.maximum(1e-9, np.linalg.norm(q, axis=-1, keepdims=True))
    t = np.arange(-depth, depth+1)
    out = sample(ct, p[..., None, :]+q[..., None, :]*t[:, None]).mean(-1)
    # Never show values repeated from the edge of the box.
    out[np.any((p < depth) | (p > np.array(ct.shape[::-1])-1-depth), axis=-1)] = np.nan
    out[up((~shown).astype(float)) > 0] = np.nan
    return out


def tone(a, lo, hi, empty=(236, 238, 241)):
    from PIL import Image
    g = np.clip((np.nan_to_num(a)-lo)/(hi-lo), 0, 1)
    rgb = np.repeat((g*255).astype("u1")[..., None], 3, -1)
    rgb[np.isnan(a)] = empty
    return Image.fromarray(rgb)


def outline(image, hole, per_step, color=FILLED, width=3):
    """Dotted outline of the gap on a flattened view."""
    big = ndi.zoom(hole.astype(float), (image.height/hole.shape[0], image.width/hole.shape[1]), order=1) > .5
    big = big[:image.height, :image.width]
    edge = ndi.binary_dilation(big, iterations=width) & ~big
    a = np.array(image)
    y, x = np.indices(edge.shape)
    a[edge & (((x+y)//10) % 2 == 0)] = color
    from PIL import Image
    return Image.fromarray(a)


def cross(ct, origin, xyz, hole, shown, axis, level, box, zoom, window, answer=None, others=(), turn=False):
    """One raw slice with the contour drawn in. `box` is (left, top, width, height) in voxels.

    Traced and filled parts have different colors. `answer` is an optional
    grid drawn as a thin dotted line. `turn` swaps the two axes on the page.
    """
    from PIL import Image, ImageDraw
    u, v = [k for k in range(3) if k != axis]
    left, top, width, height = box
    plane = np.take(ct, int(level-origin[axis]), axis=2-axis)
    a = plane[top-origin[v]:top-origin[v]+height, left-origin[u]:left-origin[u]+width]
    lo = np.array([left, top])
    if turn:
        a = a.T
    g = np.clip((a.astype(float)-window[0])/(window[1]-window[0]), 0, 1)*255
    image = Image.fromarray(g.astype("u1")).resize((a.shape[1]*zoom, a.shape[0]*zoom), Image.BICUBIC).convert("RGB")
    draw = ImageDraw.Draw(image)

    def path(points, labels, colors, width, dotted=False):
        xy, mark = segments(points.astype("f4"), labels.astype("u1"), axis, level+.013)
        xy = (xy-lo+.5)*zoom
        if turn:
            xy = xy[..., ::-1]
        for outer in ((False,) if dotted else (True, False)):
            for (p, q), k in zip(xy, mark):
                if k == 9 or (dotted and int((p[0]+p[1])//(6*zoom)) % 2):
                    continue
                draw.line([tuple(p), tuple(q)], fill=(0, 0, 0) if outer else colors[k], width=width+5 if outer else width)
    for other, ok in others:
        path(np.where(ok[..., None], other, 0), np.where(ok, 0, 9), {0: (120, 150, 255)}, 3)
    if answer is not None:
        path(answer, np.zeros(answer.shape[:2]), {0: PAPER}, zoom+2, dotted=True)
    path(np.where(shown[..., None], xyz, 0), np.where(shown, hole, 9), {0: TRACED, 1: FILLED}, zoom*2)
    return image


def stack(columns, title, credit, label, scale, width=560, top=430, cut=330, answer=True):
    """columns: [(name, line below, flattened, section)], drawn with text that survives a phone screen."""
    from PIL import Image, ImageDraw
    n, gap, pad = len(columns), 16, 22
    head = 70 if title else 0
    W, H = pad*2+n*width+(n-1)*gap, pad+head+96+top+gap+cut+142
    out = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(out)
    if title:
        d.text((pad, pad), title, font=font(38, True), fill=INK)
    y = pad+head
    for k, (name, below, flat, section) in enumerate(columns):
        x = pad+k*(width+gap)
        d.text((x, y), name, font=font(38, True), fill=INK)
        d.text((x, y+50), below, font=font(28), fill=MUTED if k == 0 else INK)
        for image, yy, height, voxel in ((flat, y+96, top, scale[0]), (section, y+96+top+gap, cut, scale[1])):
            f = max(width/image.width, height/image.height)
            q = image.resize((round(image.width*f), round(image.height*f)), Image.LANCZOS)
            left, upper = (q.width-width)//2, (q.height-height)//2
            out.paste(q.crop((left, upper, left+width, upper+height)), (x, yy))
            if k == 0 and voxel:
                length, text, right = voxel
                b = x+14 if not right else x+width-14-max(length*f, 100)
                d.rectangle([b, yy+height-20, b+length*f, yy+height-12], fill=PAPER, outline=INK)
                d.text((b, yy+height-58), text, font=font(28, True), fill=PAPER, stroke_width=3, stroke_fill=INK)
    y = H-130
    x = pad
    for color, text in ((TRACED, "traced"), (FILLED, "filled in")):
        d.line([x, y+18, x+44, y+18], fill=INK, width=12)
        d.line([x, y+18, x+44, y+18], fill=color, width=7)
        d.text((x+54, y), text, font=font(28), fill=INK)
        x += 54+d.textlength(text, font=font(28))+30
    if answer:
        d.line([x, y+18, x+44, y+18], fill=INK, width=12)
        for k in range(0, 44, 12):
            d.line([x+k+2, y+18, x+k+8, y+18], fill=PAPER, width=4)
        d.text((x+54, y), "original trace", font=font(28), fill=INK)
    d.text((pad, y+44), label, font=font(28), fill=INK)
    d.text((pad, y+88), credit, font=font(20), fill=MUTED)
    return out
