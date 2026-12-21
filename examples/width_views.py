"""Local visual audit of the three nested width experiments after scoring."""
import base64
from html import escape

import imagecodecs
import numpy as np

from mend import texture
from mend.sections import scale, segments, window

PAPER = "#f7f7f2"
INK = "#17363b"
ACCENTS = ("#17363b", "#88411d", "#006858")
LINES = (None, "#ffab59", "#4dffe0")


def image(data, x, y, w, h):
    encoded = base64.b64encode(imagecodecs.png_encode(np.ascontiguousarray(data))).decode("ascii")
    return (f'<image x="{x:.4f}" y="{y:.4f}" width="{w:.4f}" height="{h:.4f}" '
            f'preserveAspectRatio="none" xlink:href="data:image/png;base64,{encoded}"/>')


def crop(ct, origin, ref):
    """Center the shared raw section on the original middle vertex, even in a poor fit."""
    center = np.rint(ref[len(ref)//2, ref.shape[1]//2]).astype(int)
    x, y, z = center-origin
    if np.any(center < origin) or np.any(center-origin >= ct.shape[::-1]):
        raise ValueError("Central reference vertex lies outside this box")
    sx, sy = window(ct.shape[2], x, 118), window(ct.shape[1], y, 80)
    raw = ct[z, sy, sx]
    low, high = np.rint(np.quantile(raw, [.01, .995])).astype(int)
    if high <= low:
        low, high = 0, 255
    gray = np.rint((raw.astype(float)-low)*255/(high-low)).clip(0, 255).astype("u1")
    return gray, origin[:2]+[sx.start, sy.start], center[2], (low, high)


def contour(grid, mask, level, offset, factor):
    xy, _ = segments(grid, mask, 2, level)
    # The CT voxel center is a half-pixel inside the raster.
    pairs = (xy-offset+.5)*factor
    return "".join(f"M{a:.4f},{b:.4f}L{c:.4f},{d:.4f}" for ((a, b), (c, d)) in pairs)


def brackets(mask, shape, x, y, w, h):
    """Mark just the four corners, halfway between hidden and retained grid rows."""
    ij = np.argwhere(mask)
    start, end = ij.min(axis=0), ij.max(axis=0)
    if len(ij) != np.prod(end-start+1) or np.any(start < 1) or np.any(end >= np.array(mask.shape)-1):
        raise ValueError("An interior rectangle is required")
    # Column 0 and row 0 refer to sample centers in the embedded PNG.
    factor = (np.array(shape)-1)/(np.array(mask.shape)-1)
    paths = []
    for i, j in np.ndindex(2, 2):
        edge = np.where([i, j], end+.5, start-.5)
        dy, dx = (edge*factor+.5)/shape*[h, w]
        paths.append(f"M{x+dx:.3f} {y+dy+14*(1-2*i):.3f}v{14*(2*i-1)}h{14*(1-2*j)}")
    path = "".join(paths)
    return (f'<path d="{path}" stroke="#182429" stroke-width="4.5" fill="none"/>'
            f'<path d="{path}" stroke="#ffdc6f" stroke-width="2.6" fill="none"/>')


def render(ct, origin, reference, missing, estimates, scores, pitch):
    (name, mend, action), (base, other, _) = estimates
    if (name, base) != ("Mend", "biharmonic") or [s["method"] for s in scores] != [name, base]:
        raise ValueError("Two scored proposals required")
    if not np.array_equal(reference[~missing], mend[~missing]):
        raise ValueError("Reference differs outside the evaluation mask")
    (_, im, ib), info = texture.compare((ct, origin), mend, other, missing)
    axes, _ = texture.chart(mend, missing)
    ir = texture.sample(reference, ct, origin, axes)
    raw, xy, z, (lo, hi) = crop(ct, origin, reference)
    step = min(496/raw.shape[1], 340/raw.shape[0])
    rw, rh = raw.shape[1]*step, raw.shape[0]*step
    rows, cols = info["nominal_span_rc_voxels"]
    ratio = min(496/cols, 462/rows)
    tw, th = ratio*cols, ratio*rows
    vy = 187+th
    ry = vy+124
    bottom = ry+rh
    score = scores[0]
    scan, label = score["scan"], score["study"]
    elements = ['<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
                f'width="1620" height="{bottom+187:.2f}" viewBox="0 0 1620 {bottom+187:.2f}" '
                'font-family="DejaVu Sans,sans-serif"><title>Withheld square and two repairs</title>',
                f'<rect width="100%" height="100%" fill="{PAPER}"/>']

    def text(x, y, value, size=18, bold=False, color=INK, end=False):
        elements.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" '
                        f'font-weight="{"bold" if bold else "normal"}" text-anchor="{"end" if end else "start"}">'
                        f'{escape(str(value))}</text>')

    def bar(x, y, width, factor, qualifier):
        distance, mark = scale(width, pitch)
        length = distance*factor
        elements.append(f'<path d="M{x} {y:.3f}h{length:.3f}" stroke="{INK}" stroke-width="4"/>')
        text(x+length+12, y+6, mark+qualifier, 16)

    text(36, 47, f"{scan}   /   {label} × {label} hidden vertices", 31, True)
    text(1584, 46, f"Mend decision   /   {action.upper()}", 22, True, ACCENTS[2] if action == "write" else ACCENTS[1], True)
    a, b = info["window"]
    text(36, 83, f"Flattened CT   ·   Mean at −1, 0, +1 voxel along the local normal   ·   Contrast {a}–{b}   ·   Blue marks missing support")
    text(1584, 83, f'ATLAS-15k   /   part {score["part"]}, row {score["row"]}', end=True)
    names = ("Original tracing", "Biharmonic", "Mend")
    refline = contour(reference, missing, z, xy, step)
    panels = zip(names, (ir, ib, im), (None, scores[1], scores[0]), (reference, other, mend), strict=True)
    for k, (title, (gray, ok), stats, surface) in enumerate(panels):
        left = 36+526*k
        text(left, 129, title, 24, True, ACCENTS[k])
        caption = (f'{score["n"]:,} vertices used as a reference' if stats is None else
                   f'Mean normal error {stats["normal"]:.3f} vox   ·   {stats["gt4"]:,} over 4 vox')
        text(left, 160, caption)
        elements.append(image(texture.colors(gray, ok, info["window"]), left+(496-tw)/2, 179, tw, th))
        if k == 0:
            elements.append(brackets(missing, gray.shape, left+(496-tw)/2, 179, tw, th))
        text(left, vy+20, f"{int(ok.sum()):,} / {ok.size:,} samples shown", 16)
        subtitle = "Raw CT" if k == 0 else title+" and tracing"
        text(left, vy+106, subtitle, 21, True, ACCENTS[k])
        elements.append(f'<g transform="translate({left+(496-rw)/2:.4f} {ry:.4f})">')
        elements.append(image(raw, 0, 0, rw, rh))
        if k:
            path = contour(surface, missing, z, xy, step)
            elements.append(f'<clipPath id="panel{k}"><rect width="{rw:.4f}" height="{rh:.4f}"/></clipPath>'
                            f'<g clip-path="url(#panel{k})" fill="none" stroke-linecap="round">')
            if path:
                elements.append(f'<path stroke="#102126" stroke-width="4" d="{path}"/>'
                                f'<path stroke="{LINES[k]}" stroke-width="2.8" d="{path}"/>')
            if refline:
                elements.append(f'<path stroke="#172629" stroke-width="2.3" d="{refline}" stroke-dasharray="3 4"/>'
                                f'<path stroke="#ffffff" stroke-width="1.5" d="{refline}" stroke-dasharray="3 4"/>')
            elements.append('</g>')
        elements.append('</g>')

    bar(36, vy+52, cols, ratio, " nominal")
    text(562, vy+58, "Yellow corners mark the hidden square. Chart scale varies locally. Errors use the original normal.", 17)
    bar(36, bottom+30, raw.shape[1], step, "")
    text(562, bottom+36, f"XY section   ·   z {z}   ·   top left ({xy[0]}, {xy[1]})   ·   {raw.shape[1]} × {raw.shape[0]} vox   ·   Contrast {lo}–{hi}")
    text(36, bottom+76, "White dashes follow the tracing. Orange and green follow the repairs. The section shows only crossings of this plane.")
    text(36, bottom+108, "Even a written repair can follow a neighboring layer. The original tracing is an approximate reference. Inspect every proposal.")
    text(36, bottom+152, "Adapted CT   ·   G. Angelotti et al., Vesuvius Challenge (CC BY-NC 4.0)   /   ATLAS-15k   ·   S. Lerognon (MIT)   /   Sources and terms in NOTICE.md", 16)
    elements.append("</svg>\n")
    return "".join(elements)
