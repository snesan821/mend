"""The whole repair in one call: trim damaged rims, fill, check against other windings."""
from __future__ import annotations

from collections import Counter
from functools import partial

import numpy as np
from scipy import ndimage as ndi

from recto.guard import propose
from recto.repair import clusters, repair
from recto.surface import Surface, digest

from .rims import open_edge, restore, trim
from .windings import Walls


def fill(surface, volume, *, locations=(), strict=False, allow_masked=False, method=repair, windings=True,
         keep_rim=False):
    """Fill enclosed gaps and return (surface, changed, suspect, report).

    By default damaged points at a gap's rim may be replaced, a gap can be
    filled in part, and gaps with soft warnings are filled with their weak
    points marked in `suspect`. With `strict`, no measured point is ever
    replaced and only gaps without any warning are filled, all or nothing.

    With `keep_rim`, damaged points at the rim are left out of the solve and put
    back afterwards, so that every traced point stays bit for bit as it was.
    """
    suspect = np.zeros(surface.valid.shape, bool)
    if strict:
        out, changed, report = method(surface, volume, locations=locations, allow_masked=allow_masked, suspect=suspect)
        report["mode"] = "strict"
        return out, changed, suspect, report
    trimmed, opened = trim(surface)
    walls = Walls(trimmed.xyz, trimmed.valid, forgive=True) if windings else None
    filled, changed, report = method(trimmed, volume, locations=locations, allow_masked=allow_masked, suspect=suspect,
                                     include_flagged=True, partial=True, walls=walls, tested=True,
                                     solver=partial(propose, go_on=True))
    if keep_rim:
        keep(changed, suspect, opened, trimmed, report["decisions"])
    out = restore(surface, filled, changed, opened)
    holes = original_holes(surface, changed)
    report.update(mode="standard", input=surface.identity(), replaced_rim_points=int((opened & changed).sum()),
                  holes=holes, completed=sum(h["complete"] for h in holes), written=int(changed.sum()),
                  changed_sha256=digest(changed), suspect_sha256=digest(suspect), suspect_count=int(suspect.sum()),
                  windings=dict(checked=bool(walls and walls.usable), agreement=walls.agreement if walls else 0.))
    report.update(xyz_sha256=digest(out.xyz), valid_sha256=digest(out.valid))
    return out, changed, suspect, report


def keep(changed, suspect, opened, trimmed, rows):
    """Take the traced rim points out of a fill again. New points beside a kept damaged one are marked as weak."""
    back = opened & changed
    changed &= ~back
    suspect &= ~back
    suspect |= changed & ndi.binary_dilation(back, np.ones((3, 3)))
    count_missing(trimmed, opened, rows, changed)


def count_missing(trimmed, opened, rows, changed=None):
    """Rows of a plan or report without the traced rim points that were only left out of the solve."""
    gone = ~trimmed.valid if trimmed.aside is None else ~trimmed.valid & ~trimmed.aside
    labels, n = ndi.label(gone, np.ones((3, 3), int))
    labels = clusters(labels, n)[labels]
    for row in rows:
        mine = labels == row["component"]
        if (mine & opened).any():
            row.update(missing=int((mine & ~opened).sum()), kept_rim=int((mine & opened).sum()))
            if changed is not None:
                row["written"] = int((mine & changed).sum())
                row["left_open"] = row["missing"]-row["written"]


def original_holes(surface, changed):
    """One line for each enclosed hole of the input, whatever was joined or trimmed on the way."""
    labels, n = ndi.label(~surface.valid, np.ones((3, 3), int))
    outside = np.unique(labels[open_edge(~surface.valid)])
    size = np.bincount(labels.ravel(), minlength=n+1)
    done = np.bincount(labels[changed], minlength=n+1)
    return [dict(row=int(at[0].start), column=int(at[1].start), missing=int(size[k]), written=int(done[k]),
                 complete=bool(done[k] == size[k]))
            for k, at in enumerate(ndi.find_objects(labels), 1) if k not in outside]


def fill_slits(surface, volume=None, level=0, *, allow_masked=False):
    """Fill narrow slits smoothly, or following the CT when a volume is given."""
    from . import level as pyramid
    from .slits import solve, switched_off
    small = pyramid.down(surface, level) if level else surface
    skipped = {}
    out, changed, suspect, records = solve(small, volume, include_flagged=True, allow_masked=allow_masked, skipped=skipped)
    if level:
        out = pyramid.up(surface, out, changed, level)
    report = dict(format="recto-1", mode="slits", method="smooth" if volume is None else "CT", input=surface.identity(),
                  slits=records, decisions=[], written=int(changed.sum()), level=level,
                  missing=sum(r["missing"] for r in records), left_open=sum(r["left_open"] for r in records),
                  switched_off=int(switched_off(surface, allow_masked).sum()),
                  switched_off_holes=dict(sorted(Counter(skipped.values()).items())),
                  changed_sha256=digest(changed), suspect_sha256=digest(suspect), suspect_count=int(suspect.sum()),
                  xyz_sha256=digest(out.xyz), valid_sha256=digest(out.valid))
    return out, changed, suspect, report


__all__ = ["fill", "fill_slits", "Surface"]
