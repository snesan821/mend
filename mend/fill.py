"""The whole repair in one call: trim damaged rims, fill, check against other windings."""
from __future__ import annotations

from collections import Counter

import numpy as np

from recto.repair import repair
from recto.surface import Surface

from .rims import restore, trim
from .windings import Walls


def fill(surface, volume, *, locations=(), strict=False, allow_masked=False, method=repair, windings=True):
    """Fill enclosed gaps and return (surface, changed, suspect, report).

    By default damaged points at a gap's rim may be replaced, a gap can be
    filled in part, and gaps with soft warnings are filled with their weak
    points marked in `suspect`. With `strict`, no measured point is ever
    replaced and only gaps without any warning are filled, all or nothing.
    """
    suspect = np.zeros(surface.valid.shape, bool)
    if strict:
        out, changed, report = method(surface, volume, locations=locations, allow_masked=allow_masked, suspect=suspect)
        report["mode"] = "strict"
        return out, changed, suspect, report
    trimmed, opened = trim(surface)
    walls = Walls(trimmed.xyz, trimmed.valid) if windings else None
    filled, changed, report = method(trimmed, volume, locations=locations, allow_masked=allow_masked, suspect=suspect,
                                     include_flagged=True, partial=True, walls=walls)
    out = restore(surface, filled, changed, opened)
    report.update(mode="standard", input=surface.identity(), replaced_rim_points=int((opened & changed).sum()),
                  windings=dict(checked=bool(walls and walls.usable), agreement=walls.agreement if walls else 0.))
    from recto.surface import digest
    report.update(xyz_sha256=digest(out.xyz), valid_sha256=digest(out.valid))
    return out, changed, suspect, report


def fill_slits(surface, volume=None, level=0, *, allow_masked=False):
    """Fill narrow slits smoothly, or following the CT when a volume is given."""
    from recto.surface import digest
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
