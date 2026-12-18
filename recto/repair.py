"""Select isolated gaps without letting one repair become another's anchor."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import ndimage as ndi

from .solver import HARD
from .guard import propose
from .plate import box
from .registration import refinement
from .band import layout, BLOCK
from .long_repair import band_repair
from .geometry import spacing
from .surface import Surface, digest
from .volume import bounds

RIM = 4


@dataclass
class Gap:
    number: int
    area: int
    box: tuple[slice, slice]
    region: tuple[slice, slice]
    reason: str = ""
    band: np.ndarray | None = None

    def info(self):
        return dict(component=self.number, missing=self.area,
                    start_rc=[s.start for s in self.box],
                    end_rc=[s.stop for s in self.box])


def eligible(surface, locations=(), allow_masked=False):
    """An explicit mask is protected unless the caller opts in for -1 gaps."""
    valid = surface.valid
    labels, n = ndi.label(~valid, np.ones((3, 3), int))
    selected = set()
    for i, j in locations:
        if not 0 <= i < valid.shape[0] or not 0 <= j < valid.shape[1]:
            raise ValueError("Requested point lies outside the surface")
        label = int(labels[i,j])
        if label == 0:
            raise ValueError("Requested point is already valid")
        selected.add(label)
    areas = np.bincount(labels.ravel(), minlength=n+1)
    for k, box in enumerate(ndi.find_objects(labels), 1):
        if selected and k not in selected:
            continue
        region = tuple(slice(r.start-RIM, r.stop+RIM) for r in box)
        gap = Gap(k, int(areas[k]), box, region)
        if any(r.start==0 or r.stop==length for r,length in zip(box, valid.shape)):
            gap.reason = "edge"
        elif any(r.start<0 or r.stop>length for r,length in zip(region, valid.shape)):
            gap.reason = "narrow-rim"
        elif any(r.stop-r.start>280 for r in region) or gap.area>65536:
            gap.reason = "oversize"
        elif np.any((labels[region] != k) & ~valid[region]):
            gap.reason = "other-gap-in-rim"
        elif not (surface.xyz[region][~valid[region]] == -1).all():
            gap.reason = "protected-coordinates"
        elif not allow_masked and not surface.enabled[region].all():
            gap.reason = "protected-mask"
        yield gap


def window(surface, gap):
    p = surface.xyz[gap.region]
    m = p[..., 0] < 0
    step = spacing(p, ~m)
    if not np.isfinite(step) or not .5 <= step <= 24:
        raise ValueError("unsupported-spacing")
    if np.max(np.abs(step*np.asarray(surface.scale_xy)-1)) > .35:
        raise ValueError("scale-mismatch")
    if gap.area > 10000 and box(m) and 3. <= step <= 7.:
        lo, hi, gap.band = layout(p)
        return p, m, lo, hi
    f = refinement(step)
    if (gap.area > 22000 or p.shape[0]*p.shape[1]*f*f > 100_000
            or gap.area*f*f > 45_000):
        raise ValueError("oversize")
    lo, hi = bounds(p[~m])
    if np.prod(hi-lo) > 110_000_000:
        raise ValueError("oversize-volume")
    return p, m, lo, hi


def plan(surface, locations=(), allow_masked=False):
    for gap in eligible(surface, locations, allow_masked):
        row = gap.info()
        if not gap.reason:
            try:
                _, _, lo, hi = window(surface, gap)
                row.update(lo_xyz=lo.tolist(), hi_xyz=hi.tolist(),
                           mode="band" if gap.band is not None else "local",
                           crop_bytes=int(np.prod(hi-lo)))
                if gap.band is not None:
                    keys = np.argwhere(gap.band) + lo[::-1]//BLOCK
                    row["initial_tile_bytes"] = len(keys)*BLOCK**3
                    row["initial_remote_bytes"] = len(np.unique(keys//(128//BLOCK),axis=0))*128**3
                else:
                    row["initial_remote_bytes"] = int(np.prod((hi-1)//128-lo//128+1))*128**3
            except ValueError as e:
                gap.reason = str(e)
        row["skip"] = gap.reason
        yield gap, row


def repair(surface, volume, *, locations=(), include_flagged=False, allow_masked=False,
           solver=propose, suspect=None):
    """All source observations, including deliberately masked XYZ, remain fixed."""
    result = surface.xyz.copy()
    enabled = surface.enabled.copy()
    changed = np.zeros_like(enabled)
    if suspect is not None and (suspect.shape != enabled.shape or suspect.dtype != bool
                                or np.any(suspect) or np.shares_memory(suspect, surface.enabled)):
        raise ValueError("Provide an empty independent boolean review mask")
    decisions = []
    for gap,row in plan(surface, locations, allow_masked):
        decisions.append(row)
        row["written"] = 0
        if gap.reason:
            continue
        p = surface.xyz[gap.region]
        m = p[...,0] < 0
        lo, hi = np.array(row["lo_xyz"]), np.array(row["hi_xyz"])
        try:
            if gap.band is not None:
                proposal = band_repair(p, volume, lo, hi, gap.band, row)
            else:
                ct, source = volume.read(lo, hi)
                row.update(source)
                proposal = solver(p, ct, lo)
        except ValueError as e:
            row["skip"] = str(e)
            continue
        row["flags"] = proposal.flags
        row["diagnostics"] = proposal.metrics
        row["prediction_sha256"] = digest(proposal.points)
        if HARD.intersection(proposal.flags):
            row["skip"] = "refused"
            continue
        if proposal.flags and not include_flagged:
            row["skip"] = "review"
            continue
        if suspect is not None:
            suspect[gap.region][m] = proposal.suspect[m]
        result[gap.region][m] = proposal.points[m]
        enabled[gap.region][m] = True
        changed[gap.region][m] = True
        row["written"] = gap.area
    out = Surface(result, enabled, surface.scale_xy, surface.uuid)
    if (changed & surface.valid).any() or not np.array_equal(out.valid, surface.valid | changed):
        raise RuntimeError("Inconsistent repair mask")
    report = dict(format="recto-1", input=surface.identity(), volume=volume.description,
                  coordinate_order="XYZ, raw voxels", grid_order="row,column, half-open",
                  limits=dict(volume_bytes=volume.limit), include_flagged=include_flagged,
                  allow_masked=allow_masked, decisions=decisions, charged_bytes=volume.consumed,
                  written=int(changed.sum()), changed_sha256=digest(changed),
                  xyz_sha256=digest(result), valid_sha256=digest(out.valid))
    if suspect is not None:
        report.update(suspect_sha256=digest(suspect), suspect_count=int(suspect.sum()))
    return out, changed, report
