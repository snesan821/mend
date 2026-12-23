"""Select isolated gaps without letting one repair become another's anchor."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy import ndimage as ndi

from .solver import HARD
from .guard import propose, turns_back
from .plate import box
from .registration import MAX_ACTIVE, MAX_WINDOW, refinement
from .band import layout, BLOCK
from .long_repair import band_repair
from .geometry import bridge, interpolate, normal_field, spacing, unit, usable_spacing
from .surface import Surface, digest
from .volume import bounds, check_memory, near_keys

RIM = 4
SUPPORT = .4            # agreement with the rim's CT profile (solver.agreement) that is always enough
OF_RIM = .6             # on faint scans this share of the rim's own agreement is enough
LEAST = .2              # but never less than this
MAX_SIDE = 720          # grid rows or columns, rim included
DENSE = 200_000_000     # voxels. Larger boxes hold only the blocks near the surface, at most volume.MAX_SCAN


@dataclass
class Gap:
    number: int
    area: int
    box: tuple[slice, slice]
    region: tuple[slice, slice]
    reason: str = ""
    band: np.ndarray | None = None
    parts: tuple[int, ...] = ()
    hole: np.ndarray | None = None     # this gap within `region`
    others: np.ndarray | None = None   # other gaps within `region`
    blocks: np.ndarray | None = None   # for a large CT box, the 128³ blocks to read

    def info(self):
        row = dict(component=self.number, missing=self.area,
                   start_rc=[s.start for s in self.box],
                   end_rc=[s.stop for s in self.box])
        if len(self.parts) > 1:
            row["joined"] = [int(k) for k in self.parts]
        return row


def clusters(labels, n):
    """Join enclosed gaps closer together than one rim. Gaps with no rim of their own stay separate."""
    border = np.zeros(n+1, bool)
    for band in (labels[:RIM], labels[-RIM:], labels[:,:RIM], labels[:,-RIM:]):
        border[np.unique(band)] = True
    enclosed = (labels > 0) & ~border[labels]
    reach = np.ones((RIM, RIM), bool)     # joins gaps with fewer than RIM points between them
    joined, _ = ndi.label(ndi.binary_dilation(enclosed, reach), np.ones((3, 3), int))
    group = np.arange(n+1)
    rows = np.flatnonzero(enclosed)
    part, first = np.unique(labels.ravel()[rows], return_index=True)
    owner = joined.ravel()[rows[first]]
    # Each component lies in exactly one dilated cluster.
    lowest = {}
    for k, c in zip(part, owner):
        group[k] = lowest.setdefault(c, k)
    return group


def eligible(surface, locations=(), allow_masked=False):
    """Gaps with a switched-off point stay closed to repair.

    A point is switched off by a mark in growth_exclusions.tif or a black pixel
    in mask.tif. `allow_masked` lifts the second for -1 gaps, never the first.
    """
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
    group = clusters(labels, n)
    members = {}
    for k in range(1, n+1):
        members.setdefault(int(group[k]), []).append(k)
    selected = {int(group[k]) for k in selected}
    labels = group[labels]
    areas = np.bincount(labels.ravel(), minlength=n+1)
    for k, box in enumerate(ndi.find_objects(labels), 1):
        if box is None or (selected and k not in selected):
            continue
        region = tuple(slice(r.start-RIM, r.stop+RIM) for r in box)
        gap = Gap(k, int(areas[k]), box, region, parts=tuple(members[k]))
        if any(r.start==0 or r.stop==length for r,length in zip(box, valid.shape)):
            gap.reason = "edge"
        elif any(r.start<0 or r.stop>length for r,length in zip(region, valid.shape)):
            gap.reason = "narrow-rim"
        elif any(r.stop-r.start>MAX_SIDE for r in region) or gap.area>MAX_ACTIVE:
            gap.reason = "oversize"
        else:
            gap.hole = labels[region] == k
            gap.others = ~valid[region] & ~gap.hole
            rim = ndi.binary_dilation(gap.hole, np.ones((2*RIM+1,)*2, bool))
            if np.any(rim & gap.others):
                gap.reason = "other-gap-in-rim"
            elif not (surface.xyz[region][gap.hole] == -1).all():
                gap.reason = "protected-coordinates"
            elif surface.excluded is not None and surface.excluded[region][gap.hole].any():
                gap.reason = "protected-exclusion"
            elif not allow_masked and not surface.enabled[region][gap.hole].all():
                gap.reason = "protected-mask"
        yield gap


def window(surface, gap):
    p = surface.xyz[gap.region]
    m = gap.hole
    known = ~(m | gap.others)
    step = spacing(p, known)
    if not np.isfinite(step) or not .5 <= step <= 24:
        raise ValueError("unsupported-spacing")
    if np.max(np.abs(step*np.asarray(surface.scale_xy)-1)) > .35:
        raise ValueError("scale-mismatch")
    if gap.area > 10000 and box(m) and not gap.others.any() and 3. <= step <= 7.:
        lo, hi, gap.band = layout(p)
        return p, m, lo, hi
    f = refinement(step, gap.area)
    if p.shape[0]*p.shape[1]*f*f > MAX_WINDOW or gap.area*f*f > MAX_ACTIVE:
        raise ValueError("oversize")
    lo, hi = bounds(p[known])
    return p, m, lo, hi


def stand_in(p, m, others):
    """The window with other gaps bridged, so that a solve has geometry everywhere."""
    if not others.any():
        return p
    q = bridge(np.where((m | others)[..., None], 0, p), m | others).astype(np.float32)
    return np.where(m[..., None], np.float32(-1), np.where(others[..., None], q, p))


def plan(surface, locations=(), allow_masked=False):
    usable_spacing(surface.xyz, surface.valid)
    for gap in eligible(surface, locations, allow_masked):
        row = gap.info()
        if not gap.reason:
            try:
                p, m, lo, hi = window(surface, gap)
                row.update(lo_xyz=lo.tolist(), hi_xyz=hi.tolist(),
                           mode="band" if gap.band is not None else "local",
                           crop_bytes=math.prod((hi-lo).tolist()))
                if gap.band is not None:
                    keys = np.argwhere(gap.band) + lo[::-1]//BLOCK
                    row["initial_tile_bytes"] = len(keys)*BLOCK**3
                    row["initial_remote_bytes"] = len(np.unique(keys//(128//BLOCK),axis=0))*128**3
                elif row["crop_bytes"] > DENSE:
                    keys = gap.blocks = near(stand_in(p, m, gap.others), m, lo, hi)
                    check_memory(len(keys)*128**3)
                    # What is read is the part of each block inside the box.
                    row.update(blocks=len(keys), initial_remote_bytes=len(keys)*128**3,
                               near_lo_xyz=np.maximum(lo, keys.min(0, initial=2**40)*128).tolist(),
                               near_hi_xyz=np.minimum(hi, keys.max(0, initial=-1)*128+128).tolist())
                else:
                    row["initial_remote_bytes"] = int(np.prod((hi-1)//128-lo//128+1))*128**3
            except ValueError as e:
                gap.reason = str(e)
        row["skip"] = gap.reason
        yield gap, row


def unsound(points, hole, others, step):
    """Hole points in folded or badly stretched cells.

    The mask is one point wider than the cells themselves, so what remains has
    clean triangles.
    """
    known = np.ones_like(hole) if others is None else ~others
    p = points.astype(float)
    bad = np.zeros_like(hole)
    a, b, c, d = p[:-1, :-1], p[:-1, 1:], p[1:, :-1], p[1:, 1:]
    whole = known[:-1, :-1] & known[:-1, 1:] & known[1:, :-1] & known[1:, 1:]
    u, v = unit(np.cross(b-a, c-a)), unit(np.cross(c-d, b-d))
    flat = [np.sum(u*v, -1) < .5]
    x = np.sum(v[:, :-1]*u[:, 1:], -1) < .3
    flat.append(np.pad(x, ((0, 0), (0, 1))) | np.pad(x, ((0, 0), (1, 0))))
    x = np.sum(v[:-1]*u[1:], -1) < .3
    flat.append(np.pad(x, ((0, 1), (0, 0))) | np.pad(x, ((1, 0), (0, 0))))
    cells = whole & np.logical_or.reduce(flat)
    for i in (0, 1):
        for j in (0, 1):
            bad[i:len(bad)-1+i, j:bad.shape[1]-1+j] |= cells
    for axis in (0, 1):
        q, k, o = (np.moveaxis(z, axis, 0) for z in (p, known, bad))
        length = np.linalg.norm(np.diff(q, axis=0), axis=-1)/step
        wrong = k[1:] & k[:-1] & ((length < .4) | (length > 1.8))
        o[1:] |= wrong
        o[:-1] |= wrong
    return hole & bad


def attached(write, known, least=8):
    """Drop pieces of a fill that touch traced points along fewer than `least` points."""
    labels, n = ndi.label(write)
    touching = write & ndi.binary_dilation(known)
    contact = np.bincount(labels[touching], minlength=n+1)
    return write & (contact[labels] >= least)


def near(p, hole, lo, hi):
    """The blocks of the box within reach of any solve on this window."""
    base = interpolate(p, hole).astype(float)
    n = normal_field(base, 2.)
    t = np.arange(-60, 61, 12)
    corners = 12*np.array(np.meshgrid(*[(-1, 1)]*3)).reshape(3, -1).T
    found = []
    for i in range(0, len(base), 16):       # strips, to keep the sample positions small
        band = base[i:i+16, :, None]+n[i:i+16, :, None]*t[:, None]
        found.append(near_keys(lo, hi, (band[..., None, :]+corners).reshape(-1, 3)))
    return np.unique(np.concatenate(found), axis=0)


def repair(surface, volume, *, locations=(), include_flagged=False, allow_masked=False,
           solver=propose, suspect=None, walls=None, partial=False):
    """All source observations, including deliberately masked XYZ, remain fixed.

    `walls(xyz, hole, region)` may return the depth and a mask of proposed points
    that land behind a neighboring winding of the same surface. With `partial`,
    a gap keeps its sound points and leaves the unsound ones open, provided at
    least half of the gap is sound.
    """
    result = surface.xyz.copy()
    enabled = surface.enabled.copy()
    changed = np.zeros_like(enabled)
    if suspect is not None and (suspect.shape != enabled.shape or suspect.dtype != bool
                                or np.any(suspect) or np.shares_memory(suspect, surface.enabled)):
        raise ValueError("Provide an empty independent boolean review mask")
    decisions = []
    for gap,row in plan(surface, locations, allow_masked):
        decisions.append(row)
        row.update(written=0, left_open=row["missing"])
        if gap.reason:
            continue
        p = surface.xyz[gap.region]
        m = gap.hole
        others = gap.others if gap.others.any() else None
        p = stand_in(p, m, gap.others)
        lo, hi = np.array(row["lo_xyz"]), np.array(row["hi_xyz"])
        try:
            if gap.band is not None:
                proposal = band_repair(p, volume, lo, hi, gap.band, row)
            else:
                if gap.blocks is not None:
                    ct, source = volume.read_blocks(lo, hi, gap.blocks)
                else:
                    ct, source = volume.read(lo, hi)
                row.update(source)
                proposal = solver(p, ct, lo) if others is None else solver(p, ct, lo, others)
        except ValueError as e:
            row["skip"] = str(e)
            continue
        behind = None
        if walls is not None:
            depth, behind = walls(proposal.points, m, gap.region)
            count = int(behind.sum())
            proposal.metrics.update(behind_neighbor=count, behind_neighbor_depth=depth)
            if count >= max(4, .005*gap.area):
                proposal.flags.append("crosses-winding")
        row["flags"] = proposal.flags
        row["diagnostics"] = proposal.metrics
        row["prediction_sha256"] = digest(proposal.points)
        back = turns_back(p, m, ~m if others is None else ~(m | others))
        if back.any():
            proposal.metrics["turns_back"] = int(back.sum())
            proposal.flags.append("turns-back")
        blockers = {"distortion", "crosses-winding", "turns-back"}
        if partial:
            known = ~m if others is None else ~(m | others)
            reasons = {}
            if back.any():
                reasons["the sheet turns back at the rim"] = m & ndi.binary_dilation(back, np.ones((5, 5)))
            if "crosses-winding" in proposal.flags:
                reasons["behind the next winding"] = m & ndi.binary_dilation(behind, np.ones((5, 5)))
            if "distortion" in proposal.flags:
                reasons["folded or stretched cells"] = unsound(proposal.points, m, others, proposal.metrics["step"])
            if proposal.support is not None:
                enough = min(SUPPORT, max(LEAST, OF_RIM*float(proposal.support[known].mean())))
                reasons["no sheet like the rim in the scan"] = m & (proposal.support < enough)
            write = m.copy()
            for where in reasons.values():
                write &= ~where
            if not np.array_equal(write, m):
                write = attached(ndi.binary_opening(write | known, np.ones((3, 3))) & write, known, min(8, gap.area))
            if 2*write.sum() >= gap.area:
                proposal.flags[:] = [f for f in proposal.flags if f not in blockers]
                if write.sum() < gap.area:
                    proposal.flags.append("partial")
                m = write
            else:
                proposal.flags.append("unsound")
            row["left_open_because"] = {k: int(v.sum()) for k, v in reasons.items() if v.any()}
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
        row["written"] = int(m.sum())
        row["left_open"] = row["missing"]-row["written"]
    out = Surface(result, enabled, surface.scale_xy, surface.uuid, surface.excluded)
    if (changed & surface.valid).any() or not np.array_equal(out.valid, surface.valid | changed):
        raise RuntimeError("Inconsistent repair mask")
    report = dict(format="recto-1", input=surface.identity(), volume=volume.description,
                  coordinate_order="XYZ, raw voxels", grid_order="row,column, half-open",
                  limits=dict(volume_bytes=volume.limit), include_flagged=include_flagged,
                  allow_masked=allow_masked, decisions=decisions, charged_bytes=volume.consumed,
                  written=int(changed.sum()), missing=sum(r["missing"] for r in decisions),
                  left_open=sum(r["left_open"] for r in decisions), changed_sha256=digest(changed),
                  xyz_sha256=digest(result), valid_sha256=digest(out.valid))
    if suspect is not None:
        report.update(suspect_sha256=digest(suspect), suspect_count=int(suspect.sum()))
    return out, changed, report
