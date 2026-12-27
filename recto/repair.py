"""Select isolated gaps without letting one repair become another's anchor."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy import ndimage as ndi

from . import evidence
from .solver import HARD
from .guard import propose, turns_back
from .plate import box
from .registration import MAX_ACTIVE, MAX_WINDOW, refinement
from .band import layout, BLOCK
from .long_repair import band_repair
from .geometry import bridge, extend, interpolate, normal_field, spacing, unit, usable_spacing
from .surface import Surface, digest
from .volume import bounds, check_memory, near_keys

RIM = 4
SUPPORT = .4            # agreement with the rim's CT profile (solver.agreement) that is always enough
OF_RIM = .6             # on faint scans this share of the rim's own agreement is enough
LEAST = .2              # but never less than this
RISK = .12              # estimated chance of being off the sheet above which a point stays open (evidence.risk)
WEAK = .05              # chance above which a written point is marked as weak
SMALL, STILL = .1, .3   # up to this share of a hole may lie above RISK, but no point above this chance
MEET = 6.               # voxels between the traced rim and the sheet followed to it before a side counts as another sheet
FAINT = 6.              # gray levels across the rim below which there is nothing to follow
NEAR_EDGE = .6          # least traced share of the rim of a hole beside the open edge of the segment
TEST_RIM = 80.          # voxels of rim that the test of a fill uses. On grids of 12 voxels and more the four points do
WIDE_GRID = 12.
TEST_REACH = 108        # voxels from the smooth fill that a solve and its test can look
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
    around: tuple | None = None        # on fine grids, the wider window in which a fill is tested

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


def eligible(surface, locations=(), allow_masked=False, near_edge=False):
    """Gaps with a switched-off point stay closed to repair.

    With `near_edge`, a gap may have open background within its rim, as long as
    most of the rim is traced.

    A point is switched off by a mark in growth_exclusions.tif or a black pixel
    in mask.tif. `allow_masked` lifts the second for -1 gaps, never the first.
    """
    valid = surface.valid
    gone = ~valid if surface.aside is None else ~valid & ~surface.aside
    labels, n = ndi.label(gone, np.ones((3, 3), int))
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
            ring = rim & ~gap.hole
            if np.any(ring & gap.others) and not (near_edge and (ring & ~gap.others).sum() >= NEAR_EDGE*ring.sum()):
                gap.reason = "other-gap-in-rim"
            elif not (surface.xyz[region][gap.hole] == -1).all():
                gap.reason = "protected-coordinates"
            elif surface.excluded is not None and surface.excluded[region][gap.hole].any():
                gap.reason = "protected-exclusion"
            elif not allow_masked and not surface.enabled[region][gap.hole].all():
                gap.reason = "protected-mask"
        yield gap


def window(surface, gap, near_edge=False):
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
    if near_edge and gap.others.any():
        # Beside the open edge the surface goes on past the traced points, and the scan box with it.
        a, b = bounds(stand_in(p, m, gap.others, True)[gap.others])
        lo, hi = np.maximum(np.minimum(lo, a), 0), np.maximum(hi, b)
    if near_edge and step < WIDE_GRID:
        gap.around = surroundings(surface, gap, step)
        if gap.around is not None:
            q, hole, _, _ = gap.around
            a, b = bounds(q[~hole])
            lo, hi = np.maximum(np.minimum(lo, a), 0), np.maximum(hi, b)
    return p, m, lo, hi


def surroundings(surface, gap, step):
    """A window with 80 voxels of rim: (surface with stand-ins, the gap in it, its other gaps, where `region` starts).

    None when too little of that rim is traced to say anything about a fill.
    """
    n = int(np.ceil(TEST_RIM/step))
    at = tuple(slice(max(0, r.start-n), min(size, r.stop+n)) for r, size in zip(gap.box, surface.valid.shape))
    start = tuple(r.start-a.start for r, a in zip(gap.region, at))
    if min(start) < 0 or np.prod([r.stop-r.start for r in at]) > MAX_WINDOW:
        return None
    hole = np.zeros([r.stop-r.start for r in at], bool)
    hole[tuple(slice(s, s+n) for s, n in zip(start, gap.hole.shape))] = gap.hole
    others = ~surface.valid[at] & ~hole
    half = max(1, n//2)
    ring = np.pad(hole, half)
    ring = widen(ring, half) & ~ring
    if (ring & np.pad(~others & ~hole, half)).sum() < NEAR_EDGE*ring.sum():
        return None
    return stand_in(surface.xyz[at], hole, others, True), hole, others, start


def stand_in(p, m, others, straight=False):
    """The window with other gaps bridged, so that a solve has geometry everywhere.

    With `straight` the surface goes on beyond the last traced points. Beside the
    open edge of a segment a plain bridge puts all its points in one place.
    """
    if not others.any():
        return p
    method = extend if straight else bridge
    q = method(np.where((m | others)[..., None], 0, p), m | others)
    q = np.maximum(q, 0.).astype(np.float32)
    return np.where(m[..., None], np.float32(-1), np.where(others[..., None], q, p))


def plan(surface, locations=(), allow_masked=False, near_edge=False):
    usable_spacing(surface.xyz, surface.valid)
    for gap in eligible(surface, locations, allow_masked, near_edge):
        row = gap.info()
        if not gap.reason:
            try:
                p, m, lo, hi = window(surface, gap, near_edge)
                row.update(lo_xyz=lo.tolist(), hi_xyz=hi.tolist(),
                           mode="band" if gap.band is not None else "local",
                           crop_bytes=math.prod((hi-lo).tolist()))
                if gap.band is not None:
                    keys = np.argwhere(gap.band) + lo[::-1]//BLOCK
                    row["initial_tile_bytes"] = len(keys)*BLOCK**3
                    row["initial_remote_bytes"] = len(np.unique(keys//(128//BLOCK),axis=0))*128**3
                elif row["crop_bytes"] > DENSE or near_edge and saving(gap, p, m, lo, hi):
                    keys = gap.blocks if near_edge and gap.blocks is not None else near(stand_in(p, m, gap.others), m, lo, hi)
                    gap.blocks = keys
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


def saving(gap, p, m, lo, hi):
    """Keep the blocks near the surface if that is fewer than the whole box holds."""
    q, hole = gap.around[:2] if gap.around else (stand_in(p, m, gap.others, True), m)
    keys = near(q, hole, lo, hi, TEST_REACH)
    if len(keys) >= np.prod((hi-1)//128-lo//128+1):
        return False
    gap.blocks = keys
    return True


def doubtful(danger, hole):
    """Points to leave open. A small doubtful part inside a good fill is closed with it, and marked as weak."""
    high = hole & (danger > RISK)
    if high.sum() <= SMALL*hole.sum() and danger[hole].max() <= STILL:
        return np.zeros_like(hole)
    return high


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


def points(voxels, step, least=0):
    """A length in voxels as a number of grid points."""
    return max(least, int(round(voxels/step)))


def widen(mask, n):
    return ndi.binary_dilation(mask, np.ones((2*n+1,)*2)) if n else mask


def attached(write, known, least=8):
    """Drop pieces of a fill that touch traced points along fewer than `least` points."""
    labels, n = ndi.label(write)
    touching = write & ndi.binary_dilation(known)
    contact = np.bincount(labels[touching], minlength=n+1)
    return write & (contact[labels] >= least)


def near(p, hole, lo, hi, reach=60):
    """The blocks of the box within reach of any solve on this window."""
    base = interpolate(p, hole).astype(float)
    n = normal_field(base, 2.)
    t = np.arange(-reach, reach+1, 12)
    corners = 12*np.array(np.meshgrid(*[(-1, 1)]*3)).reshape(3, -1).T
    found = []
    for i in range(0, len(base), 16):       # strips, to keep the sample positions small
        band = base[i:i+16, :, None]+n[i:i+16, :, None]*t[:, None]
        found.append(near_keys(lo, hi, (band[..., None, :]+corners).reshape(-1, 3)))
    return np.unique(np.concatenate(found), axis=0)


def repair(surface, volume, *, locations=(), include_flagged=False, allow_masked=False,
           solver=propose, suspect=None, walls=None, partial=False, tested=False):
    """All source observations, including deliberately masked XYZ, remain fixed.

    `walls(xyz, hole, region)` may return the depth and a mask of proposed points
    that land behind a neighboring winding of the same surface. With `partial`,
    a gap keeps its sound points and leaves the unsound ones open, provided at
    least half of the gap is sound.

    With `tested`, soundness is measured on the gap itself (recto.evidence) and
    not by likeness to the rim alone, and the rules that used to count points
    count voxels, so that they mean the same at 4 and at 20 voxels per point.
    """
    result = surface.xyz.copy()
    enabled = surface.enabled.copy()
    changed = np.zeros_like(enabled)
    if suspect is not None and (suspect.shape != enabled.shape or suspect.dtype != bool
                                or np.any(suspect) or np.shares_memory(suspect, surface.enabled)):
        raise ValueError("Provide an empty independent boolean review mask")
    decisions = []
    for gap,row in plan(surface, locations, allow_masked, tested):
        decisions.append(row)
        row.update(written=0, left_open=row["missing"])
        if gap.reason:
            continue
        p = surface.xyz[gap.region]
        m = gap.hole
        others = gap.others if gap.others.any() else None
        p = stand_in(p, m, gap.others, tested)
        lo, hi = np.array(row["lo_xyz"]), np.array(row["hi_xyz"])
        try:
            if gap.band is not None:
                proposal = band_repair(p, volume, lo, hi, gap.band, row)
            else:
                if gap.blocks is not None:
                    ct, source = volume.read_blocks(lo, hi, gap.blocks)
                    if tested:
                        ct = ct.dense()
                else:
                    ct, source = volume.read(lo, hi)
                row.update(source)
                proposal = solver(p, ct, lo) if others is None else solver(p, ct, lo, others)
        except ValueError as e:
            row["skip"] = str(e)
            continue
        known = ~m if others is None else ~(m | others)
        danger = None
        step = proposal.metrics.get("step", 0.)
        if tested and gap.band is None and proposal.support is not None and (step >= WIDE_GRID or gap.around is not None):
            q, hole, seen, support, inner = proposal.points, m, known, proposal.support, (slice(None), slice(None))
            if gap.around is not None:
                q, hole, away, start = gap.around
                inner = tuple(slice(s, s+n) for s, n in zip(start, m.shape))
                q, support, seen = q.copy(), np.zeros(hole.shape), ~hole & ~away
                q[hole], support[inner] = proposal.points[m], proposal.support
            try:
                table, closure = evidence.measure(ct, q.astype(float)-lo, hole, seen, step, support)
            except ValueError as e:
                row["skip"] = str(e)
                continue
            danger = evidence.risk(table, hole, step)[inner]
            meets = evidence.by_side(closure, hole)
            proposal.metrics.update(risk_max=float(danger[m].max()), risk_mean=float(danger[m].mean()),
                                    rim_missed_by=float(np.nanmean(np.abs(closure))), sides_missed_by=meets)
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
        back = turns_back(p, m, known)
        if back.any():
            proposal.metrics["turns_back"] = int(back.sum())
            proposal.flags.append("turns-back")
        blockers = {"distortion", "crosses-winding", "turns-back"}
        if partial:
            reasons = {}
            # At 4 voxels per point these are the two points, three points and eight points of before.
            margin, strip, contact = ((points(8, step), points(12, step, 1), points(32, step, 2)) if danger is not None
                                      else (2, 3, 8))
            if back.any():
                reasons["the sheet turns back at the rim"] = m & widen(back, margin)
            if "crosses-winding" in proposal.flags:
                reasons["behind the next winding"] = m & widen(behind, margin)
            if "distortion" in proposal.flags:
                reasons["folded or stretched cells"] = unsound(proposal.points, m, others, proposal.metrics["step"])
            if danger is not None and proposal.metrics.get("rim_contrast", FAINT) < FAINT:
                reasons["the scan shows nothing at the rim"] = m.copy()
            if danger is not None:
                apart = max(map(abs, meets), default=0.) >= MEET
                reasons["its sides lie on different sheets" if apart else "the scan does not carry the sheet across"] = (
                    doubtful(danger, m))
            elif proposal.support is not None:
                enough = min(SUPPORT, max(LEAST, OF_RIM*float(proposal.support[known].mean())))
                reasons["no sheet like the rim in the scan"] = m & (proposal.support < enough)
            write = m.copy()
            for where in reasons.values():
                write &= ~where
            if not np.array_equal(write, m):
                write = attached(ndi.binary_opening(write | known, np.ones((strip, strip))) & write, known,
                                 min(contact, gap.area))
            if 2*write.sum() >= gap.area:
                proposal.flags[:] = [f for f in proposal.flags if f not in blockers]
                if write.sum() < gap.area:
                    proposal.flags.append("partial")
                m = write
            else:
                proposal.flags.append("unsound")
            row["left_open_because"] = {k: int(v.sum()) for k, v in reasons.items() if v.any()}
        if danger is not None:
            # An uneven rim is no reason by itself: its bad cells are left open above, and the fill was tested.
            proposal.flags[:] = ["uneven-rim" if f == "severe-irregularity" else f for f in proposal.flags]
        if HARD.intersection(proposal.flags):
            row["skip"] = "refused"
            continue
        if proposal.flags and not include_flagged:
            row["skip"] = "review"
            continue
        if suspect is not None:
            suspect[gap.region][m] = proposal.suspect[m] if danger is None else (danger[m] > WEAK) | proposal.suspect[m]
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
