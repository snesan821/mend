"""Long narrow slits, including those that run off the edge of the segment.

A slit is a short run of missing points with measured points at both ends whose
3D distance matches the number of missing steps. The surface is continuous
there and only the points were lost. Slits are cut loose from open background,
solved in overlapping pieces, and blended where pieces overlap. A hole with a
switched-off point stays open as a whole, as in the normal mode.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from recto.geometry import bridge, interpolate, usable_spacing
from recto.guard import propose
from recto.repair import RIM, clusters
from recto.solver import HARD
from recto.surface import Surface, digest
from recto.volume import bounds

WIDEST = 12        # missing points across
PIECE = 64         # points along the slit written from one solve
OVERLAP = 16       # further points solved on both ends and blended
TOLERANCE = .15    # allowed mismatch between 3D distance and missing steps


def switched_off(surface, allow_masked=False):
    """Points that must stay open: excluded, hidden with their position kept, or black in the mask."""
    off = ~surface.enabled & (~(surface.xyz == -1).all(-1) | (not allow_masked))
    return off if surface.excluded is None else off | (surface.excluded & ~surface.valid)


def closed_holes(surface, allow_masked=False):
    """Every point of the holes that hold a switched-off point, and for each such hole the reason.

    Holes with fewer than four traced points between them count as one, as in
    recto.repair. The result is a grid of hole numbers, 0 elsewhere.
    """
    off = switched_off(surface, allow_masked)
    if not off.any():
        return np.zeros(off.shape, int), {}
    labels, n = ndi.label(~surface.valid, np.ones((3, 3), int))
    labels = clusters(labels, n)[labels]
    marks = np.zeros_like(off) if surface.excluded is None else surface.excluded & off
    hidden = off & ~(surface.xyz == -1).all(-1)
    why = {}
    for cells, reason in ((off, "protected-mask"), (marks, "protected-exclusion"), (hidden, "protected-coordinates")):
        why.update((int(k), reason) for k in np.unique(labels[cells]))
    return np.where(np.isin(labels, list(why)), labels, 0), why


def runs(valid, xyz, step, widest=WIDEST, tolerance=TOLERANCE):
    """Missing cells in short row runs whose two ends are the right distance apart."""
    w = valid.shape[1]
    index = np.arange(w)
    left = np.maximum.accumulate(np.where(valid, index, -1), axis=1)
    right = np.minimum.accumulate(np.where(valid, index, w)[:, ::-1], axis=1)[:, ::-1]
    ok = ~valid & (left >= 0) & (right < w) & (right-left-1 <= widest)
    r, c = np.nonzero(ok)
    a, b = left[r, c], right[r, c]
    span = np.linalg.norm(xyz[r, a].astype(float)-xyz[r, b], axis=1)/((b-a)*step)
    out = np.zeros_like(valid)
    keep = np.abs(span-1) <= tolerance
    out[r[keep], c[keep]] = True
    return out


def across(cells, elsewhere):
    """Straight lines between the two ends of every row run in `cells`.

    An end is a measured point, or a stand-in where another slit crosses.
    `elsewhere` holds both.
    """
    out = elsewhere.copy()
    for r in np.flatnonzero(cells.any(1)):
        edge = np.diff(np.concatenate(([0], cells[r].astype(int), [0])))
        for a, b in zip(np.flatnonzero(edge == 1)-1, np.flatnonzero(edge == -1)):
            if a >= 0 and b < cells.shape[1]:
                t = np.arange(1, b-a)[:, None]/(b-a)
                out[r, a+1:b] = elsewhere[r, a]*(1-t)+elsewhere[r, b]*t
    return out


def find(surface, widest=WIDEST, tolerance=TOLERANCE, allow_masked=False, skipped=None):
    """List of (label, box, axis, labels), longest first. Axis 0 means the slit runs along the rows.

    `skipped`, a dictionary, receives the holes that have narrow parts but are
    switched off, with the reason.
    """
    valid = surface.valid
    step = usable_spacing(surface.xyz, valid)
    closed, why = closed_holes(surface, allow_masked)
    found = []
    for axis in (0, 1):
        v, p = (valid, surface.xyz) if axis == 0 else (valid.T, surface.xyz.transpose(1, 0, 2))
        cells = runs(v, p, step, widest, tolerance)
        if why:
            hole = closed if axis == 0 else closed.T
            if skipped is not None:
                skipped.update((int(k), why[k]) for k in np.unique(hole[cells]) if k)
            cells &= hole == 0
        labels, n = ndi.label(cells, np.ones((3, 3), int))
        for k, box in enumerate(ndi.find_objects(labels), 1):
            found.append((k, box, axis, labels))
    # A cell that qualifies in both directions belongs to the longer slit. The other
    # slit loses the whole run, so that every run keeps measured points at both ends.
    along = np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0]])
    taken = np.zeros(valid.shape, bool)
    unique = []
    for k, box, axis, labels in sorted(found, key=lambda f: f[1][0].start-f[1][0].stop):
        view = taken if axis == 0 else taken.T
        mine = labels[box] == k
        part, _ = ndi.label(mine, along)
        crossed = np.unique(part[mine & view[box]])
        if len(crossed):
            mine &= ~np.isin(part, crossed)
        if mine.any():
            view[box] |= mine
            labels[box][(labels[box] == k) & ~mine] = 0
            unique.append((k, box, axis, labels))
    return unique


def solve(surface, volume=None, *, widest=WIDEST, include_flagged=False, only=None, allow_masked=False, skipped=None):
    """Fill slits. Without a volume the fill is smooth (biharmonic) and uses geometry alone."""
    result = surface.xyz.copy()
    changed = np.zeros(surface.valid.shape, bool)
    suspect = np.zeros_like(changed)
    records = []
    for number, (k, box, axis, labels) in enumerate(find(surface, widest, allow_masked=allow_masked, skipped=skipped), 1):
        if only is not None and number not in only:
            continue
        xyz = surface.xyz if axis == 0 else surface.xyz.transpose(1, 0, 2)
        valid = surface.valid if axis == 0 else surface.valid.T
        length = box[0].stop-box[0].start
        total = np.zeros((length, box[1].stop-box[1].start, 3))
        weight = np.zeros(total.shape[:2])
        marks = np.zeros(total.shape[:2], bool)
        pieces = max(1, int(round(length/PIECE)))
        cuts = np.linspace(0, length, pieces+1).round().astype(int)
        row = dict(slit=number, along="rows" if axis == 0 else "columns", missing=int((labels[box] == k).sum()),
                   box=[int(box[i].start if e == 0 else box[i].stop) for e in (0, 1) for i in ((0, 1) if axis == 0 else (1, 0))],
                   pieces=[])
        for a, b in zip(cuts, cuts[1:]):
            lo, hi = max(0, a-OVERLAP), min(length, b+OVERLAP)
            # Past an end that opens into background there is nothing to hold on to.
            first, last = box[0].start+lo, box[0].start+hi
            above, below = valid[max(0, first-RIM):first, box[1]], valid[last:last+RIM, box[1]]
            before = RIM if lo or (above.size and above.any(0).all()) else 0
            after = RIM if hi < length or (below.size and below.any(0).all()) else 0
            region = (slice(max(0, first-before), min(valid.shape[0], last+after)),
                      slice(max(0, box[1].start-RIM), min(valid.shape[1], box[1].stop+RIM)))
            hole = labels[region] == k
            top = box[0].start+lo-region[0].start
            hole[:top] = False
            hole[top+hi-lo:] = False
            whole = hole.copy()
            for edge in (np.s_[:2], np.s_[-2:], np.s_[:, :2], np.s_[:, -2:]):
                hole[edge] = False
            if not hole.any():
                continue
            others = ~valid[region] & ~hole
            p = xyz[region]
            stand_in = across(whole, bridge(np.where((hole | others)[..., None], 0, p), hole | others))
            d = np.where(hole[..., None], np.float32(-1),
                         np.where(others[..., None], stand_in, p)).astype(np.float32)
            piece = dict(rows=[int(box[0].start+lo), int(box[0].start+hi)], missing=int(hole.sum()), skip="", flags=[])
            row["pieces"].append(piece)
            mark = np.zeros_like(hole)
            if volume is None:
                points = interpolate(d, hole)
            else:
                low, high = bounds(d[~hole])
                try:
                    ct, source = volume.read(low, high)
                    estimate = propose(d, ct, low, others if others.any() else None)
                except ValueError as e:
                    piece["skip"] = str(e)
                    continue
                piece.update(charged_bytes=source["charged_bytes"], ct_sha256=source["ct_sha256"], flags=estimate.flags)
                if HARD.intersection(estimate.flags) or (estimate.flags and not include_flagged):
                    piece["skip"] = "refused" if HARD.intersection(estimate.flags) else "review"
                    continue
                points, mark = estimate.points, estimate.suspect
            # The first and last rows of the grid have no rim beyond them. Join their two sides directly.
            points = np.where(hole[..., None], points, stand_in)
            r, c = np.nonzero(whole)
            at = r+region[0].start-box[0].start, c+region[1].start-box[1].start
            # Full weight inside the piece, falling to zero across the overlap.
            ramp = np.ones(len(r))
            if lo:
                ramp = np.minimum(ramp, (at[0]-lo+1)/(2*OVERLAP+1))
            if hi < length:
                ramp = np.minimum(ramp, (hi-at[0])/(2*OVERLAP+1))
            total[at] += ramp[:, None]*points[r, c]
            weight[at] += ramp
            marks[at] |= mark[r, c]
        done = weight > 0
        local = np.zeros_like(total, dtype=np.float32)
        local[done] = (total[done]/weight[done][:, None])
        for target, value in ((result, local), (changed, done), (suspect, marks & done)):
            view = target if axis == 0 else np.swapaxes(target, 0, 1)
            view[box][done] = value[done] if target is result else True if target is changed else value[done]
        row["written"] = int(done.sum())
        row["left_open"] = row["missing"]-row["written"]
        records.append(row)
    out = Surface(result, surface.enabled | changed, surface.scale_xy, surface.uuid, surface.excluded)
    if (changed & surface.valid).any():
        raise RuntimeError("A slit repair touched a measured point")
    return out, changed, suspect, records
