"""Apply a fixed area schedule without modifying the original solver."""
from __future__ import annotations

from recto.repair import plan, repair
from .budget import schedule, cost


class Scheduled:
    """Filter the existing local reads in order. No CT is fetched during planning."""

    def __init__(self, volume, rows, selected):
        self.volume = volume
        self.limit = volume.limit
        self.description = volume.description
        self.pending = [row for row in rows if not row["skip"]]
        self.done = 0
        self.selected = set(selected)

    @property
    def consumed(self):
        return self.volume.consumed

    def read(self, lo, hi):
        self._gate(lo, hi)
        return self.volume.read(lo, hi)

    def read_blocks(self, lo, hi, keys):
        self._gate(lo, hi)
        return self.volume.read_blocks(lo, hi, keys)

    def _gate(self, lo, hi):
        row = self.pending[self.done]
        self.done += 1
        if row["lo_xyz"] != lo.tolist() or row["hi_xyz"] != hi.tolist():
            raise RuntimeError("The repair tried to read a different CT box than planned")
        if row["component"] not in self.selected:
            if cost(row, self.description):
                raise ValueError("Skipped by area schedule")
            # Report the original reason for protected and out-of-extent boxes.
            if "blocks" in row:
                lo, hi = row["near_lo_xyz"], row["near_hi_xyz"]
            if any(a < 0 or a >= b or b > n for a, b, n in zip(lo, hi, self.description["shape_zyx"][::-1])):
                raise ValueError("CT box outside array")
            raise ValueError("Storage chunk intersects reserved z")


def prioritize(source, volume, *, locations=(), allow_masked=False, **settings):
    if not volume.remote or volume.consumed:
        raise ValueError("Area scheduling needs an unused public scan reader")
    rows = [row for _, row in plan(source, locations, allow_masked, settings.get("tested", False))]
    choice = schedule(rows, volume.description, volume.limit)
    if choice is None:
        reader = volume
        summary = dict(policy="default", reason="Adaptive band reads present")
    else:
        reader = Scheduled(volume, rows, choice["area"])
        selected = reader.selected
        sizes = [q for q in rows if q["component"] in selected]
        summary = dict(policy="area", selected=choice["area"], default=choice["default"],
                       planned_nodes=sum(q["missing"] for q in sizes),
                       planned_bytes=sum(q["initial_remote_bytes"] for q in sizes))
    result, changed, report = repair(source, reader, locations=locations,
                                     allow_masked=allow_masked, **settings)
    if choice is not None:
        if reader.done != len(reader.pending) or reader.consumed != summary["planned_bytes"]:
            raise RuntimeError("CT read count or charge differs from the area schedule")
    report["schedule"] = summary
    return result, changed, report
