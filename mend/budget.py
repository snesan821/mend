"""Optional area scheduling for bounded public CT reads. Decisions depend on geometry alone."""
from __future__ import annotations

from math import prod

CHUNK = 128**3


def cost(row, entry):
    """Charge the entire crop, including repeated chunks. Skip protected blocks."""
    if row["skip"]:
        return 0
    if row["mode"] != "local":
        raise ValueError("Adaptive band reads need the default schedule")
    # A large box is read in blocks near the surface. Their extent counts, not the box.
    low, high = (row["near_lo_xyz"], row["near_hi_xyz"]) if "blocks" in row else (row["lo_xyz"], row["hi_xyz"])
    shape = entry["shape_zyx"][::-1]
    if not len(low) == len(high) == len(shape) == 3:
        raise ValueError("Expected three scan dimensions")
    if not all(0 <= a < b <= n for a, b, n in zip(low, high, shape)):
        return 0
    ceiling = entry["exclude_z"]
    if ceiling and (high[2] + 127) // 128 * 128 > ceiling:
        return 0
    if "blocks" in row:
        return row["blocks"]*CHUNK
    size = prod((b - 1) // 128 - a // 128 + 1 for a, b in zip(low, high)) * CHUNK
    if size != row["initial_remote_bytes"]:
        raise ValueError("Plan cost and chunk extents disagree")
    return size


def schedule(rows, entry, limit):
    """Return component IDs for both schedules. None means adaptive reads are present."""
    if limit <= 0:
        raise ValueError("Expected a positive read budget")
    rows = list(rows)
    if any(not row["skip"] and row["mode"] == "band" for row in rows):
        return None
    # State at exact byte count -> (nodes, components, negative IDs). With the
    # usual limit there are at most 129 states including the empty set.
    states = {0: (0, 0, ())}
    available = limit
    default = []
    prev = 0
    for row in rows:
        index, nodes = row["component"], row["missing"]
        if index <= prev or nodes <= 0:
            raise ValueError("Expected ordered distinct components and positive areas")
        prev = index
        charge = cost(row, entry)
        if not charge or charge > limit:
            continue
        if charge <= available:
            default.append(index)
            available -= charge
        for used in sorted(states, reverse=True):
            after = used + charge
            if after <= limit:
                area, count, ids = states[used]
                candidate = (area + nodes, count + 1, ids + (-index,))
                if after not in states or candidate > states[after]:
                    states[after] = candidate
    _, _, _, selected = max((n, m, -b, ids) for b, (n, m, ids) in states.items())
    return {"default": default, "area": [-i for i in selected]}
