"""Repeat the test on real holes: fetch a published PHerc. 814 segment, fill it, compare with results/real_holes.csv.

With --twins, the same shapes cut out of intact parts of the segment (results/twins.json)
are filled as well and scored against the trace. A point is missed when it lies more than
4 voxels from the trace along its normal. One segment reads 3 to 6 GiB of public scan, with the twins 8 to 15.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from mend.access import Scan
from mend.fill import fill
from recto import surface
from recto.geometry import unit
from recto.surface import Surface
from recto.volume import HOST

RESULTS = Path(__file__).parent.parent/"results"
SCAN = "PHerc0814"


def fetch(name, folder):
    """The four files of a published segment, from the public bucket."""
    import requests
    target = folder/f"{name}.tifxyz"
    if target.exists():
        return target
    listing = requests.get(HOST, params={"list-type": "2", "prefix": f"{SCAN}/segments/{name}", "delimiter": "/"}, timeout=60).text
    start = listing.index("<CommonPrefixes><Prefix>")+len("<CommonPrefixes><Prefix>")
    base = HOST+listing[start:listing.index("<", start)]+f"mesh/{name}-on-20250804134230-9.362um.tifxyz/"
    files = {}
    for part in ("meta.json", "x.tif", "y.tif", "z.tif"):
        reply = requests.get(base+part, timeout=60)
        reply.raise_for_status()
        files[part] = reply.content
    target.mkdir(parents=True)
    for part, content in files.items():
        (target/part).write_bytes(content)
    return target


def holes(valid):
    """Enclosed holes, joined over corners, with the numbers used in the lists."""
    labels, n = ndi.label(~valid, np.ones((3, 3), int))
    edge = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    return labels, [k for k in range(1, n+1) if k not in edge]


def cut_twins(source, records):
    """The surface with the twins cut out, and their numbers on the grid."""
    labels, _ = holes(source.valid)
    twin = np.zeros(labels.shape, int)
    for r in records:
        shape = np.argwhere(labels == r["hole"])
        at = shape-shape.min(0)+r["at"]
        if not source.valid[tuple(at.T)].all():
            raise ValueError("The twins belong to another version of this segment")
        twin[tuple(at.T)] = r["twin"]
    xyz = source.xyz.copy()
    xyz[twin > 0] = -1
    return Surface(xyz, source.enabled.copy(), source.scale_xy, source.uuid), twin


def distances(source, xyz):
    """Signed distance of every point to the trace, along the trace's normal smoothed over one point."""
    v = source.valid.astype(float)
    p = np.where(source.valid[..., None], source.xyz, 0).astype(float)
    p = np.stack([ndi.gaussian_filter(p[..., k], 1.) for k in range(3)], -1)/np.maximum(ndi.gaussian_filter(v, 1.), 1e-6)[..., None]
    down, right = np.gradient(p, axis=(0, 1))
    return ((xyz-source.xyz.astype(float))*unit(np.cross(right, down))).sum(-1)


def run(source, limit):
    with Scan(SCAN, limit, whole=True) as ct:
        out, changed, _, _ = fill(source, ct, keep_rim=True)
    return out, changed


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("segment", help="For example 20250930083742")
    p.add_argument("--fetch", action="store_true", help="Read from the public bucket. See NOTICE.md for the terms")
    p.add_argument("--folder", type=Path, default=Path("real-holes"), help="Keeps the published segment")
    p.add_argument("--twins", action="store_true", help="Also fill and score the hidden twins")
    p.add_argument("--max-read-mib", type=int, default=20_000)
    args = p.parse_args(argv)
    with (RESULTS/"real_holes.csv").open(newline="") as f:
        listed = {int(r["hole"]): r for r in csv.DictReader(f) if r["segment"] == args.segment}
    if not listed:
        p.error("Not one of the five test segments: 20250925161630 20250925182632 20250926165636 20250926203608 20250930083742")
    if not args.fetch:
        print(f"{len(listed)} holes. Add --fetch to read the segment and the scan.")
        return 0
    source = surface.read(fetch(args.segment, args.folder))
    out, changed = run(source, args.max_read_mib)
    labels, numbers = holes(source.valid)
    written = {k: int((changed & (labels == k)).sum()) for k in numbers}
    whole = sum(written[k] == int((labels == k).sum()) for k in numbers)
    same = sum(written[k] == int(listed[k]["new"]) for k in numbers)
    if not np.array_equal(out.xyz[source.valid], source.xyz[source.valid]):
        raise AssertionError("A traced point moved")
    print(f"{whole} of {len(numbers)} holes completed, {sum(written.values())} points written. "
          f"{same} holes as listed in results/real_holes.csv. No traced point moved.")
    if args.twins:
        damaged, twin = cut_twins(source, json.loads((RESULTS/"twins.json").read_text())[args.segment])
        out, changed = run(damaged, args.max_read_mib)
        hit = changed & (twin > 0)
        off = np.abs(distances(source, out.xyz))
        count = [int((twin == k).sum()) for k in range(1, twin.max()+1)]
        done = sum(int((hit & (twin == k)).sum()) == n for k, n in enumerate(count, 1))
        print(f"{done} of {len(count)} hidden twins completed. {int((off[hit] > 4).sum())} of {int(hit.sum())} points missed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
