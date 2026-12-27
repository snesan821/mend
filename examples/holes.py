"""The 280 hidden holes of the README: fill them again, score them, print the table.

Everything comes from public data. `holes.npz` holds the 40 places, each a
51 x 51 window of one ATLAS-15k trace (Samir Lerognon, MIT) at 4 voxels per
point. `holes.csv` lists the 280 holes with the counts to expect. The scan
around each place is read from the Vesuvius Challenge's public bucket.

A point is missed when it lies more than 4 voxels from the trace, measured
along the trace's normal.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import tifffile

from mend.access import Scan
from mend.fill import fill
from mend.targets import targets
from recto import surface
from recto.geometry import interpolate
from recto.guard import propose
from recto.surface import Surface, digest
from recto.volume import Volume, bounds, chunk_ranges
from .reproduce import metrics, records, require

HERE = Path(__file__).parent
CENTER = 25
COLUMNS = ("trace", "part", "row", "scan", "ct_sha256", "hole", "points", "mend_missed", "smooth_missed",
           "command_written", "command_missed")      # default_* in the list are the counts of version 1.2


def shapes():
    """Seven masks, all centered on the same point. The numbers are widths in voxels."""
    y, x = np.mgrid[-CENTER:CENTER+1, -CENTER:CENTER+1]
    for v in (40, 80, 160):
        n = v//8
        yield f"square{v}", np.maximum(abs(x), abs(y)) <= n
        yield f"disc{v}", x*x+y*y <= n*n
    yield "slit48x120", (abs(x) <= 6) & (abs(y) <= 15)


def sites():
    with np.load(HERE/"holes.npz", allow_pickle=False) as z:
        return [dict(trace=str(t), scan=str(s), part=int(p), row=int(r), xyz=w)
                for t, s, p, r, w in zip(z["trace"], z["scan"], z["part"], z["row"], z["xyz"])]


def box(site):
    shape = np.array(targets()[site["scan"]]["shape_zyx"])[::-1]
    lo, hi = bounds(site["xyz"].reshape(-1, 3))
    return np.maximum(lo, 0), np.minimum(hi, shape)


def cost(site):
    return int(np.prod([len(r) for r in chunk_ranges(*box(site))]))*128**3


def scan_box(site, checksum, cache, fetch):
    """The scan around one place, from the cache or the public bucket, checked either way."""
    lo, hi = box(site)
    path = cache/f"{site['trace']}.npy" if cache else None
    if path and path.exists():
        ct = np.load(path, allow_pickle=False)
    else:
        require(fetch, f"No saved scan box for {site['trace']}. Read the data terms in NOTICE.md, then add --fetch")
        with Scan(site["scan"], limit_mib=cost(site)//2**20) as volume:
            ct, _ = volume.read(lo, hi)
        if path:
            cache.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(".part.npy")
            np.save(part, ct)
            part.replace(path)
    require(not checksum or digest(ct) == checksum, f"The scan box of {site['trace']} differs from the one that was scored")
    return ct


class Crop(Volume):
    def __init__(self, ct):
        self.array, self.origin, self.remote, self.client = ct, np.zeros(3, np.int64), False, None
        self.shape, self.consumed, self.limit = np.array(ct.shape[::-1]), 0, 2**50
        self.description = {}


def estimates(xyz, origin, hole, ct):
    """The solver's proposal and the smooth fill for one hole, both before anything is left open."""
    r = np.abs(np.argwhere(hole)-CENTER).max(0)+5
    cut = tuple(slice(CENTER-k, CENTER+k+1) for k in r)
    ref, m = xyz[cut], hole[cut]
    d = ref.copy()
    d[m] = -1
    lo, hi = bounds(d[~m])
    part = np.ascontiguousarray(ct[tuple(slice(a, b) for a, b in zip(lo-origin, hi-origin))[::-1]])
    smooth = (interpolate(d-lo.astype(float), m)+lo).astype("f4")
    return tuple(metrics(ref, x, m)["gt4"] for x in (propose(d, part, lo).points, smooth))


def missed(local, out, where):
    """Points of `where` that lie more than 4 voxels from the trace along its normal."""
    r, c = np.nonzero(where)
    t = local.astype(float)
    n = np.cross(t[r, c+1]-t[r, c-1], t[r+1, c]-t[r-1, c])
    n /= np.linalg.norm(n, axis=1)[:, None]
    return int((np.abs(((out[r, c]-t[r, c])*n).sum(1)) > 4).sum())


def native(program, folder, damaged, ct):
    """The same hole through vc_mend: (points, filled, review), or None when it fills nothing."""
    import zarr
    if not (folder/"ct.zarr").exists():
        zarr.create_array(str(folder/"ct.zarr"/"0"), data=ct, chunks=(128,)*3, zarr_format=2, compressors=None,
                          chunk_key_encoding=dict(name="v2", separator="/"))
        (folder/"ct.zarr"/".zgroup").write_text(json.dumps(dict(zarr_format=2)))
    with tempfile.TemporaryDirectory(dir=folder) as name:
        t = Path(name)
        surface.write(t/"in", damaged)
        run = subprocess.run([str(program), "--volume", str(folder/"ct.zarr"), "--input", str(t/"in"), "--output", str(t/"out")],
                             capture_output=True, text=True)
        if run.returncode == 2:
            return None
        require(run.returncode == 0, f"vc_mend failed: {run.stderr.strip()}")
        q = {k: tifffile.imread(t/"out"/f"{k}.tif") for k in ("x", "y", "z", "mend_filled", "mend_review")}
        return np.stack([q[k] for k in "xyz"], -1), q["mend_filled"] > 0, q["mend_review"] > 0


def score(site, checksum, args, folder):
    ct = scan_box(site, checksum, args.cache, args.fetch)
    # The normal command works in the coordinates of the crop, so that both programs read the same small file.
    origin = box(site)[0]
    local = (site["xyz"]-origin).astype("f4")
    for name, hole in shapes():
        mend, smooth = estimates(site["xyz"], origin, hole, ct)
        p = local.copy()
        p[hole] = -1
        damaged = Surface(p, np.ones(hole.shape, bool), [.25, .25], site["trace"])
        out, changed, suspect, _ = fill(damaged, Crop(ct), keep_rim=True)      # as the command does
        row = dict(trace=site["trace"], part=site["part"], row=site["row"], scan=site["scan"], ct_sha256=digest(ct), hole=name,
                   points=int(hole.sum()), mend_missed=mend, smooth_missed=smooth,
                   command_written=int((changed & hole).sum()), command_missed=missed(local, out.xyz, changed & hole))
        if args.vc_mend:
            q = native(args.vc_mend, folder, damaged, ct)
            xyz, filled, review = (p, hole & False, hole & False) if q is None else q
            both = filled & changed
            row.update(native_missed=missed(local, xyz, filled & hole), native_written=int((filled & hole).sum()), writes=int(changed.sum()),
                       same_mask=bool(np.array_equal(filled, changed) and np.array_equal(review, suspect)),
                       same_bits=int((xyz[both] == out.xyz[both]).all(-1).sum()),
                       apart=float(np.linalg.norm(xyz[both].astype(float)-out.xyz[both], axis=-1).max(initial=0)))
        yield row


def table(rows):
    print(f"{'':30}{'holes':>6}{'points':>9}{'Mend missed':>18}{'smooth missed':>18}{'whole: Mend':>13}{'smooth':>8}")
    for name, use in (("All", lambda r: True), ("40 to 120 voxels across", lambda r: "160" not in r["hole"]),
                      ("160 voxels across", lambda r: "160" in r["hole"])):
        q = [r for r in rows if use(r)]
        n = sum(r["points"] for r in q)
        cells = [f"{sum(r[k] for r in q):,} ({100*sum(r[k] for r in q)/n:.2f}%)" for k in ("mend_missed", "smooth_missed")]
        whole = [sum(r[k] == 0 for r in q) for k in ("mend_missed", "smooth_missed")]
        print(f"{name:30}{len(q):6}{n:9,}{cells[0]:>18}{cells[1]:>18}{whole[0]:13}{whole[1]:8}")
    done = [r for r in rows if r["command_written"]]
    n, w = sum(r["points"] for r in done), sum(r["command_written"] for r in done)
    if w:
        print(f"\nThe normal command on the same windows fills {len(done)} holes, {sum(r['command_written'] == r['points'] for r in done)} completely: "
              f"{w:,} of their {n:,} points.\n{sum(r['command_missed'] for r in done):,} of those are missed "
              f"({100*sum(r['command_missed'] for r in done)/w:.2f}%). It fills nothing in the other {len(rows)-len(done)}.")
    if rows and "native_missed" in rows[0]:
        print(f"\nvc_mend: same points filled and marked in {sum(r['same_mask'] for r in rows)} of {len(rows)} holes. "
              f"{sum(r['same_bits'] for r in rows):,} of {sum(r['writes'] for r in rows):,} filled points are bit-identical, "
              f"the largest distance is {max(r['apart'] for r in rows):.2g} voxel.\n"
              f"It misses {sum(r['native_missed'] for r in rows):,} of {sum(r['native_written'] for r in rows):,} hidden points.")


def check_atlas(directory, chosen):
    """Compare the shipped windows with the original Parquet files."""
    entries = sorted((s["part"], s["row"], s["scan"]) for s in chosen if (directory/f"train-{s['part']:05d}-of-00018.parquet").exists())
    known = {(s["part"], s["row"]): s for s in chosen}
    require(entries, "No Parquet file of these places in that folder")
    for (part, row, _), item in records(directory, entries):
        site = known[part, row]
        mesh = np.stack([np.asarray(item[k], dtype="f4") for k in "xyz"], axis=2)
        i, j = np.array(mesh.shape[:2])//2-2*CENTER
        require(item["id"] == site["trace"] and np.array_equal(mesh[i:i+101:2, j:j+101:2], site["xyz"]),
                f"{site['trace']} differs from the original")
    print(f"{len(entries)} of {len(chosen)} windows checked. They equal the original traces.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fetch", action="store_true", help="Read the scan from the public bucket. See NOTICE.md for the terms")
    p.add_argument("--cache", type=Path, help="Folder that keeps the scan boxes for the next run")
    p.add_argument("--sites", type=int, default=40, help="Only the first N places")
    p.add_argument("--csv", type=Path, help="Save one line per hole to a new file")
    p.add_argument("--vc-mend", type=Path, help="Also run this vc_mend program on every hole and compare")
    p.add_argument("--check-atlas", type=Path, metavar="DIR", help="Only compare the windows with the ATLAS-15k Parquet files in DIR")
    args = p.parse_args(argv)
    try:
        chosen = sites()[:max(1, args.sites)]
        if args.check_atlas:
            check_atlas(args.check_atlas, chosen)
            return 0
        size = sum(cost(s) for s in chosen if not (args.cache and (args.cache/f"{s['trace']}.npy").exists()))
        print(f"{len(chosen)} places, {7*len(chosen)} holes. {size//2**20} MiB of scan to read.", flush=True)
        if not (args.fetch or args.cache):
            print("Add --fetch to run.")
            return 0
        require(args.csv is None or not args.csv.exists(), "The CSV file already exists")
        with (HERE/"holes.csv").open(newline="") as f:
            expected = {(r["trace"], r["hole"]): r for r in csv.DictReader(f)}
        rows = []
        with tempfile.TemporaryDirectory(dir=args.cache if args.cache and args.cache.exists() else None) as work:
            for k, site in enumerate(chosen, 1):
                print(f"{k}/{len(chosen)}  {site['trace']}", file=sys.stderr, flush=True)
                folder = Path(work)/str(k)
                folder.mkdir()
                checksum = expected.get((site["trace"], "square160"), {}).get("ct_sha256")
                rows.extend(score(site, checksum, args, folder))
        if args.csv:
            with args.csv.open("x", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        table(rows)
        same = sum(all(str(r[k]) == expected.get((r["trace"], r["hole"]), {}).get(k) for k in COLUMNS) for r in rows)
        print(f"\n{same} of {len(rows)} holes give exactly the counts listed in examples/holes.csv.")
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        p.exit(1, f"Stopped. {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
