"""Replay the two geometry comparisons using pinned ATLAS tracings and public CT."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import itertools
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

from mend.access import Scan
from mend.targets import targets
from recto.geometry import interpolate
from recto.guard import propose
from recto.solver import HARD
from recto.surface import digest
from recto.volume import HOST, bounds, chunk_ranges
from .panel_index import REVISION, SHARDS, SITES

SHAPES = {"disc":1, "square":1, "slit":2, "wide":2, "ellipse":3, "notch":4}
MIB = 1024**2


def require(ok, message):
    if not ok:
        raise ValueError(message)


def filename(part):
    return f"train-{part:05d}-of-00018.parquet"


def select(study="both", part=None):
    if study not in ("primary", "width", "both"):
        raise ValueError("Unknown study")
    listing = [entry for entry in SITES if (part is None or entry[0] == part)
               and (study == "both" or (entry[3] == "widths") == (study == "width"))]
    require(listing, "No selected cases in this part")
    return listing


def cost(entries):
    """Whole public chunks charged once for each distinct mask family on a patch."""
    return sum(e[4] for e in entries)*128**3


def describe(entries):
    print(f"ATLAS-15k at {REVISION}")
    print("Required files     Sites  Masks      CT MiB         Parquet bytes")
    total = 0
    n = 0
    for part, chosen in itertools.groupby(entries, key=lambda q:q[0]):
        chosen = list(chosen)
        count = sum(3 if r[3] == "widths" else 1 for r in chosen)
        size = SHARDS[part][0]
        print(f"Part {part:2}            {len(chosen):4}   {count:4}        {cost(chosen)//MIB:4}      "
              f"{size:>16,}  {filename(part)}")
        n += count
        total += size
    print(f"{len(entries)} sites, {n} masks, {cost(entries)//MIB} MiB of CT, {total:,} Parquet bytes.")


def verified(stream, size, checksum):
    require(stream.seek(0, 2) == size, "Wrong Parquet size. Use the exact dataset revision.")
    stream.seek(0)
    h = hashlib.sha256()
    for data in iter(lambda:stream.read(2**20), b""):
        h.update(data)
    require(h.hexdigest() == checksum, "Wrong Parquet SHA-256. Use the exact dataset revision.")
    stream.seek(0)


def records(directory, entries):
    # Optional dependency. The repair tool, plan and tests work without PyArrow.
    try:
        import pyarrow.parquet as pq
    except ImportError as err:
        raise ValueError("Install the optional pyarrow package to read the ATLAS shards") from err
    for part, selected in itertools.groupby(entries, key=lambda q:q[0]):
        rows = {e[1]:e for e in selected}
        with (directory/filename(part)).open("rb") as f:
            verified(f, *SHARDS[part])
            offset = 0
            for batch in pq.ParquetFile(f).iter_batches(batch_size=16, use_threads=False):
                for i in sorted(set(rows).intersection(range(offset, offset+len(batch)))):
                    entry = rows.pop(i)
                    fields = ("id", "scroll", "scan", "3DINK_PRIZE_ALLOWED", "x", "y", "z")
                    yield entry, {name:batch.column(name)[i-offset].as_py() for name in fields}
                offset += len(batch)
                if not rows:
                    break
            require(not rows, "Missing ATLAS rows")


def masks(pattern):
    if pattern == "widths":
        for w in (20, 40, 80):
            yield str(w), np.pad(np.ones((w, w), bool), 4), 2
        return
    require(pattern in SHAPES, "Unknown mask")
    y, x = np.mgrid[-24:25, -24:25]
    selected = {
        "disc": x*x+y*y <= 100,
        "square": np.maximum(abs(x), abs(y)) <= 13,
        "slit": (abs(y-3*np.sin(x/5)) <= 5) & (abs(x) <= 17),
        "wide": x*x+y*y <= 225,
        "ellipse": ((x-y/2)/11)**2+(y/8)**2 <= 1,
        "notch": (abs(x) <= 7) & (abs(y) <= 7) & ~((x >= 2) & (y >= 1)),
    }[pattern]
    r, c = np.max(abs(np.argwhere(selected)-24), axis=0)+4
    yield "primary", selected[24-r:25+r, 24-c:25+c], SHAPES[pattern]


def windows(mesh, pattern):
    for group, hole, stride in masks(pattern):
        size = np.array(hole.shape)
        rc = np.array(mesh.shape[:2])//2-(size//2)*stride
        require(np.all(rc >= 0), "Tracing too small")
        where = tuple(slice(k, k+n*stride, stride) for k, n in zip(rc, size))
        ref = mesh[where].copy()
        require(ref.shape == (*hole.shape, 3) and np.isfinite(ref).all() and np.min(ref) >= 0,
                "Invalid tracer coordinates")
        require(not np.any(np.all((ref+1) % 128 == 0, axis=-1)), "Translated missing coordinate")
        damaged = ref.copy()
        damaged[hole] = -1.
        lo, hi = bounds(damaged[~hole])
        yield group, ref, damaged, lo, hi


def allowed(row, scan):
    conf = targets()[scan]
    require(row["3DINK_PRIZE_ALLOWED"] is True, "Ineligible ATLAS row")
    require(row["scroll"] == scan and row["id"].startswith(scan+"-"), "Unexpected scan identity")
    require(row["scan"] == conf["url"].replace(
        HOST, "https://vesuvius-challenge-open-data.s3.amazonaws.com/"), "Unexpected source array")
    return conf


def check_box(conf, lo, hi, count):
    require(np.all(lo >= 0) and np.all(hi > lo) and np.all(hi <= np.array(conf["shape_zyx"])[::-1]),
            "Outside the verified volume")
    limit = conf["exclude_z"]
    require(limit is None or ((int(hi[2])+127)//128)*128 <= limit, "Reserved storage chunk")
    require(int(np.prod([len(r) for r in chunk_ranges(lo, hi)])) == count, "Changed CT charge")


def obtain(entry, lo, hi, directory, fetch):
    _, _, code, _, count, checksum = entry
    check_box(targets()[code], lo, hi, count)
    path = None if directory is None else directory/(checksum+".npy")
    cached = path is not None and path.exists()
    if cached:
        ct = np.load(path, mmap_mode="r", allow_pickle=False)
    else:
        require(fetch, "No cached box. Read the data terms before adding --fetch.")
        with Scan(code, limit_mib=count*2) as volume:
            ct, report = volume.read(lo, hi)
            require(report["charged_bytes"] == count*128**3, "Unexpected CT charge")
    require(ct.shape == tuple((hi-lo)[::-1]) and ct.dtype == np.uint8 and digest(ct) == checksum,
            "The CT box differs from the benchmark input")
    if path is not None and not cached:
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=directory, suffix=".npy", delete=False) as f:
            tmp = Path(f.name)
            try:
                np.save(f, ct, allow_pickle=False)
                f.flush()
                os.link(tmp, path)
            finally:
                tmp.unlink()
    return ct


def forecasts(damaged, ct, origin):
    hole = damaged[..., 0] < 0
    damaged.setflags(write=False)
    ct.setflags(write=False)
    smooth = (interpolate(damaged-origin, hole)+origin).astype("f4")
    proposal = propose(damaged, ct, origin)
    action = "refused" if HARD.intersection(proposal.flags) else "review" if proposal.flags else "write"
    return (("Mend", proposal.points, action), ("biharmonic", smooth, ""))


def metrics(reference, prediction, hole):
    require(prediction.shape == reference.shape and np.isfinite(prediction).all(), "Incomplete result")
    require(np.array_equal(reference[~hole], prediction[~hole]), "Changed an observed vertex")
    r, c = np.nonzero(hole)
    require(len(r) > 0 and min(r.min(), c.min()) > 0
            and r.max()+1 < len(hole) and c.max()+1 < hole.shape[1], "No centered normal")
    t = reference.astype(float)
    v = np.cross(t[r, c+1]-t[r, c-1], t[r+1, c]-t[r-1, c])
    norm = np.linalg.norm(v, axis=1)
    require(np.all(norm > 0), "Undefined reference normal")
    error = np.abs(np.sum((prediction[hole]-t[hole])*(v/norm[:, None]), axis=1))
    return dict(n=int(error.size), normal=float(error.mean()), within1=int((error <= 1.).sum()),
                gt4=int((error > 4.).sum()), gt8=int((error > 8.).sum()), output=digest(prediction))


def evaluate(entry, row, directory=None, fetch=False, figures=None):
    part, i, scan, pattern, count, _ = entry
    conf = allowed(row, scan)
    mesh = np.stack([np.asarray(row[k], dtype="f4") for k in "xyz"], axis=2)
    jobs = list(windows(mesh, pattern))
    lo = np.min([q[3] for q in jobs], axis=0)
    hi = np.max([q[4] for q in jobs], axis=0)
    check_box(conf, lo, hi, count)
    region = obtain(entry, lo, hi, directory, fetch)
    for label, ref, damaged, start, end in jobs:
        cut = tuple(slice(a, b) for a, b in zip(start-lo, end-lo))[::-1]
        box = np.ascontiguousarray(region[cut])
        results = forecasts(damaged, box, start)
        missing = damaged[..., 0] < 0
        scores = [dict(part=part, row=i, scan=scan, patch=row["id"], mask=pattern, study=label,
                       method=name, policy=policy, **metrics(ref, surface, missing))
                  for name, surface, policy in results]
        if figures is not None:
            from .width_views import render
            require(pattern == "widths" and scan in targets(), "Figures need a width study")
            body = render(box, start, ref, missing, results, scores, conf["pixel_um"])
            with (figures/f"{scan}-w{int(label):03d}.svg").open("x", encoding="utf-8", newline="") as stream:
                stream.write(body)
        yield from scores


def scroll_average(rows):
    by_scroll = defaultdict(list)
    for row in rows:
        # The paired A and B catalog entries in this panel share a physical scroll.
        by_scroll[row["scan"].rstrip("AB")].append(float(row["normal"]))
    return len(by_scroll), sum(sum(v)/len(v) for v in by_scroll.values())/len(by_scroll)


def summarize(rows):
    counts = defaultdict(list)
    for record in rows:
        counts[record["study"], record["method"]].append(record)
    print("Set        Method          Masks   Points     ≤1      >4      >8    Mask mean    Scrolls    Scroll mean")
    for (group, method), subset in sorted(counts.items(), key=lambda item: (
            ("primary", "20", "40", "80").index(item[0][0]), item[0][1])):
        n, a, b, c = [sum(v[k] for v in subset) for k in ("n", "within1", "gt4", "gt8")]
        mean = sum(r["normal"] for r in subset)/len(subset)
        total, equal = scroll_average(subset)
        print(f"{group:<10} {method:<14} {len(subset):5d} {n:8d} {a:7d} {b:7d} {c:7d} "
              f"{mean:12.6f} {total:10d} {equal:14.6f}")
    decisions = [r["policy"] for r in rows if r["method"] == "Mend"]
    print(f"Mend decisions    {decisions.count('write')} write    {decisions.count('review')} review"
          f"    {decisions.count('refused')} refused. All estimates count.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=("primary", "width", "both"), default="both")
    parser.add_argument("--part", type=int, help="One ATLAS Parquet part, numbered from zero")
    parser.add_argument("--atlas", type=Path, help="Directory containing the original train-*.parquet")
    parser.add_argument("--fetch", action="store_true", help="Allow anonymous CT requests")
    parser.add_argument("--cache", type=Path, help="Read verified CT boxes. With --fetch, save new boxes too.")
    parser.add_argument("--max-read-mib", type=int, default=256, help="Whole-chunk charge, even on cache hits")
    parser.add_argument("--csv", type=Path, help="Save measurements to a new file")
    parser.add_argument("--figures", type=Path, help="New folder for annotated SVGs from --study width")
    args = parser.parse_args(argv)
    try:
        entries = select(args.study, args.part)
        describe(entries)
        if args.atlas is None:
            require(not (args.fetch or args.cache or args.csv or args.figures), "Use --atlas with these options")
            return 0
        require(args.fetch or args.cache, "Specify --cache or --fetch")
        require(cost(entries) <= args.max_read_mib*MIB, "Exceeds --max-read-mib. Check the plan.")
        require(args.csv is None or not (args.csv.exists() or args.csv.is_symlink()), "CSV already exists")
        if args.figures is not None:
            require(args.study == "width", "Use --study width with --figures")
            args.figures.mkdir(exist_ok=False)
        rows = []
        for number, (entry, item) in enumerate(records(args.atlas, entries), 1):
            print(f"{number}/{len(entries)}    part {entry[0]}, row {entry[1]}", file=sys.stderr, flush=True)
            rows.extend(evaluate(entry, item, args.cache, args.fetch, args.figures))
        expected = sum(6 if q[3] == "widths" else 2 for q in entries)
        require(len(rows) == expected, "Missing forecasts")
        if args.csv:
            with args.csv.open("x", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        summarize(rows)
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Benchmark incomplete. {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
