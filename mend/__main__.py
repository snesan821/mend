"""Propose local repairs for enclosed holes in a papyrus tifxyz."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from recto import surface
from recto.repair import plan, repair
from recto.volume import Volume
from .fill import count_missing, fill, fill_slits
from .rims import trim
from . import DISPLAY_NAME
from .access import Scan
from .targets import targets


REASONS = {
    "edge": "open to the edge of the segment",
    "narrow-rim": "fewer than four traced points between the hole and the edge",
    "other-gap-in-rim": "open background next to the hole",
    "oversize": "too large for one solve",
    "oversize-volume": "too large for one solve",
    "refused": "failed a check, or less than half of the fill was sound",
    "review": "a warning (--include-flagged writes these for review)",
    "protected-exclusion": "switched off in growth_exclusions.tif",
    "protected-mask": "switched off in mask.tif (--allow-masked-gaps fills these)",
    "protected-coordinates": "hidden points with a stored position",
    "unsupported-spacing": "points closer than 0.5 or farther apart than 24 voxels",
    "scale-mismatch": "the scale in meta.json does not fit the distance between points",
    "Band exceeds memory budget": "too large for one solve",
    "CT read budget exceeded": "over the limit of --max-read-mib",
    "CT box outside array": "too close to the edge of the scan",
    "Storage chunk intersects reserved z": "in the top third of a prize scroll (left out by --skip-top-third)",
}


def print_reasons(why):
    for k, v in sorted(why.items(), key=lambda q: -q[1]):
        print(f"   {v:5d} {'hole' if v == 1 else 'holes'}: {REASONS.get(k, k)}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if list(argv) == ["--catalog"]:
        for name, spec in targets().items():
            print(name, spec["pixel_um"], "um", spec["url"])
        return 0
    p = argparse.ArgumentParser(prog="python -m mend", description=DISPLAY_NAME + ". " + __doc__,
                                epilog="Run python -m mend --catalog to list the named scans.")
    p.add_argument("input",type=Path,help="Source tifxyz directory, kept unchanged")
    p.add_argument("output",type=Path,nargs="?",help="New tifxyz directory")
    options = p.add_mutually_exclusive_group()
    options.add_argument("--plan", action="store_true", help="List gaps and CT extents without reading CT")
    options.add_argument("--volume",type=Path,help="Local level-zero Zarr array or .npy, uint8 ZYX")
    options.add_argument("--scan",choices=sorted(targets()),metavar="NAME",help="Read selected public CT chunks by HTTPS")
    p.add_argument("--origin-xyz",type=int,nargs=3,default=(0,0,0),help="Global origin of local crop")
    p.add_argument("--max-read-mib",type=int,default=None,
                   help="Raw read budget, per run. Default 256 with --scan, no limit for a local volume")
    p.add_argument("--strict",action="store_true",
                   help="Never replace a damaged rim point, and fill only whole gaps without any warning")
    p.add_argument("--replace-rim",action="store_true",
                   help="Also replace folded or stretched traced points at the rim of a hole. Without it no traced point ever changes")
    p.add_argument("--skip-top-third",action="store_true",
                   help="With --scan, do not read the top third of the prize scrolls, which training sets of ink models leave out")
    p.add_argument("--no-windings",action="store_true",help="Do not use the other windings of the segment as walls")
    p.add_argument("--slits",action="store_true",
                   help="Fill only long narrow slits, smoothly, including those that run off the edge. Needs no CT")
    p.add_argument("--level",type=int,default=0,
                   help="Pyramid level to read with --scan, or that --volume holds, for segments on finer scans")
    p.add_argument("--at",type=int,nargs=2,metavar=("ROW","COL"),action="append",default=[],
                   help="Select gap containing this grid node. May repeat")
    p.add_argument("--sections",action="store_true",
                   help="Write review.svg for one --at gap in local mode, using the same CT read")
    p.add_argument("--compare",action="store_true",
                   help="Add biharmonic interpolation to --sections using the same visible points and CT cuts")
    p.add_argument("--texture",action="store_true",
                   help="Show flattened CT for both surfaces in texture.svg. Requires --sections --compare")
    p.add_argument("--prioritize-area", action="store_true",
                   help="With --scan, choose the largest total missing area that fits the read budget")
    p.add_argument("--include-flagged",action="store_true",help="Also write uncertain proposals for review")
    p.add_argument("--allow-masked-gaps",action="store_true",
                   help="Also fill -1 gaps that are black in mask.tif. Marks in growth_exclusions.tif always count")
    args = p.parse_args(argv)
    if args.prioritize_area and (not args.scan or args.sections):
        p.error("--prioritize-area requires --scan without --sections")
    if not (args.plan or args.volume or args.scan or args.slits):
        p.error("Choose --plan, --volume, --scan or --slits")
    if args.slits and (args.plan or args.volume or args.scan or args.at or args.sections or args.level):
        p.error("--slits works from the grid alone. Run it before the other repairs")
    if args.sections and not args.strict:
        p.error("--sections needs --strict, which fills a gap completely or not at all")
    if args.replace_rim and (args.strict or args.slits):
        p.error("--replace-rim belongs to the standard mode")
    if args.include_flagged and not args.strict:
        p.error("--include-flagged belongs to --strict. The standard mode already fills and marks uncertain points")
    if args.level and (args.sections or args.plan):
        p.error("--level cannot be combined with --plan or --sections")
    if args.compare and not args.sections:
        p.error("--compare requires --sections")
    if args.texture and not args.compare:
        p.error("--texture requires --sections --compare")
    if args.sections and (args.plan or len(args.at)!=1):
        p.error("--sections requires one --at location and --volume or --scan")
    if args.plan and args.output:
        p.error("--plan does not write an output")
    if not args.plan and not args.output:
        p.error("A new output directory is required")
    if args.output and (args.output.exists() or args.input.resolve() in args.output.resolve().parents):
        p.error("Use a new output directory outside the source")
    if args.max_read_mib is None:
        args.max_read_mib = 256 if args.scan else 2**30
    if args.max_read_mib <= 0:
        p.error("Use a positive read budget")
    if args.scan and any(args.origin_xyz):
        p.error("A public level-zero array starts at the scan origin")
    try:
        src = surface.read(args.input)
        if args.plan:
            opened = None
            if not args.strict:
                src, opened = trim(src)      # the holes as the fill will see them
            entries = [entry for _, entry in plan(src,args.at,args.allow_masked_gaps,near_edge=not args.strict)]
            if opened is not None and not args.replace_rim:
                count_missing(src, opened, entries)
            for entry in entries:
                print(json.dumps(entry,sort_keys=True))
            return 0
        if args.sections:
            from . import sections
            (gap,decision),=plan(src,args.at,args.allow_masked_gaps)
            if decision.get("mode")=="band":
                p.error("--sections is available for local gaps only")
        if args.slits:
            out, changed, suspect, report = fill_slits(src, allow_masked=args.allow_masked_gaps)
            surface.write(args.output,out,change=changed,report=report,suspect=suspect)
            print(f"{DISPLAY_NAME} filled {report['written']} points in {len(report['slits'])} slits. "
                  f"{int((~out.valid).sum())} grid positions stay empty.")
            if report["switched_off"]:
                print(f"Of those, {report['switched_off']} are switched off in mask.tif or growth_exclusions.tif.")
            print_reasons(report["switched_off_holes"])
            return 0
        work = src
        if args.level:
            from . import level
            work = level.down(src, args.level)
        reader = (Scan(args.scan, args.max_read_mib, args.level, whole=not args.skip_top_third) if args.scan else
                  Volume(args.volume, origin=args.origin_xyz, limit_mib=args.max_read_mib))
        with reader as ct:
            data = sections.Capture(ct) if args.sections else ct
            if args.prioritize_area:
                from .priority import prioritize as method
            else:
                method = repair
            if args.strict and args.include_flagged:
                suspect = np.zeros(src.xyz.shape[:2],bool)
                out, changed, report = method(work, data, locations=args.at, include_flagged=True,
                                              allow_masked=args.allow_masked_gaps, suspect=suspect)
            else:
                out, changed, suspect, report = fill(work, data, locations=args.at, strict=args.strict, method=method,
                                                     allow_masked=args.allow_masked_gaps, windings=not args.no_windings,
                                                     keep_rim=not args.replace_rim)
        if args.level:
            out = level.up(src, out, changed, args.level)
            report.update(level=args.level, xyz_sha256=surface.digest(out.xyz))
        figure=comparison=flattened=None
        if args.sections and report["written"]:
            rc=tuple(s.start for s in gap.region)
            at=tuple(t-a for t,a in zip(args.at[0],rc))
            if args.compare:
                comparison=sections.baseline(src.xyz[gap.region],changed[gap.region],
                                             out.xyz[gap.region],data.box[1])
            figure=sections.render(data.box,out.xyz[gap.region],changed[gap.region],
                                   suspect[gap.region],at,ct.description.get("pixel_um"),rc,ct.description,comparison)
            if args.texture:
                from . import texture
                images, stats=texture.compare(data.box,out.xyz[gap.region],comparison[0],changed[gap.region])
                flattened=texture.render(images,stats,ct.description.get("pixel_um"),ct.description,rc)
        surface.write(args.output,out,change=changed,report=report,suspect=suspect)
        if figure:
            (args.output/"review.svg").write_text(figure,encoding="utf-8")
            print(f"Saved {args.output}/review.svg with two CT sections.")
            if comparison is not None:
                info=json.dumps(comparison[1],indent=2,sort_keys=True,allow_nan=False)
                (args.output/"comparison.json").write_text(info+"\n",encoding="utf-8")
                print(f"Saved {args.output}/comparison.json with the separation between proposals.")
            if flattened:
                (args.output/"texture.svg").write_text(flattened,encoding="utf-8")
                record=json.dumps(stats,indent=2,sort_keys=True,allow_nan=False)
                (args.output/"texture.json").write_text(record+"\n",encoding="utf-8")
                print(f"Saved {args.output}/texture.svg and texture.json from the same CT read.")
    except MemoryError:
        p.exit(2,f"{DISPLAY_NAME}: not enough memory. Fill fewer holes at a time with --at\n")
    except (OSError, ValueError, RuntimeError, ArithmeticError, LookupError) as e:
        p.exit(2,f"{DISPLAY_NAME}: {' '.join(str(e).split()) or type(e).__name__}\n")
    skipped=sum(bool(row["skip"]) for row in report["decisions"])
    components = "component" if skipped == 1 else "components"
    vertices = "vertex" if report["written"] == 1 else "vertices"
    if not args.strict:
        rows = report["decisions"]
        whole = sum(1 for r in rows if r["written"] == r["missing"])
        part = sum(1 for r in rows if 0 < r["written"] < r["missing"])
        print(f'{DISPLAY_NAME} filled {report["written"]} points: {whole} holes completely, {part} in part, '
              f'{len(rows)-whole-part} left open. {report["replaced_rim_points"]} damaged rim points replaced.')
        print(f'Of {len(report["holes"])} enclosed holes in the input, {report["completed"]} are complete now.')
        why = {}
        for r in rows:
            if r["written"] == 0:
                why[r["skip"]] = why.get(r["skip"], 0)+1
            for k, v in r.get("left_open_because", {}).items():
                why[k] = why.get(k, 0)+1
        print_reasons(why)
        print(f'New points are white in {args.output}/repair.tif, weak ones also in suspect.tif. Every hole is in repair.json.')
        return 0
    print(f'{DISPLAY_NAME} proposed {report["written"]} {vertices}. {skipped} {components} skipped. '
          f'CT {report["charged_bytes"]} bytes. Review {args.output}/repair.json, repair.tif and suspect.tif before use.')
    print_reasons(Counter(row["skip"] for row in report["decisions"] if row["skip"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
