"""Propose local repairs for enclosed holes in a papyrus tifxyz."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from recto import surface
from recto.repair import plan, repair
from recto.volume import Volume
from . import DISPLAY_NAME
from .access import Scan
from .targets import targets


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
    options = p.add_mutually_exclusive_group(required=True)
    options.add_argument("--plan", action="store_true", help="List gaps and CT extents without reading CT")
    options.add_argument("--volume",type=Path,help="Local level-zero Zarr array or .npy, uint8 ZYX")
    options.add_argument("--scan",choices=sorted(targets()),metavar="NAME",help="Read selected public CT chunks by HTTPS")
    p.add_argument("--origin-xyz",type=int,nargs=3,default=(0,0,0),help="Global origin of local crop")
    p.add_argument("--max-read-mib",type=int,default=256,help="Raw read budget, per run")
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
    p.add_argument("--allow-masked-gaps",action="store_true",help="Allow -1 gaps disabled by mask.tif")
    args = p.parse_args(argv)
    if args.prioritize_area and (not args.scan or args.sections):
        p.error("--prioritize-area requires --scan without --sections")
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
    if args.max_read_mib <= 0:
        p.error("Use a positive read budget")
    if args.scan and any(args.origin_xyz):
        p.error("A public level-zero array starts at the scan origin")
    try:
        src = surface.read(args.input)
        if args.plan:
            for _, entry in plan(src,args.at,args.allow_masked_gaps):
                print(json.dumps(entry,sort_keys=True))
            return 0
        if args.sections:
            from . import sections
            (gap,decision),=plan(src,args.at,args.allow_masked_gaps)
            if decision.get("mode")=="band":
                p.error("--sections is available for local gaps only")
        suspect = np.zeros(src.xyz.shape[:2],bool)
        reader = (Scan(args.scan, args.max_read_mib) if args.scan else
                  Volume(args.volume, origin=args.origin_xyz, limit_mib=args.max_read_mib))
        with reader as ct:
            data = sections.Capture(ct) if args.sections else ct
            if args.prioritize_area:
                from .priority import prioritize as method
            else:
                method = repair
            out, changed, report = method(src, data, locations=args.at,
                                          include_flagged=args.include_flagged,
                                          allow_masked=args.allow_masked_gaps, suspect=suspect)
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
    except (OSError, ValueError, RuntimeError, KeyError) as e:
        p.exit(2,f"{DISPLAY_NAME}: {e}\n")
    skipped=sum(bool(row["skip"]) for row in report["decisions"])
    components = "component" if skipped == 1 else "components"
    vertices = "vertex" if report["written"] == 1 else "vertices"
    print(f'{DISPLAY_NAME} proposed {report["written"]} {vertices}. {skipped} {components} skipped. '
          f'CT {report["charged_bytes"]} bytes. Review {args.output}/repair.json, repair.tif and suspect.tif before use.')
    return 0


if __name__ == "__main__":
    sys.exit(main())
