"""Export a new proposal with zero mask pixels at all unresolved coordinates.

Use when a downstream reader treats an exact-size mask as authoritative, even
for missing XYZ. This operation never repairs a hole or reads CT.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import uuid

import numpy as np

from recto.surface import Surface, _image, digest, read, write


def _overlay(root, name, expected, shape):
    plane = _image(root/(name+".tif"))
    if plane.shape != shape or plane.dtype != np.uint8 or not np.isin(plane, (0,255)).all():
        raise ValueError(f"Invalid {name} map")
    flag = plane != 0
    if digest(flag) != expected:
        raise ValueError(f"Modified {name} map")
    return flag


def export(source, destination):
    source, destination = Path(source), Path(destination)
    if destination.exists() or source.resolve() in destination.resolve().parents:
        raise ValueError("Use a new output directory outside the source")
    grid = read(source)
    try:
        report = json.loads((source/"repair.json").read_bytes().decode("utf-8"))
    except ValueError:
        raise ValueError("repair.json is damaged: not valid JSON") from None
    if not isinstance(report, dict) or report.get("format") != "recto-1" or "portable_export" in report:
        raise ValueError("Expected the original output")
    if not (source/"mask.tif").is_file():
        raise ValueError("Original proposal mask is missing")
    absent = [k for k in ("input","output_uuid","xyz_sha256","valid_sha256","changed_sha256",
                          "suspect_sha256","suspect_count","written") if k not in report]
    if absent or not isinstance(report["input"],dict) or "uuid" not in report["input"]:
        raise ValueError("repair.json is incomplete. Fill the segment again with this version of Mend")
    valid = grid.valid
    if np.any(grid.xyz[...,2][valid] <= 0):
        raise ValueError("Older readers cannot preserve visible points at Z=0")
    if report["xyz_sha256"] != digest(grid.xyz) or report["valid_sha256"] != digest(valid):
        raise ValueError("Geometry or validity does not match the original record")
    # The frozen writer binds the output to its parent, XYZ, enablement and scale.
    data = f'{report["input"]["uuid"]}/{digest(grid.xyz)}/{digest(grid.enabled)}/{grid.scale_xy}'
    expected = str(uuid.uuid5(uuid.NAMESPACE_URL, "urn:recto:"+data))
    if grid.uuid != expected or grid.uuid != report["output_uuid"]:
        raise ValueError("Proposal mask or metadata does not match its record")
    changed = _overlay(source,"repair",report["changed_sha256"],valid.shape)
    suspect = _overlay(source,"suspect",report["suspect_sha256"],valid.shape)
    if changed.sum() != report["written"] or suspect.sum() != report["suspect_count"]:
        raise ValueError("Overlay counts differ from record")
    record = dict(source=grid.identity(),disabled_unresolved=int(np.sum(grid.enabled & ~valid)),
                  rule="mask.tif = 255 only at enabled, present XYZ with positive Z",
                  enabled_sha256=digest(valid))
    report["portable_export"] = record
    out = Surface(grid.xyz,valid,grid.scale_xy,grid.uuid,grid.excluded)
    write(destination,out,change=changed,report=report,suspect=suspect)
    return record["disabled_unresolved"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proposal",type=Path)
    parser.add_argument("output",type=Path)
    opts = parser.parse_args(argv)
    try:
        count = export(opts.proposal,opts.output)
    except (KeyError,ValueError,OSError,RuntimeError) as exc:
        parser.exit(2,f"Mask export failed. {exc}\n")
    print(f"New copy with {count} unresolved mask pixels cleared. All XYZ are unchanged.")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
