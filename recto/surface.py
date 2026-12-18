"""Conservative read and new-directory write for standard float32 tifxyz grids."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import uuid
from mend import DISPLAY_NAME

import numpy as np
import tifffile


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def _scale(value):
    out = np.asarray(value, dtype=float)
    if out.shape != (2,) or not np.isfinite(out).all() or out.min() <= 0:
        raise ValueError("Expected positive XY scale pair")
    return out.tolist()


@dataclass
class Surface:
    xyz: np.ndarray
    enabled: np.ndarray
    scale_xy: list[float]
    uuid: str = ""

    def __post_init__(self):
        a = self.xyz
        if a.dtype != np.float32 or a.ndim != 3 or a.shape[2] != 3:
            raise ValueError("Expected float32 XYZ channels with identical 2D shape")
        if self.enabled.dtype != bool or self.enabled.shape != a.shape[:2]:
            raise ValueError("Incompatible mask")
        if not (np.isfinite(a).all() and ((a >= 0).all(-1) | (a == -1).all(-1)).all()):
            raise ValueError("Unsupported coordinates. Use finite XYZ and -1 triplets for holes")
        if not self.valid.any():
            raise ValueError("No visible vertices")
        self.scale_xy = _scale(self.scale_xy)

    @property
    def valid(self):
        return self.enabled & (self.xyz[..., 0] >= 0)

    def identity(self):
        return dict(uuid=self.uuid, scale=self.scale_xy,
                    xyz_sha256=digest(self.xyz), valid_sha256=digest(self.valid),
                    enabled_sha256=digest(self.enabled))


def read(path):
    path = Path(path)
    meta = json.loads((path/"meta.json").read_text())
    if meta.get("format", "tifxyz") != "tifxyz":
        raise ValueError("Incompatible format")
    arrays = []
    for a in "xyz":
        plane = tifffile.imread(path/(a+".tif"), maxworkers=1)
        if plane.ndim != 2 or plane.dtype != np.float32:
            raise ValueError("Only single-channel float32 tifxyz is supported")
        arrays.append(plane)
    xyz = np.stack(arrays, axis=2)
    h, w = xyz.shape[:2]
    enabled = np.ones((h, w), bool)
    mask_path = path/"mask.tif"
    if mask_path.exists():
        # Match vc_reader: any zero in the corresponding first-page block disables a node.
        mask = tifffile.imread(mask_path, key=0, maxworkers=1)
        if mask.ndim != 2 or mask.shape[0] % h or mask.shape[1] % w:
            raise ValueError("mask.tif must cover each node by an integer block")
        enabled = mask.reshape(h, mask.shape[0]//h, w, mask.shape[1]//w).all((1, 3))
    return Surface(xyz, enabled, meta["scale"], str(meta.get("uuid", path.name)))


def write(path, surface, *, change=None, report=None, suspect=None):
    """Geometry only. Never inherit stale channels, bounding boxes or UV area."""
    path = Path(path)
    valid = surface.valid
    p = surface.xyz[valid]
    if change is not None and (change.shape != valid.shape or change.dtype != bool
                               or (change & ~valid).any()):
        raise ValueError("Invalid provenance mask")
    if suspect is not None and (change is None or suspect.shape != valid.shape
                                or suspect.dtype != bool or (suspect & ~change).any()):
        raise ValueError("Review pixels must be a subset of the repair")
    payload = f"{surface.uuid}/{digest(surface.xyz)}/{digest(surface.enabled)}/{surface.scale_xy}"
    uid = str(uuid.uuid5(uuid.NAMESPACE_URL, "urn:recto:"+payload))
    meta = dict(format="tifxyz", type="seg", uuid=uid, scale=surface.scale_xy,
                bbox=[p.min(0).tolist(), p.max(0).tolist()])
    if report is not None:
        report_text = json.dumps({**report, "output_uuid": uid}, indent=2, sort_keys=True,
                                 allow_nan=False) + "\n"
    # mkdir(exist_ok=False) reserves the destination without touching any existing files.
    path.mkdir(parents=True, exist_ok=False)

    def plane(name, a):
        tifffile.imwrite(path/(name+".tif"), np.ascontiguousarray(a),
                         photometric="minisblack", metadata=None, software=DISPLAY_NAME)

    for channel, name in enumerate("xyz"):
        plane(name, surface.xyz[..., channel])
    # The official reader separately checks for sentinel coordinates. Preserve
    # the input mask even at unresolved holes so a second pass can select them.
    plane("mask", surface.enabled.astype(np.uint8)*255)
    if suspect is not None:
        plane("suspect", suspect.astype(np.uint8)*255)
    if change is not None:
        plane("repair", change.astype(np.uint8)*255)
    if report is not None:
        (path/"repair.json").write_text(report_text)
    # Publish metadata last. An interrupted directory with no meta.json is incomplete.
    (path/"meta.json").write_text(json.dumps(meta, indent=2)+"\n")
