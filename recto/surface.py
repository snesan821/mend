"""Conservative read and new-directory write for standard float32 tifxyz grids."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import logging
from pathlib import Path
import uuid
from mend import DISPLAY_NAME

import numpy as np
import tifffile


LARGEST = 2**24     # voxels. Beyond this float32 cannot tell neighbors apart


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def _scale(value):
    try:
        out = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("Expected positive XY scale pair") from None
    if out.shape != (2,) or not np.isfinite(out).all() or out.min() <= 0:
        raise ValueError("Expected positive XY scale pair")
    return out.tolist()


@dataclass
class Surface:
    xyz: np.ndarray
    enabled: np.ndarray
    scale_xy: list[float]
    uuid: str = ""
    excluded: np.ndarray | None = None    # cells marked in growth_exclusions.tif, never filled
    aside: np.ndarray | None = None       # damaged points left out of a solve, part of no gap. Never saved

    def __post_init__(self):
        a = self.xyz
        if a.dtype != np.float32 or a.ndim != 3 or a.shape[2] != 3:
            raise ValueError("Expected float32 XYZ channels with identical 2D shape")
        if self.enabled.dtype != bool or self.enabled.shape != a.shape[:2]:
            raise ValueError("Incompatible mask")
        if self.excluded is not None and (self.excluded.dtype != bool or self.excluded.shape != a.shape[:2]):
            raise ValueError("Incompatible growth exclusions")
        if not (np.isfinite(a).all() and ((a >= 0).all(-1) | (a == -1).all(-1)).all()):
            raise ValueError("Unsupported coordinates. Use finite XYZ and -1 triplets for holes")
        if a.max(initial=0) >= LARGEST:
            raise ValueError("Unsupported coordinates. No scan is that large")
        if not self.valid.any():
            raise ValueError("No visible vertices")
        self.scale_xy = _scale(self.scale_xy)

    @property
    def valid(self):
        return self.enabled & (self.xyz[..., 0] >= 0)

    def identity(self):
        out = dict(uuid=self.uuid, scale=self.scale_xy,
                   xyz_sha256=digest(self.xyz), valid_sha256=digest(self.valid),
                   enabled_sha256=digest(self.enabled))
        if self.excluded is not None:
            out["excluded_sha256"] = digest(self.excluded)
        return out


def _listed(path):
    """Whether the folder has an entry of this name. Unlike exists(), a broken link counts."""
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    return True


def _check_file(path):
    if not path.is_file():
        raise ValueError(f"{path.name} is a broken link in {path.parent}" if path.is_symlink() else
                         f"{path.name} is not a file in {path.parent}" if _listed(path) else
                         f"{path.name} is missing in {path.parent}")


def _document(path):
    """meta.json as a dictionary with a usable scale, or one clear line about what is wrong."""
    if not path.parent.is_dir():
        raise ValueError(f"{path.parent} is not a tifxyz folder")
    _check_file(path)
    try:
        meta = json.loads(path.read_bytes().decode("utf-8"))
    except (ValueError, RecursionError):
        raise ValueError(f"{path.name} is damaged: not valid JSON") from None
    if not isinstance(meta, dict):
        raise ValueError(f"{path.name} is damaged: expected an object with a scale")
    if meta.get("format", "tifxyz") != "tifxyz":
        raise ValueError("Incompatible format")
    if "scale" not in meta:
        raise ValueError(f"{path.name} has no scale")
    return meta


def _image(path, **options):
    """One TIFF. A damaged file can fail anywhere in the decoder, so every failure is named here."""
    _check_file(path)
    log = logging.getLogger("tifffile")
    quiet, log.disabled = log.disabled, True
    try:
        image = np.asarray(tifffile.imread(path, maxworkers=1, **options))
    except MemoryError:
        raise
    except PermissionError:
        raise ValueError(f"{path.name} cannot be read: no permission") from None
    except Exception:
        image = np.empty(0)
    finally:
        log.disabled = quiet
    if not image.size:
        raise ValueError(f"{path.name} is damaged or not a TIFF")
    return image


def read(path):
    path = Path(path)
    meta = _document(path/"meta.json")
    if _listed(path/".vc-save-rollback"):
        raise ValueError("VC3D did not finish saving this surface (.vc-save-rollback). Open it in VC3D once, then try again")
    arrays = []
    for a in "xyz":
        plane = _image(path/(a+".tif"))
        if plane.ndim != 2 or plane.dtype != np.float32:
            raise ValueError("Only single-channel float32 tifxyz is supported")
        if arrays and plane.shape != arrays[0].shape:
            raise ValueError("x.tif, y.tif and z.tif have different sizes")
        arrays.append(plane)
    xyz = np.stack(arrays, axis=2)
    if not xyz.size:
        raise ValueError("The grid is empty")
    h, w = xyz.shape[:2]
    enabled = np.ones((h, w), bool)
    mask_path = path/"mask.tif"
    if _listed(mask_path):
        # Match vc_reader: any zero in the corresponding first-page block disables a node.
        mask = _image(mask_path, key=0)
        if mask.ndim != 2 or mask.shape[0] % h or mask.shape[1] % w:
            raise ValueError("mask.tif must cover each node by an integer block")
        enabled = mask.reshape(h, mask.shape[0]//h, w, mask.shape[1]//w).all((1, 3))
    excluded = None
    if _listed(path/"growth_exclusions.tif"):
        # VC3D marks cells that nothing may grow into. Any value but zero counts, as in VC3D.
        marks = _image(path/"growth_exclusions.tif", key=0)
        if marks.shape != (h, w) or marks.dtype != np.uint8:
            raise ValueError("growth_exclusions.tif must hold one 8-bit value for each grid point")
        excluded = marks != 0
    return Surface(xyz, enabled, meta["scale"], str(meta.get("uuid", path.name)), excluded)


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
    if surface.excluded is not None:
        plane("growth_exclusions", surface.excluded.astype(np.uint8)*255)
    if suspect is not None:
        plane("suspect", suspect.astype(np.uint8)*255)
    if change is not None:
        plane("repair", change.astype(np.uint8)*255)
    if report is not None:
        (path/"repair.json").write_text(report_text)
    # Publish metadata last. An interrupted directory with no meta.json is incomplete.
    (path/"meta.json").write_text(json.dumps(meta, indent=2)+"\n")
