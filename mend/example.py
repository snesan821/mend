"""Prepare an artificial PHerc. 800 gap or an unmodified PHerc. 9B example.

The data retain their own terms. Run with --fetch only after reviewing the
Vesuvius Challenge data conditions linked in GUIDE.md. No CT is downloaded here.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
from pathlib import Path

from recto import surface
from recto.volume import FAILED, HOST, Refused, reason

SOURCE = (HOST + "PHerc0800/segments/20251028213516-auto_grown_20251028213516907/"
          "mesh/20251028213516-on-20250521135224-8.64um.tifxyz/")
FILES = {
    "meta.json": "fd8b3e2e2cd4241a58044af00bd802734159e4188d5613b8e5339483d7c63e61",
    "x.tif": "519354f8910fd6f73d1a4d15060ca51de2bdc8f47cd2f8d9ef012fa99e83c579",
    "y.tif": "10a6b03d8bf501a317f98442ff338b6300e7434d2be6cb2f8bd442f078e8b458",
    "z.tif": "0a18c65f2beb0b010cf1ef647c09b62b9d302e3a6bcaac492c54e597b3ed4fbe",
}


NATURAL = (HOST + "PHerc0009B/segments/20250919064353-auto_grown_20250918234353791/"
           "mesh/20250919064353-on-20250521125136-8.64um.tifxyz/")
NATURAL_FILES = {
    "meta.json": "2024fdcd4fa00e866bac636c812c827755107aad8d89fe7efe62f14b3ce9214f",
    "x.tif": "5ed189693bc6587a26e461737b4eb61237aebc4b13d3ac969a7fa1b26ab1fd44",
    "y.tif": "aaa7a94252fb9c28752b3c869aaaa3cc00c74a145c12c36190afe0ac9e71df01",
    "z.tif": "26c68006fc23b02739a8dde9e629349fadd8fa2ded734ad859ddb5b0f4b3cf77",
}


def geometry(local, natural):
    """Read and verify all four small geometry files before creating a directory."""
    url, files = (NATURAL, NATURAL_FILES) if natural else (SOURCE, FILES)
    parts = {}
    session = nullcontext()
    if local is None:
        import requests
        session = requests.Session()
        session.trust_env = False
    with session as client:
        for name, sha in files.items():
            if local is None:
                try:
                    with client.get(url + name, timeout=(10, 40), allow_redirects=False, stream=True) as r:
                        if r.status_code != 200:
                            raise Refused(r.status_code)
                        if not 0 < int(r.headers.get("Content-Length", 0)) < 500_000:
                            raise OSError
                        data = r.content
                except FAILED as error:
                    raise OSError(f"Cannot fetch {name} from {url}: {reason(error)}") from None
            else:
                data = (local / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != sha:
                raise OSError(f"Source changed for {name}")
            parts[name] = data
    return parts


def prepare(dest, local=None, *, natural=False):
    if dest.exists():
        raise FileExistsError(f"Use a new example directory. {dest} already exists.")
    parts = geometry(local, natural)
    dest.mkdir(exist_ok=False, parents=True)
    src = dest / "segment"
    src.mkdir()
    for name, data in parts.items():
        (src / name).write_bytes(data)
    s = surface.read(src)
    if natural:
        if s.valid[38, 73]:
            raise ValueError("The example no longer contains the selected gap")
        print(f"Saved {src} unchanged. The gap includes row 38, column 73.")
        return
    if not s.valid[48:60, 50:62].all():
        raise ValueError("The expected intact center is missing")
    s.xyz[52:56, 54:58] = -1
    surface.write(dest / "gap", s)
    print(f"Saved {src} unchanged. In {dest / 'gap'} only, removed rows 52–55 and columns 54–57.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("new_directory", type=Path)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--fetch", action="store_true", help="Fetch the four public geometry files by HTTPS")
    source.add_argument("--local", type=Path, help="Use a local copy of the same tifxyz")
    ap.add_argument("--natural", action="store_true", help="Use PHerc. 9B with a real gap")
    args = ap.parse_args()
    try:
        prepare(args.new_directory, args.local, natural=args.natural)
    except (OSError, ValueError) as error:
        ap.exit(2, f"{error}\n")
