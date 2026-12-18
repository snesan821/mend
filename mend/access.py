"""Opt-in HTTPS reads. Decode one bounded public chunk at a time."""
from __future__ import annotations

from dataclasses import dataclass
import struct

import numpy as np

from recto.volume import HOST, Volume
from .targets import BLOSC_ZSTD, targets

CHUNK_BYTES = 128**3
BLOSC = dict(id="blosc", cname="zstd", clevel=3, shuffle=1, blocksize=0)


def decode(payload):
    """Reject a short, corrupt or unexpectedly sized Blosc frame before use."""
    if not 16 <= len(payload) <= CHUNK_BYTES + 16:
        raise OSError("Bad frame length")
    raw, block, stored = struct.unpack_from("<III", payload, 4)
    if raw != CHUNK_BYTES or stored != len(payload) or not 0 < block <= raw:
        raise OSError("Frame size differs from a single 128³ block")
    from numcodecs import blosc
    try:
        result = blosc.decompress(payload)
    except (RuntimeError, ValueError) as e:
        raise OSError("Failed to decode Blosc frame") from e
    if len(result) != raw:
        raise OSError("Invalid decoded length")
    return result


@dataclass
class Decoded:
    content: bytes
    status_code: int = 200

    @property
    def headers(self):
        return {"Content-Length": str(len(self.content))}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


class Client:
    """Pass raw responses and exact-key listings through to the standard reader."""
    def __init__(self, compressed):
        import requests
        self.session = requests.Session()
        self.session.trust_env = False
        self.session.headers.update({"Accept-Encoding": "identity"})
        self.compressed = compressed

    def close(self):
        self.session.close()

    def get(self, url, **kwargs):
        r = self.session.get(url, allow_redirects=False, **kwargs)
        if not (self.compressed and kwargs.get("stream") and r.status_code == 200):
            return r
        with r:
            size = int(r.headers.get("Content-Length", "0"))
            if not 16 <= size <= CHUNK_BYTES + 16 or r.headers.get("Content-Encoding", "identity") != "identity":
                raise OSError("Unexpected compressed length or encoding")
            data = r.content
            if len(data) != size:
                raise OSError("Truncated frame")
            return Decoded(decode(data))


def verify_header(header, shape, compressed):
    expected = dict(shape=shape, chunks=[128]*3, compressor=BLOSC if compressed else None,
                    order="C", fill_value=0, zarr_format=2, dimension_separator="/", dtype="|u1")
    if (not isinstance(header, dict) or any(k not in header or header[k] != v for k, v in expected.items())
            or header.get("filters")):
        raise ValueError("Level-zero header differs from the catalog")


class Scan(Volume):
    """Keep the common ROI, tile, whole-chunk budget and protected-Z checks."""
    def __init__(self, scan, limit_mib=256):
        self._configure(scan, targets()[scan], scan in BLOSC_ZSTD, limit_mib)

    def _configure(self, scan, entry, compressed, limit_mib):
        self.consumed = 0
        self.limit = int(limit_mib) * 2**20
        if self.limit <= 0:
            raise ValueError("Use a positive read budget")
        self.remote = True
        self.origin = np.zeros(3, dtype=np.int64)
        self.client = None
        self.shape = np.array(entry["shape_zyx"][::-1])
        self.ceiling = entry["exclude_z"]
        self.url = entry["url"]
        self.description = dict(scan=scan, **entry)
        self.compressed = compressed
        if not self.url.startswith(HOST + scan.split("-")[0] + "/volumes/"):
            raise ValueError("Invalid scan configuration")

    def _connect(self):
        self.client = Client(self.compressed)
        with self.client.get(self.url + "/.zarray", timeout=(10, 30)) as response:
            if response.status_code != 200:
                raise OSError(f"Array header returned HTTP {response.status_code}")
            verify_header(response.json(), self.description["shape_zyx"], self.compressed)
