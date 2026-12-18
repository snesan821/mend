"""Bounded local CT and optional anonymous public level-zero reads.

A public read requires a named catalog entry. Local arrays and the default
benchmark do not open a network connection.
"""
from __future__ import annotations

import hashlib
import itertools
from pathlib import Path
import time
from xml.etree import ElementTree

import numpy as np

from .surface import digest

HOST = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"


def catalog():
    from mend.targets import targets
    return {k:v for k,v in targets().items() if "-" not in k}


def bounds(visible):
    """21 voxels of CT outside the known points. No target positions enter this crop."""
    return (np.floor(visible.min(0)).astype(int) - 21,
            np.ceil(visible.max(0)).astype(int) + 22)


def chunk_ranges(lo, hi):
    return [range(int(a)//128, (int(b)-1)//128+1) for a, b in zip(lo, hi)]


def get_bytes(client, url):
    """v2 sparse fill is valid only if a second exact-prefix lookup confirms absence."""
    if not url.startswith(HOST):
        raise ValueError("Unexpected public host")
    for retry in range(5):
        try:
            with client.get(url, timeout=(10,40), stream=True) as r:
                if r.status_code == 404:
                    key = url[len(HOST):]
                    listing = client.get(HOST, params={"list-type":"2","prefix":key},
                                         timeout=(10,30))
                    listing.raise_for_status()
                    root = ElementTree.fromstring(listing.content)
                    if (root.findtext("{*}Prefix")==key and
                        root.findtext("{*}IsTruncated")=="false" and
                        key not in {node.text for node in root.findall(".//{*}Key")}):
                        return None
                if r.status_code != 200:
                    raise OSError(f"HTTP {r.status_code}")
                if int(r.headers.get("Content-Length","0")) != 128**3:
                    raise OSError("unexpected byte count")
                blob = r.content
            if len(blob) != 128**3:
                raise OSError("short read")
            return blob
        except OSError as error:
            if retry == 4:
                raise RuntimeError(f"chunk download failed for {url}: {type(error).__name__}") from None
            time.sleep(2**retry)


def chunks(client, url, lo, hi):
    """Return only the requested subarray. No persistent HTTP chunk cache."""
    hashes = {}
    roi = np.empty((hi-lo)[::-1], dtype=np.uint8)
    for z,y,x in itertools.product(*chunk_ranges(lo,hi)[::-1]):
        key = f"{z}/{y}/{x}"
        blob = get_bytes(client, url+"/"+key)
        if blob is None:
            blob = bytes(128**3)
            hashes[key] = "sparse-fill:0"
        else:
            hashes[key] = hashlib.sha256(blob).hexdigest()
        p = np.array([x,y,z])*128
        a,b = np.maximum(lo,p), np.minimum(hi,p+128)

        def slices(origin):
            return tuple(slice(i,j) for i,j in zip(a-origin,b-origin))[::-1]

        roi[slices(lo)] = np.frombuffer(blob,dtype=np.uint8).reshape((128,)*3)[slices(p)]
    return roi,hashes


class Volume:
    """Read one local array or explicitly opted-in public CT. Budgets count raw bytes."""
    def __init__(self, path=None, *, scan=None, origin=(0,0,0), limit_mib=256):
        if (path is None) == (scan is None):
            raise ValueError("Choose one CT input")
        self.consumed = 0
        self.limit = int(limit_mib)*2**20
        self.origin = np.asarray(origin, dtype=np.int64)
        self.remote = scan is not None
        self.client = None
        if self.origin.shape != (3,) or np.any(self.origin < 0):
            raise ValueError("Origin must be three nonnegative numbers")
        if self.remote:
            if self.origin.any():
                raise ValueError("A public level-zero array starts at the scan origin")
            entry = catalog()[scan]
            self.description = dict(scan=scan, **entry)
            self.shape = np.array(entry["shape_zyx"][::-1])
            self.ceiling = entry["exclude_z"]
            self.url = entry["url"]
            if not self.url.startswith(HOST+scan+"/volumes/"):
                raise ValueError("Invalid scan configuration")
        else:
            file = Path(path)
            if file.suffix == ".npy":
                self.array = np.load(file, mmap_mode="r", allow_pickle=False)
            else:
                import zarr
                zarr.config.set({"async.concurrency":1, "threading.max_workers":1})
                self.array = zarr.open_array(store=str(file), mode="r")
            if self.array.ndim!=3 or self.array.dtype != np.uint8:
                raise ValueError("A local array must be native uint8 ZYX")
            self.shape = np.array(self.array.shape[::-1])
            self.description = dict(file=file.name,origin_xyz=self.origin.tolist(),
                                    shape_zyx=self.shape[::-1].tolist())

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.client is not None:
            self.client.close()

    def _connect(self):
        import requests
        self.client = requests.Session()
        self.client.trust_env = False
        reply = self.client.get(self.url+"/.zarray",timeout=(10,30))
        reply.raise_for_status()
        header = reply.json()
        expected = dict(shape=self.description["shape_zyx"], chunks=[128]*3,
                        compressor=None, order="C", fill_value=0,
                        zarr_format=2, dimension_separator="/", dtype="|u1")
        if any(header.get(k)!=v for k,v in expected.items()) or header.get("filters"):
            raise ValueError("Public array format differs from verified catalog")

    def read(self, lo, hi):
        a, b = np.asarray(lo)-self.origin, np.asarray(hi)-self.origin
        if np.any(a<0) or np.any(b>self.shape) or np.any(b<=a):
            raise ValueError("CT box outside array")
        size = int(np.prod(b-a))
        if self.remote:
            if self.ceiling and (b[2]+127)//128*128 > self.ceiling:
                raise ValueError("Storage chunk intersects reserved z")
            size = int(np.prod([len(r) for r in chunk_ranges(a,b)]))*128**3
        if self.consumed + size > self.limit:
            raise ValueError("CT read budget exceeded")
        self.consumed += size
        if self.remote:
            if self.client is None:
                self._connect()
            ct, hashes = chunks(self.client, self.url, a, b)
        else:
            ct = np.asarray(self.array[tuple(slice(i,j) for i,j in zip(a,b))[::-1]])
            hashes = {}
        if ct.shape!=tuple((b-a)[::-1]):
            raise ValueError("Invalid CT extent")
        return ct, dict(lo_xyz=lo.tolist(), hi_xyz=hi.tolist(),
                        ct_sha256=digest(ct), chunks=hashes, charged_bytes=size)

    def read_tiles(self, keys):
        """Gather aligned 16³ sub-blocks in requested ZYX order, charging one box per 128³ chunk.

        Plan the entire batch before reading any data. Count the containing sub-box
        for a local file, the whole source chunk for a remote array. A later call
        may charge the same source chunk again. No persistent volume cache.
        """
        from .band import BLOCK
        keys = np.asarray(keys)
        if (keys.ndim != 2 or keys.shape[1] != 3 or not len(keys)
                or keys.dtype.kind not in "iu"):
            raise ValueError("Require integer tile keys in ZYX order")
        if len(keys) * BLOCK**3 > self.limit - self.consumed:
            raise ValueError("CT read budget exceeded")
        if (np.any(keys.min(0)[::-1]*BLOCK < self.origin)
                or np.any((keys.max(0)[::-1]+1)*BLOCK > self.origin+self.shape)):
            raise ValueError("CT tile outside array")
        group = 128 // BLOCK
        chunks_zyx = keys // group
        order = np.lexsort(chunks_zyx.T[::-1])
        ids, start = np.unique(chunks_zyx[order], axis=0, return_index=True)
        cuts = start.tolist()+[len(order)]
        required = 0
        batches = []
        for chunk_id, a, b in zip(ids, cuts, cuts[1:]):
            indices = order[a:b]
            requested = keys[indices]
            lo = requested.min(0)[::-1]*BLOCK
            hi = (requested.max(0)[::-1]+1)*BLOCK
            if self.remote and self.ceiling and (chunk_id[0]+1)*128 > self.ceiling:
                raise ValueError("Storage chunk intersects reserved z")
            required += 128**3 if self.remote else int(np.prod(hi-lo))
            batches.append((indices, lo, hi))
        if required > self.limit-self.consumed:
            raise ValueError("CT read budget exceeded")
        data = np.empty((len(keys), BLOCK, BLOCK, BLOCK), dtype=np.uint8)
        hashes = {}
        for indices, lo, hi in batches:
            ct, source = self.read(lo, hi)
            hashes.update(source["chunks"])
            tiles = ct.reshape(tuple(i for n in ct.shape for i in (n//BLOCK,BLOCK)))
            idx = keys[indices]-lo[::-1]//BLOCK
            data[indices] = tiles.transpose(0,2,4,1,3,5)[tuple(idx.T)]
        return data, dict(tiles=len(keys), keys_sha256=digest(keys.astype("<i4")),
                          ct_sha256=digest(data), charged_bytes=required, chunks=hashes)
