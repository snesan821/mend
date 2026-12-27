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


MAX_SCAN = 2**31     # bytes of scan held in memory for one hole, in all buffers together
READING = 4*128**3   # of these, kept free for the block being read, unpacked and copied


def check_memory(held):
    """Stop before a read that would leave more than MAX_SCAN bytes of scan in memory."""
    if held+READING > MAX_SCAN:
        raise ValueError("oversize-volume")


def near_keys(lo, hi, points):
    """XYZ numbers of the 128³ blocks that hold one of the points inside a box."""
    lo, hi = np.asarray(lo), np.asarray(hi)
    inside = np.all((points >= lo) & (points < hi), axis=1)
    keys = np.floor(points[inside]/128).astype(np.int64)
    if not len(keys):
        return keys
    # One integer per block sorts much faster than rows of three.
    first = keys.min(0)
    span = keys.max(0)-first+1
    code = np.unique(((keys-first) @ (span[1]*span[2], span[2], 1)))
    return np.stack((code//(span[1]*span[2]), code//span[2] % span[1], code % span[2]), 1)+first


class Blocks:
    """A CT box of which only some 128³ blocks are held. The rest reads as zero.

    It stands in for a dense ZYX array wherever `recto.geometry.sample` is used.
    """
    dtype, ndim = np.dtype(np.uint8), 3

    def __init__(self, lo, hi, keys):
        check_memory(len(keys)*128**3)
        self.lo, self.hi = np.asarray(lo, np.int64), np.asarray(hi, np.int64)
        self.shape = tuple(int(n) for n in (self.hi-self.lo)[::-1])
        self.keys = np.asarray(keys, np.int64).reshape(-1, 3)
        self.first = self.keys.min(0, initial=2**40)
        self.span = self.keys.max(0, initial=-1)-self.first+3
        code = self._code(self.keys)
        self.order = np.argsort(code)
        self.codes = code[self.order]
        self.data = np.zeros((len(self.keys), 128, 128, 128), np.uint8)

    def _code(self, k):
        k = k-self.first
        return (k[..., 2]*self.span[1]+k[..., 1])*self.span[0]+k[..., 0]

    def _slot(self, k):
        """Index of each block in `data`, or -1."""
        if not len(self.keys):
            return np.full(k.shape[:-1], -1)
        code = self._code(k)
        at = np.minimum(np.searchsorted(self.codes, code), len(self.codes)-1)
        inside = np.all((k >= self.first) & (k < self.first+self.span-2), axis=-1)
        return np.where(inside & (self.codes[at] == code), self.order[at], -1)

    def _values(self, slot, p):
        q = p % 128
        out = np.zeros(slot.shape, np.uint8)
        ok = slot >= 0
        out[ok] = self.data[slot[ok], q[ok, 2], q[ok, 1], q[ok, 0]]
        return out

    def sample(self, xyz):
        """Trilinear, clamped to the box, as scipy's map_coordinates does it for a dense array."""
        p = np.clip(np.asarray(xyz, float).reshape(-1, 3), 0, np.array(self.shape[::-1])-1)
        i = np.floor(p).astype(np.int64)
        f = p-i
        j = np.minimum(i+1, np.array(self.shape[::-1])-1)+self.lo
        i += self.lo
        home = self._slot(i//128)
        crossing = j//128 != i//128
        out = np.zeros(len(p))
        weights = [(1-f[:, k], f[:, k]) for k in range(3)]
        # Nearly every point has all eight corners in one block, where they are a fixed step apart.
        whole = ~crossing.any(1) & (home >= 0)
        first = np.flatnonzero(whole)
        q = i[first] % 128
        flat = ((home[first]*128+q[:, 2])*128+q[:, 1])*128+q[:, 0]
        clamped = (j[first]-i[first]).T      # 0 instead of 1 at the far face of the box
        steps = (clamped[0], clamped[1]*128, clamped[2]*128*128)
        rest = np.flatnonzero(~whole)
        store = self.data.reshape(-1)
        for corner in np.ndindex(2, 2, 2):
            c = np.array(corner, bool)
            w = weights[0][corner[0]]*weights[1][corner[1]]*weights[2][corner[2]]
            value = np.zeros(len(p), np.uint8)
            if len(first):
                value[first] = store[flat+sum(s for s, k in zip(steps, corner) if k)]
            if len(rest):
                at = np.where(c, j[rest], i[rest])
                value[rest] = self._values(self._slot(at//128), at)
            out += w*value
        return out.astype(np.float32).reshape(np.shape(xyz)[:-1])

    def dense(self):
        """The whole box as one array where memory allows it, else this object. Sampling an array is much faster."""
        if int(np.prod(self.shape))+self.data.nbytes+READING > MAX_SCAN:
            return self
        out = np.zeros(self.shape, np.uint8)
        for key, block in zip(self.keys, self.data):
            a, b = np.maximum(self.lo, key*128), np.minimum(self.hi, key*128+128)
            if (b > a).all():
                into, out_of = (tuple(slice(i, j) for i, j in zip(a-o, b-o))[::-1] for o in (self.lo, key*128))
                out[into] = block[out_of]
        return out

    def __getitem__(self, index):
        """A dense copy of a small part, by ZYX slices."""
        z, y, x = (np.arange(n)[s] for n, s in zip(self.shape, index))
        p = np.stack(np.meshgrid(x, y, z, indexing="ij"), -1).transpose(2, 1, 0, 3)+self.lo
        return self._values(self._slot(p//128), p)


def chunk_ranges(lo, hi):
    return [range(int(a)//128, (int(b)-1)//128+1) for a, b in zip(lo, hi)]


class Refused(OSError):
    """An answer with another HTTP status than 200."""
    def __init__(self, status):
        super().__init__(f"HTTP {int(status)}")


# What a request can raise, also over an answer that is not what it should be.
FAILED = (OSError, ValueError, SyntaxError)


def reason(error):
    """The HTTP status or the kind of a failure. Its own text can repeat what the server sent."""
    return str(error) if isinstance(error, Refused) else type(error).__name__


def read_header(client, url):
    """The JSON header of a public array."""
    try:
        with client.get(url+"/.zarray", timeout=(10,30)) as reply:
            if reply.status_code != 200:
                raise Refused(reply.status_code)
            return reply.json()
    except FAILED as error:
        raise OSError(f"cannot read the scan header at {url}: {reason(error)}") from None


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
                    if listing.status_code != 200:
                        raise Refused(listing.status_code)
                    root = ElementTree.fromstring(listing.content)
                    if (root.findtext("{*}Prefix")==key and
                        root.findtext("{*}IsTruncated")=="false" and
                        key not in {node.text for node in root.findall(".//{*}Key")}):
                        return None
                if r.status_code != 200:
                    raise Refused(r.status_code)
                if int(r.headers.get("Content-Length","0")) != 128**3:
                    raise OSError("unexpected byte count")
                blob = r.content
            if len(blob) != 128**3:
                raise OSError("short read")
            return blob
        except FAILED as error:
            if retry == 4:
                raise RuntimeError(f"chunk download failed for {url}: {reason(error)}") from None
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
            if not file.exists():
                raise ValueError(f"There is no scan at {file}")
            try:
                if file.suffix == ".npy":
                    self.array = np.load(file, mmap_mode="r", allow_pickle=False)
                else:
                    import zarr
                    zarr.config.set({"async.concurrency":1, "threading.max_workers":1})
                    self.array = zarr.open_array(store=str(file), mode="r")
            except Exception:
                raise ValueError(f"{file} is not a readable scan array. Give the full-resolution array "
                                 "inside an OME-Zarr, such as volume.zarr/0, or a .npy file") from None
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
        header = read_header(self.client, self.url)
        expected = dict(shape=self.description["shape_zyx"], chunks=[128]*3,
                        compressor=None, order="C", fill_value=0,
                        zarr_format=2, dimension_separator="/", dtype="|u1")
        if not isinstance(header, dict) or any(header.get(k)!=v for k,v in expected.items()) or header.get("filters"):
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
                try:
                    self._connect()
                except Exception:
                    self.__exit__()
                    self.client = None      # the next read checks the header again
                    raise
            ct, hashes = chunks(self.client, self.url, a, b)
        else:
            try:
                ct = np.asarray(self.array[tuple(slice(i,j) for i,j in zip(a,b))[::-1]])
            except MemoryError:
                raise
            except Exception as error:
                raise OSError(f"The scan is damaged: cannot read the box from {a.tolist()} to {b.tolist()} "
                              f"({type(error).__name__})") from None
            hashes = {}
        if ct.shape!=tuple((b-a)[::-1]):
            raise ValueError("Invalid CT extent")
        return ct, dict(lo_xyz=lo.tolist(), hi_xyz=hi.tolist(),
                        ct_sha256=digest(ct), chunks=hashes, charged_bytes=size)

    def read_near(self, lo, hi, points):
        """Like read, but only the 128³ blocks that hold one of the points are loaded."""
        return self.read_blocks(lo, hi, near_keys(lo, hi, points))

    def read_blocks(self, lo, hi, keys):
        """Like read, but only the given 128³ blocks are loaded.

        Used for gaps on strongly curved sheets, where the box is far larger
        than the band around the surface. Everything is checked before the
        first block is read, and memory stays below MAX_SCAN.
        """
        lo, hi = np.asarray(lo), np.asarray(hi)
        if not len(keys):
            raise ValueError("CT box outside array")
        ct = Blocks(lo, hi, keys)
        ranges = [(np.maximum(lo, key*128), np.minimum(hi, key*128+128)) for key in keys]
        low, high = np.min([a for a, _ in ranges], 0)-self.origin, np.max([b for _, b in ranges], 0)-self.origin
        if np.any(low < 0) or np.any(high > self.shape):
            raise ValueError("CT box outside array")
        if self.remote and self.ceiling and (high[2]+127)//128*128 > self.ceiling:
            raise ValueError("Storage chunk intersects reserved z")
        size = sum(128**3 if self.remote else int(np.prod(b-a)) for a, b in ranges)
        if self.consumed+size > self.limit:
            raise ValueError("CT read budget exceeded")
        hashes, parts = {}, []
        for k, (key, (a, b)) in enumerate(zip(keys, ranges)):
            block, source = self.read(a, b)
            ct.data[k][tuple(slice(i, j) for i, j in zip(a-key*128, b-key*128))[::-1]] = block
            hashes.update(source["chunks"])
            parts.append(source["ct_sha256"])
        record = hashlib.sha256("".join(parts).encode()).hexdigest()
        return ct, dict(lo_xyz=lo.tolist(), hi_xyz=hi.tolist(), blocks=len(keys),
                        ct_sha256=record, chunks=hashes, charged_bytes=size)

    def read_tiles(self, keys, *, into=None, first=None, held=0):
        """Gather aligned 16³ sub-blocks in requested ZYX order, charging one box per 128³ chunk.

        With `into`, a dense ZYX array whose corner is block `first`, the tiles
        go straight to their place in it and are not held a second time. `held`
        counts scan bytes the caller keeps meanwhile, for the memory limit.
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
        check_memory(held + (len(keys)*BLOCK**3 if into is None else into.nbytes))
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
        if into is None:
            data = np.empty((len(keys), BLOCK, BLOCK, BLOCK), dtype=np.uint8)
        else:
            blocks = into.reshape(tuple(i for n in into.shape for i in (n//BLOCK,BLOCK))).transpose(0,2,4,1,3,5)
            at = keys-first
        hashes = {}
        for indices, lo, hi in batches:
            ct, source = self.read(lo, hi)
            hashes.update(source["chunks"])
            tiles = ct.reshape(tuple(i for n in ct.shape for i in (n//BLOCK,BLOCK)))
            idx = keys[indices]-lo[::-1]//BLOCK
            part = tiles.transpose(0,2,4,1,3,5)[tuple(idx.T)]
            if into is None:
                data[indices] = part
            else:
                blocks[tuple(at[indices].T)] = part
        if into is None:
            data_sha256 = digest(data)
        else:
            data, total = into, hashlib.sha256()
            for i in range(0, len(keys), 512):      # the same bytes in the same order as above
                total.update(np.ascontiguousarray(blocks[tuple(at[i:i+512].T)]))
            data_sha256 = total.hexdigest()
        return data, dict(tiles=len(keys), keys_sha256=digest(keys.astype("<i4")),
                          ct_sha256=data_sha256, charged_bytes=required, chunks=hashes)
