"""Offline checks for public scan transport, read boundaries and the command."""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from numcodecs import blosc
import numpy as np

from mend import DISPLAY_NAME
from mend.__main__ import main
from mend.access import Scan, BLOSC, CHUNK_BYTES, decode, verify_header
from mend.targets import BLOSC_ZSTD, targets
from recto.volume import HOST
from recto import surface
from tests.test_application import plane


class Transport(unittest.TestCase):
    def test_lengths(self):
        buf = np.arange(CHUNK_BYTES, dtype="u1")
        frame = blosc.compress(buf, typesize=1, clevel=3, shuffle=1, cname=b"zstd")
        self.assertEqual(len(decode(frame)), len(buf))
        self.assertEqual(decode(frame), buf.tobytes())
        for data in (b"", frame[:24], frame[:-1], frame+b"0", frame[:4]+bytes(4)+frame[8:]):
            with self.assertRaises(OSError):
                decode(data)

    def test_strict(self):
        entry = dict(shape=[1024]*3, chunks=[128]*3, compressor=BLOSC, order="C", fill_value=0,
                     zarr_format=2, dimension_separator="/", dtype="|u1", filters=[])
        verify_header(entry, [1024]*3, True)
        for change in ({"compressor": None}, {"filters": ["x"]}, {"order": "F"}, {"shape": [1000]*3}):
            with self.assertRaises(ValueError):
                verify_header(dict(entry, **change), [1024]*3, True)
        entry.pop("compressor")
        with self.assertRaises(ValueError):
            verify_header(entry, [1024]*3, False)

    def test_catalog(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(main(["--catalog"]), 0)
        self.assertEqual(len(out.getvalue().splitlines()), len(targets()))
        for name in targets():
            with Scan(name, 1) as v, patch.object(v, "_connect", side_effect=AssertionError):
                self.assertEqual(v.compressed, name in BLOSC_ZSTD)
                self.assertTrue(v.url.startswith(HOST + name.split("-")[0] + "/volumes/"))
                with self.assertRaisesRegex(ValueError, "budget"):
                    v.read(np.zeros(3, int), np.ones(3, int))
                self.assertEqual(v.consumed, 0)
                if v.ceiling:
                    v.limit = 1 << 29
                    lo = np.array([1, 1, v.ceiling])
                    with self.assertRaisesRegex(ValueError, "reserved"):
                        v.read(lo, lo + 1)
                    self.assertEqual(v.consumed, 0)

    def test_budget_shortfall(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dest = Path(tmp)/"in", Path(tmp)/"new"
            surface.write(src, plane())
            text = io.StringIO()
            with redirect_stdout(text), patch.object(Scan, "_connect", side_effect=AssertionError):
                self.assertEqual(main([str(src), str(dest), "--strict", "--scan", "PHerc0800", "--max-read-mib", "1"]), 0)
            self.assertIn(DISPLAY_NAME + " proposed 0 vertices.", text.getvalue())
            report = json.loads((dest/"repair.json").read_text())
            self.assertEqual(report["charged_bytes"], 0)
            self.assertTrue(any("budget" in row["skip"] for row in report["decisions"]))


if __name__ == "__main__":
    unittest.main()
