"""No network. Compare selected subsets with explicit direct calls on the same coordinates."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import unittest

import numpy as np

from mend.__main__ import main
from mend.access import Scan
from recto import surface
from mend.priority import prioritize
from recto.repair import repair
from tests.test_application import plane, volume


class Priority(unittest.TestCase):
    def setUp(self):
        self.full = volume()
        self.src = plane()
        # Both holes use the same storage chunk. Put the larger one last.
        self.src.xyz = self.src.xyz[::-1].copy()

    def fetch(self, client, url, lo, hi):
        zyx = tuple(slice(a,b) for a,b in zip(lo,hi))[::-1]
        return self.full[zyx].copy(), {"0/0/0":"fixture"}

    def test_larger_later(self):
        with patch.object(Scan, "_connect"), patch("recto.volume.chunks", side_effect=self.fetch) as calls:
            x, first, report = prioritize(self.src, Scan("PHerc0800", 2))
            y, other, equivalent = repair(self.src, Scan("PHerc0800", 2), locations=[(14,5)])
        self.assertEqual(calls.call_count, 2)
        self.assertEqual(report["schedule"]["default"], [1])
        self.assertEqual(report["schedule"]["selected"], [2])
        self.assertEqual(report["schedule"]["planned_nodes"], 16)
        self.assertEqual(report["decisions"][0]["skip"], "Skipped by area schedule")
        self.assertEqual(report["decisions"][1], equivalent["decisions"][0])
        self.assertEqual(report["charged_bytes"], 2**21)
        np.testing.assert_array_equal(x.xyz,y.xyz)
        np.testing.assert_array_equal(first,other)

    def test_shifted(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dest, ordinary = (Path(tmp)/d for d in ("source", "area", "ordinary"))
            surface.write(src, self.src)
            options = ["--scan", "PHerc0800", "--max-read-mib", "2"]
            with redirect_stdout(io.StringIO()), patch.object(Scan, "_connect"), \
                    patch("recto.volume.chunks", side_effect=self.fetch) as calls:
                self.assertEqual(main([str(src), str(dest), *options, "--prioritize-area"]), 0)
                self.assertEqual(main([str(src), str(ordinary), *options]), 0)
                self.assertEqual(calls.call_count, 2)
            first, second = [json.loads((d/"repair.json").read_text()) for d in (ordinary, dest)]
            self.assertNotIn("schedule", first)
            self.assertEqual(second["schedule"]["selected"], [2])
            self.assertEqual(second["schedule"]["default"], [1])
            self.assertEqual(second["written"], 16)
            self.assertGreater(second["written"], first["written"])
            self.assertEqual(first["charged_bytes"], second["charged_bytes"])
            self.assertEqual(second["charged_bytes"], 2**21)
            for grid in (src,dest,ordinary):
                known = self.src.valid
                np.testing.assert_array_equal(surface.read(grid).xyz[known], self.src.xyz[known])

    def test_misuse(self):
        for args in [["--plan"], ["dst", "--volume", "local.npy"],
                     ["dst", "--scan", "PHerc0800", "--at", "2", "4", "--sections"]]:
            with self.subTest(args=args), redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit):
                main(["src", *args, "--prioritize-area"])
            self.assertIn("--prioritize-area requires --scan", errors.getvalue())

    def test_zero_feasible(self):
        with patch.object(Scan, "_connect", side_effect=AssertionError):
            x, mask, report = prioritize(self.src,Scan("PHerc0800",1))
        self.assertEqual(report["schedule"]["selected"], [])
        self.assertEqual(report["charged_bytes"],0)
        self.assertFalse(mask.any())
        np.testing.assert_array_equal(x.xyz,self.src.xyz)

    def test_all_fit(self):
        with patch.object(Scan, "_connect"), patch("recto.volume.chunks", side_effect=self.fetch):
            x, a, r = prioritize(self.src, Scan("PHerc0800",4))
            y, b, t = repair(self.src, Scan("PHerc0800",4))
        self.assertEqual(r.pop("schedule")["selected"],[1,2])
        self.assertEqual(r,t)
        np.testing.assert_array_equal(x.xyz,y.xyz)
        np.testing.assert_array_equal(a,b)

    def test_mask_and_adaptive(self):
        self.src.enabled[14,6] = False
        with patch.object(Scan, "_connect"), patch("recto.volume.chunks",side_effect=self.fetch):
            _, _, r = prioritize(self.src,Scan("PHerc0800",4))
            self.assertEqual(r["schedule"]["selected"],[1])
            self.assertEqual(r["decisions"][1]["skip"],"protected-mask")
            with patch("mend.priority.schedule",return_value=None):
                _, _, r = prioritize(self.src,Scan("PHerc0800",4))
                self.assertEqual(r["schedule"]["policy"],"default")
