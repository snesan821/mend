"""Geometry replay tests. No public data, optional Parquet reader or network required."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from examples import reproduce as demo


def plane(n):
    r, c = np.mgrid[:n, :n]
    return np.stack((2*c+200, 2*r+200, np.full_like(r, 320)), -1).astype("f4")


def record(scan="PHerc0125", length=200):
    surface = plane(length)
    return dict(id=scan+"-test", scroll=scan, scan=demo.targets()[scan]["url"].replace(
        demo.HOST, "https://vesuvius-challenge-open-data.s3.amazonaws.com/"),
        **{"3DINK_PRIZE_ALLOWED":True}, **{k:surface[..., i] for i, k in enumerate("xyz")})


class Panel(unittest.TestCase):
    def test_plan_does_not_open_sources(self):
        with patch.object(demo, "records", side_effect=AssertionError), \
             patch.object(demo, "Scan", side_effect=AssertionError), redirect_stdout(io.StringIO()) as f:
            self.assertEqual(demo.main([]), 0)
            self.assertIn("130 sites, 150 masks, 2870 MiB", f.getvalue())
            self.assertNotIn("train-00005-of", f.getvalue())

    def test_selectors_and_totals(self):
        rows = demo.select()
        self.assertEqual(sorted({r[0] for r in rows}), sorted(demo.SHARDS))
        self.assertEqual(len({q[:2] for q in rows}), len(rows))
        self.assertEqual(len(demo.select("primary")), 120)
        self.assertEqual(len(demo.select("width")), 10)
        self.assertEqual(demo.cost(demo.select(part=0)), 184*2**20)
        total = sum(m.sum() for e in demo.select("primary") for _, m, _ in demo.masks(e[3]))
        self.assertEqual(total, 54782)
        with self.assertRaises(ValueError):
            demo.select("primary", 2)

    def test_budget_before_input_or_network(self):
        with patch.object(demo, "records", side_effect=AssertionError), \
             patch.object(demo, "Scan", side_effect=AssertionError), \
             redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            for args in (["--fetch"], ["--atlas", "unused"], ["--atlas", "unused", "--fetch"],
                         ["--atlas", "unused", "--fetch", "--part", "0", "--max-read-mib", "183"]):
                with self.assertRaises(SystemExit) as result:
                    demo.main(args)
                self.assertEqual(result.exception.code, 1)

    def test_original_identity_and_use_bit(self):
        row = record()
        self.assertIn("shape_zyx", demo.allowed(row, "PHerc0125"))
        for change in ({"3DINK_PRIZE_ALLOWED":False}, dict(scan="unused"), dict(id="other"),
                       dict(scroll="other"), {"3DINK_PRIZE_ALLOWED":1}):
            with self.assertRaises(ValueError):
                demo.allowed(dict(row, **change), "PHerc0125")

    def test_hash_before_decoding(self):
        payload = b"input"
        f = io.BytesIO(payload)
        sha = hashlib.sha256(payload).hexdigest()
        demo.verified(f, 5, sha)
        self.assertEqual(f.read(), payload)
        for n, h in ((4, sha), (5, "wrong")):
            with self.assertRaises(ValueError):
                demo.verified(f, n, h)

    def test_known_plane_thresholds(self):
        ref = plane(10)
        hole = np.zeros(ref.shape[:2], bool)
        hole[4, 2:8] = True
        guess = ref.copy()
        guess[hole, 2] += [-8.5, -8., -4., 1., 1.25, 4.5]
        q = demo.metrics(ref, guess, hole)
        self.assertEqual((q["n"], q["within1"], q["gt4"], q["gt8"]), (6, 1, 3, 1))
        guess[1, 1, 2] -= 1
        with self.assertRaises(ValueError):
            demo.metrics(ref, guess, hole)

    def test_grid_rules_and_mask_punch(self):
        original = plane(220)
        for pattern in (*demo.SHAPES, "widths"):
            for group, ref, damaged, lo, hi in demo.windows(original, pattern):
                hole = damaged[..., 0] < 0
                self.assertTrue(np.all(damaged[hole] == -1))
                self.assertTrue(np.array_equal(damaged[~hole], ref[~hole]))
                self.assertTrue(np.all(lo >= 0) and np.all(hi > lo))
                self.assertFalse(hole[:4].any() or hole[:, :4].any())
                if group != "primary":
                    self.assertEqual(hole.sum(), int(group)**2)
        for mesh in (plane(20), np.full_like(original, 127.), np.full_like(original, -1.)):
            with self.assertRaises(ValueError):
                list(demo.windows(mesh, "widths"))

    def test_budget_and_whole_chunk_reservation(self):
        conf = {"shape_zyx": [400]*3, "exclude_z": 257}
        low = np.asarray([1, 1, 230])
        demo.check_box(conf, low, np.asarray([10, 10, 256]), 1)
        for end, count in ((256, 2), (257, 2), (500, 1), (230, 1)):
            with self.assertRaises(ValueError):
                demo.check_box(conf, low, np.asarray([10, 10, end]), count)

    def test_reject_cursor_overwrite(self):
        with tempfile.TemporaryDirectory() as t, redirect_stdout(io.StringIO()), \
             redirect_stderr(io.StringIO()), patch.object(demo, "records", side_effect=AssertionError):
            csv_file = Path(t)/"out.csv"
            csv_file.write_text("original")
            with self.assertRaises(SystemExit):
                demo.main(["--part", "0", "--atlas", t, "--cache", t, "--csv", str(csv_file)])
            self.assertEqual(csv_file.read_text(), "original")

    def test_charge_digest_and_cache(self):
        lo, hi = np.array([1, 2, 3]), np.array([8, 10, 40])
        ct = np.ones(tuple((hi-lo)[::-1]), dtype="u1")
        h = demo.digest(ct)
        entry = (0, 1, "PHerc0125", "wide", 1, h)
        with tempfile.TemporaryDirectory() as temp, patch.object(demo, "Scan") as scan:
            cache = Path(temp)
            with self.assertRaises(ValueError):
                demo.obtain(entry, lo, hi, cache, False)
            scan.assert_not_called()
            op = scan.return_value.__enter__.return_value.read
            op.return_value = ct, dict(charged_bytes=2**21)
            t = demo.obtain(entry, lo, hi, cache, True)
            np.testing.assert_array_equal(t, demo.obtain(entry, lo, hi, cache, False))
            wrong = ct.copy()
            wrong[0, 0, 1] = 2
            np.save(cache/(h+".npy"), wrong)
            with self.assertRaises(ValueError):
                demo.obtain(entry, lo, hi, cache, True)
            self.assertEqual(op.call_count, 1)

    def test_shared_box_and_subsets(self):
        row = record()
        jobs = list(demo.windows(plane(200), "widths"))
        lo, hi = jobs[-1][-2:]
        count = int(np.prod([len(r) for r in demo.chunk_ranges(lo, hi)]))
        entry = (0, 1, "PHerc0125", "widths", count, "unused")
        whole = np.zeros(tuple((hi-lo)[::-1]), dtype="u1")
        shapes = []

        def stub(damaged, ct, start):
            shapes.append(ct.shape)
            ref = jobs[len(shapes)-1][1]
            return (("Mend", ref, "write"), ("biharmonic", ref, ""))

        with patch.object(demo, "obtain", return_value=whole) as get, \
             patch.object(demo, "forecasts", side_effect=stub):
            estimates = list(demo.evaluate(entry, row))
        self.assertEqual(get.call_count, 1)
        self.assertEqual(len(estimates), 6)
        self.assertEqual([tuple((q[4]-q[3])[::-1]) for q in jobs], shapes)
        self.assertTrue(all(q["normal"] == q["gt4"] == 0 for q in estimates))
