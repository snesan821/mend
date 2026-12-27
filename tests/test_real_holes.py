"""The rules that came from holes in published segments: spacing, rims, edges, sheet changes, reading."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from mend import __main__ as command
from mend.access import Scan
from mend.fill import fill
from mend.rims import open_edge, trim
from mend.targets import targets
from mend.windings import Walls
from recto import evidence, surface
from recto.geometry import bridge, extend
from recto.repair import RISK, STILL, doubtful, plan
from recto.solver import estimate
from recto.surface import Surface
from recto.volume import Blocks, bounds
from tests.test_fill import Memory, scan, sheet, spiral


def two_layers(size=360, depth=140, low=62., high=78.):
    """Two flat layers 16 voxels apart."""
    y, x = np.mgrid[:size, :size]
    texture = 1+.25*np.sin(x*.5)+.2*np.sin(y*.7)
    d = np.arange(depth)[:, None, None].astype(float)
    layer = sum(np.exp(-.5*((d-z)/2.2)**2) for z in (low, high))
    return np.clip(30+150*texture*layer, 0, 255).astype("u1")


def flat(z, step=20., n=15):
    i, j = np.indices((n, n), dtype=float)
    p = np.stack((40+j*step, 40+i*step, np.broadcast_to(z, (n, n))), -1).astype("f4")
    return Surface(p, np.ones((n, n), bool), [1/step, 1/step], "flat")


class SheetChange(unittest.TestCase):
    def test_a_released_side_shows_that_it_is_on_another_sheet(self):
        """A fill that runs from one layer on the left to the next on the right, at two spacings."""
        for right, least, most in ((78., 5., 20.), (62., 0., .5)):
            for step in (20., 5.):
                k = int(20/step)
                n = 14*k+1
                j = np.arange(n)/k
                s = flat(np.interp(j, [4, 10], [62., right])[None], step=step, n=n)
                hole = np.zeros((n, n), bool)
                hole[1:-1, 4*k+1:10*k] = True
                closure, _ = evidence.release(two_layers(), s.xyz.astype(float), hole, step)
                missed = max(map(abs, evidence.by_side(np.where(hole, np.nan, closure), hole)))
                self.assertTrue(least <= missed <= most, (right, step, missed))

    def test_a_doubtful_fill_stays_open_and_says_why(self):
        for sides, reason in (([9., 0., -8., 0.], "its sides lie on different sheets"),
                              ([1., 0., -1., 0.], "the scan does not carry the sheet across")):
            s = flat(62.)
            s.xyz[4:11, 5:10] = -1
            with (patch.object(evidence, "risk", lambda table, hole, step: np.where(hole, .5, 0.)),
                  patch.object(evidence, "by_side", lambda closure, hole: sides)):
                _, changed, _, report = fill(s, Memory(two_layers()))
            row = report["decisions"][0]
            self.assertEqual((int(changed.sum()), row["skip"]), (0, "refused"))
            self.assertEqual(row["left_open_because"], {reason: 35})

    def test_the_same_hole_on_one_sheet_is_completed(self):
        s = flat(62.)
        true = s.xyz.copy()
        s.xyz[4:11, 5:10] = -1
        out, changed, _, report = fill(s, Memory(two_layers()))
        self.assertEqual(report["completed"], 1)
        self.assertLess(np.abs(out.xyz-true)[..., 2].max(), 1.5)


class Spacing(unittest.TestCase):
    def test_five_and_twenty_voxels_give_the_same_answer(self):
        rows = []
        for step in (20., 5.):
            k = int(20/step)
            s = flat(62., step=step, n=14*k+1)
            s.xyz[4*k:10*k+1, 5*k:9*k+1] = -1
            report = fill(s, Memory(two_layers()))[3]
            self.assertEqual(report["completed"], 1)
            rows.append(report["decisions"][0]["diagnostics"])
        self.assertAlmostEqual(rows[0]["risk_max"], rows[1]["risk_max"], delta=.02)

    def test_a_small_doubtful_part_is_closed_with_the_rest(self):
        hole = np.ones((10, 10), bool)
        danger = np.full((10, 10), .01)
        danger[4, 4:9] = (RISK+STILL)/2
        self.assertFalse(doubtful(danger, hole).any())
        danger[4, 4] = STILL+.01
        self.assertEqual(int(doubtful(danger, hole).sum()), 5)
        danger[:3] = RISK+.01
        self.assertEqual(int(doubtful(danger, hole).sum()), 35)


class BesideTheEdge(unittest.TestCase):
    def hole(self):
        s = sheet(step=20., n=15)
        true = s.xyz.copy()
        s.xyz[4:8, 4:8] = -1
        s.xyz[4:8, 10:] = -1        # open background, two points from the hole
        return s, true

    def test_it_is_filled_when_most_of_the_rim_is_traced(self):
        s, true = self.hole()
        self.assertEqual([r["skip"] for _, r in plan(s)], ["other-gap-in-rim", "edge"])
        out, changed, _, report = fill(s, Memory(scan()))
        self.assertTrue(changed[4:8, 4:8].all())
        self.assertEqual(int(changed.sum()), 16)
        self.assertLess(np.abs(out.xyz-true)[4:8, 4:8].max(), 2.)

    def test_the_surface_goes_straight_on_past_the_last_points(self):
        s, true = self.hole()
        gone = ~s.valid
        flat_part = extend(np.where(gone[..., None], 0, s.xyz), gone)
        stopped = bridge(np.where(gone[..., None], 0, s.xyz), gone)
        self.assertLess(np.abs(flat_part-true)[4:8, 14, 0].max(), 10)
        self.assertGreater(np.abs(stopped-true)[4:8, 14, 0].max(), 20)

    def test_trimming_never_joins_a_hole_to_the_outside(self):
        s = sheet()
        s.xyz[20:30, 20:30] = -1
        s.xyz[20:30, 32:] = -1
        s.xyz[20:30, 30] = s.xyz[20:30, 31]+(0, 0, 30)       # the strip between them is torn
        trimmed, opened = trim(s)
        self.assertTrue(opened[22:28, 30].all())
        hole = np.zeros(s.valid.shape, bool)
        hole[20:30, 20:30] = True
        self.assertFalse(open_edge(~trimmed.valid & ~trimmed.aside)[hole].any())
        rows = [r for _, r in plan(trimmed, near_edge=True)]
        self.assertIn(100, [r["missing"] for r in rows])


class TracedPoints(unittest.TestCase):
    def damaged(self, folder):
        s = sheet()
        s.xyz[25:35, 25:35] = -1
        s.xyz[24, 28] = s.xyz[24, 26]
        surface.write(folder/"in", s)
        np.save(folder/"ct.npy", scan())
        return s

    def run_command(self, folder, name, *more):
        with redirect_stdout(io.StringIO()) as text:
            self.assertEqual(command.main([str(folder/"in"), str(folder/name), "--volume", str(folder/"ct.npy"), *more]), 0)
        return surface.read(folder/name), json.loads((folder/name/"repair.json").read_text()), text.getvalue()

    def test_none_changes_unless_asked(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            s = self.damaged(t)
            out, report, text = self.run_command(t, "kept")
            np.testing.assert_array_equal(out.xyz[s.valid], s.xyz[s.valid])
            self.assertEqual(report["replaced_rim_points"], 0)
            self.assertEqual(report["completed"], 1)
            self.assertIn("Of 1 enclosed holes in the input, 1 are complete now.", text)
            out, report, _ = self.run_command(t, "replaced", "--replace-rim")
            self.assertGreater(report["replaced_rim_points"], 0)
            self.assertFalse(np.array_equal(out.xyz[s.valid], s.xyz[s.valid]))


class CrossingTrace(unittest.TestCase):
    def test_a_crossing_of_the_trace_is_not_blamed_on_the_fill(self):
        s = spiral()
        n = s.xyz.shape[0]
        region = (slice(n//2-8, n//2+8), slice(8, 24))
        moved = s.xyz.copy()
        v = moved[region][..., :2]-400
        moved[region] = np.concatenate([400+v*(1-34/np.linalg.norm(v, axis=-1, keepdims=True)), moved[region][..., 2:]], -1)
        inner = np.zeros((16, 16), bool)
        inner[5:11, 5:11] = True
        for forgive, blamed in ((False, True), (True, False)):
            walls = Walls(moved, s.valid, forgive=forgive)
            walls.agreement = 1.
            self.assertEqual(bool(walls(moved[region], inner, region)[1].any()), blamed)
        # A fill that alone goes through the wall still counts.
        walls = Walls(s.xyz, s.valid, forgive=True)
        fill_only = np.where(inner[..., None], moved[region], s.xyz[region])
        self.assertGreater(int(walls(fill_only, inner, region)[1].sum()), 20)


class Search(unittest.TestCase):
    def test_a_solve_at_its_limit_goes_on(self):
        size, n, step = 460, 21, 20.
        y, x = np.mgrid[:size, :size]

        def height(x, y):
            return 50+75*np.exp(-((x-230.)**2+(y-230.)**2)/(2*48.**2))
        d = np.arange(170)[:, None, None]-height(x, y)
        ct = np.clip(30+150*(1+.25*np.sin(x*.5)+.2*np.sin(y*.7))*np.exp(-.5*(d/3.)**2), 0, 255).astype("u1")
        i, j = np.indices((n, n), dtype=float)
        gx, gy = 30+j*step, 30+i*step
        true = np.stack((gx, gy, height(gx, gy)), -1).astype("f4")
        p = true.copy()
        p[5:16, 5:16] = -1
        lo = np.array([0, 0, 0])
        errors, marks = [], []
        for go_on in (False, True):
            e = estimate(p, ct, lo, go_on=go_on)
            marks.append(e.metrics.get("went_on", False))
            errors.append(np.abs(e.points[8:13, 8:13, 2]-height(e.points[8:13, 8:13, 0], e.points[8:13, 8:13, 1])).mean())
        self.assertEqual(marks, [False, True])
        self.assertLess(errors[1], errors[0])


class TopThird(unittest.TestCase):
    name = next(k for k, v in targets().items() if v["exclude_z"])

    def test_the_whole_scan_may_be_read_for_filling(self):
        self.assertIsNotNone(Scan(self.name).ceiling)
        self.assertIsNone(Scan(self.name, whole=True).ceiling)

    def test_the_command_reads_it_unless_told_otherwise(self):
        seen = []

        class Stop(Exception):
            pass

        def fake(scan, limit, level, whole):
            seen.append(whole)
            raise OSError("stop here")
        with tempfile.TemporaryDirectory() as t, patch.object(command, "Scan", fake), redirect_stdout(io.StringIO()):
            s = sheet()
            surface.write(Path(t)/"in", s)
            for more in ((), ("--skip-top-third",)):
                with self.assertRaises(SystemExit), patch("sys.stderr", io.StringIO()):
                    command.main([str(Path(t)/"in"), str(Path(t)/"out"), "--scan", self.name, *more])
        self.assertEqual(seen, [True, False])


class Reading(unittest.TestCase):
    def test_blocks_become_the_same_dense_box(self):
        rng = np.random.default_rng(3)
        keys = np.array([[0, 0, 0], [1, 0, 1], [1, 1, 1]])
        b = Blocks([5, 7, 9], [250, 240, 230], keys)
        b.data[:] = rng.integers(0, 255, b.data.shape, dtype=np.uint8)
        full = b.dense()
        self.assertEqual(full.shape, b.shape)
        np.testing.assert_array_equal(full, b[:, :, :])

    def test_only_blocks_near_the_surface_are_read(self):
        s = sheet(step=20., n=45)
        s.xyz[..., 2] = 200+.6*s.xyz[..., 0]                 # a steep sheet in a box of many blocks
        s.xyz[12:33, 12:33] = -1
        (gap, row), = plan(s, near_edge=True)
        lo, hi = bounds(s.xyz[s.valid])
        self.assertLess(row["blocks"], int(np.prod((hi-1)//128-lo//128+1)))


class Evidence(unittest.TestCase):
    def test_a_released_side_comes_back_to_its_own_sheet(self):
        s = flat(62.)
        hole = np.zeros(s.valid.shape, bool)
        hole[5:10, 5:10] = True
        closure, moved = evidence.release(two_layers(), s.xyz.astype(float), hole, 20.)
        self.assertLess(np.nanmax(np.abs(closure)), 2.)
        self.assertLess(moved.max(), 2.)


if __name__ == "__main__":
    unittest.main()
