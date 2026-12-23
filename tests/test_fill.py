"""Rims, windings, creases, slits, spacing and coarse levels on small invented surfaces."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from mend import level, slits
from mend.__main__ import main
from mend.fill import fill
from mend.rims import restore, trim
from mend.windings import Walls, folded
from recto import surface
from recto.guard import turns_back
from recto.repair import attached, plan, repair
from recto.surface import Surface
from recto.volume import Volume


def sheet(step=4., n=60, z=70., bend=6.):
    """A gently waved sheet over x and y, and CT with a bright layer on it."""
    i, j = np.indices((n, n), dtype=float)
    x, y = 60+j*step, 60+i*step
    p = np.stack((x, y, z+bend*np.sin(x/40.)*np.cos(y/50.)), -1).astype("f4")
    return Surface(p, np.ones((n, n), bool), [1/step, 1/step], "sheet")


def scan(size=360, depth=140, z=70., bend=6.):
    y, x = np.mgrid[:size, :size]
    height = z+bend*np.sin(x/40.)*np.cos(y/50.)
    texture = 1+.25*np.sin(x*.5)+.2*np.sin(y*.7)
    d = np.arange(depth)[:, None, None]-height
    return np.clip(30+150*texture*np.exp(-.5*(d/2.2)**2), 0, 255).astype("u1")


def spiral(turns=3, step=8., pitch=24., width=30):
    """Rows run along a spiral, columns along its axis."""
    t, points = 0., []
    while t < turns*2*np.pi:
        r = 120+pitch*t/(2*np.pi)
        points.append((400+r*np.cos(t), 400+r*np.sin(t)))
        t += step/r
    a = np.array(points)
    p = np.empty((len(a), width, 3), "f4")
    p[..., :2] = a[:, None]
    p[..., 2] = 100+np.arange(width)*step
    return Surface(p, np.ones(p.shape[:2], bool), [1/step, 1/step], "spiral")


class Memory(Volume):
    def __init__(self, ct, limit_mib=1000):
        self.array, self.origin, self.remote, self.client = ct, np.zeros(3, np.int64), False, None
        self.shape, self.consumed, self.limit = np.array(ct.shape[::-1]), 0, limit_mib*2**20
        self.description = {}


class Spacing(unittest.TestCase):
    def test_same_hole_at_four_and_twenty(self):
        """The limits count solver unknowns, not input points."""
        for step, n in ((4., 230), (20., 60)):
            i, j = np.indices((n, n), dtype=float)
            p = np.stack((500+j*step, 500+i*step, np.full((n, n), 900.)), -1).astype("f4")
            k = int(400/step)
            mid = n//2
            p[mid-k//2:mid-k//2+k, mid-k//2:mid-k//2+k] = -1
            p[mid-k//2, mid-k//2] = (500+(mid-k//2)*step, 500+(mid-k//2)*step, 900.)   # not a perfect rectangle
            rows = [r for _, r in plan(Surface(p, np.ones((n, n), bool), [1/step]*2))]
            self.assertEqual([r["skip"] for r in rows], [""], step)

    def test_fill_at_four_voxels(self):
        s = sheet()
        true = s.xyz.copy()
        s.xyz[22:38, 20:36] = -1
        out, changed, suspect, report = fill(s, Memory(scan()))
        self.assertEqual(int(changed.sum()), 256)
        self.assertLess(np.abs(out.xyz-true)[..., 2].max(), 1.)
        np.testing.assert_array_equal(out.xyz[~changed], true[~changed])


class Neighbors(unittest.TestCase):
    def test_close_gaps_are_joined_and_far_ones_are_context(self):
        s = sheet()
        true = s.xyz.copy()
        s.xyz[20:26, 20:26] = -1
        s.xyz[20:26, 28:34] = -1      # two points apart, solved together
        s.xyz[33:36, 21:24] = -1      # seven points away, inside no rim
        rows = [r for _, r in plan(s)]
        self.assertEqual([r.get("joined") for r in rows], [[1, 2], None])
        out, changed, _, _ = fill(s, Memory(scan()))
        self.assertTrue(out.valid.all())
        self.assertLess(np.abs(out.xyz-true)[..., 2].max(), 1.)

    def test_loose_pieces_are_dropped(self):
        hole = np.zeros((20, 20), bool)
        hole[4:16, 4:16] = True
        write = hole.copy()
        write[6:14, 6:14] = False
        write[9:11, 9:11] = True      # an island in the middle
        kept = attached(write, ~hole)
        self.assertFalse(kept[9:11, 9:11].any())
        self.assertTrue(kept[4, 4:16].all())


class Rims(unittest.TestCase):
    def test_trim_opens_damage_and_restore_puts_it_back(self):
        s = sheet()
        s.xyz[25:35, 25:35] = -1
        clean = s.xyz.copy()
        s.xyz[24, 28] = s.xyz[24, 26]                    # folded back onto its neighbor
        opened_surface, opened = trim(s)
        self.assertTrue(opened[24, 28])
        self.assertLess(opened.sum(), 40)
        self.assertFalse(opened[:10].any())
        back = restore(s, opened_surface, np.zeros_like(opened), opened)
        np.testing.assert_array_equal(back.xyz, s.xyz)
        out, changed, _, report = fill(s, Memory(scan()))
        self.assertGreater(report["replaced_rim_points"], 0)
        self.assertFalse(folded(out.xyz, out.valid).any())
        self.assertLess(np.abs(out.xyz[24, 28]-clean[24, 28]).max(), 1.5)

    def test_strict_never_moves_a_measured_point(self):
        s = sheet()
        s.xyz[25:35, 25:35] = -1
        s.xyz[24, 28] = s.xyz[24, 26]
        out, changed, _, report = fill(s, Memory(scan()), strict=True)
        np.testing.assert_array_equal(out.xyz[s.valid], s.xyz[s.valid])


class Windings(unittest.TestCase):
    def test_order_and_crossing(self):
        s = spiral()
        walls = Walls(s.xyz, s.valid)
        self.assertTrue(walls.usable)
        self.assertGreater(walls.agreement, .99)
        # Push a patch of the second winding inward through the first.
        n = s.xyz.shape[0]
        region = (slice(n//2-8, n//2+8), slice(8, 24))
        moved = s.xyz.copy()
        v = moved[region][..., :2]-400
        moved[region] = np.concatenate([400+v*(1-34/np.linalg.norm(v, axis=-1, keepdims=True)), moved[region][..., 2:]], -1)
        depth, behind = walls(moved[region], np.ones((16, 16), bool), region)
        self.assertGreater(depth, 5)
        self.assertGreater(behind.mean(), .9)
        depth, behind = walls(s.xyz[region], np.ones((16, 16), bool), region)
        self.assertEqual(int(behind.sum()), 0)

    def test_single_sheet_has_no_walls(self):
        s = sheet()
        self.assertFalse(Walls(s.xyz, s.valid).usable)


class Creases(unittest.TestCase):
    def test_lines_that_head_away_stay_open(self):
        s = sheet(bend=0.)
        hole = np.zeros(s.valid.shape, bool)
        hole[24:36, 20:40] = True
        self.assertFalse(turns_back(s.xyz, hole, ~hole).any())
        # Above columns 20 to 29 the sheet turns the corner and runs back.
        p = s.xyz.copy()
        p[18:24, 20:30, 1] = p[18, 20:30, 1]-4*np.arange(6)[:, None]
        back = turns_back(p, hole, ~hole)
        self.assertTrue(back[24:36, 20:30].all())
        self.assertFalse(back[24:36, 31:].any())


class Reading(unittest.TestCase):
    def test_blocks_near_the_surface_equal_the_dense_box(self):
        ct = np.random.default_rng(0).integers(0, 255, (300, 300, 300), dtype=np.uint8)
        v = Memory(ct)
        points = np.array([[10., 10., 10.], [250., 20., 140.]])
        lo, hi = np.array([5, 5, 5]), np.array([280, 290, 270])
        part, source = v.read_near(lo, hi, points)
        self.assertEqual(source["blocks"], 2)
        dense = ct[5:270, 5:290, 5:280]
        np.testing.assert_array_equal(part[:123, :123, :123], dense[:123, :123, :123])
        self.assertEqual(int(part[200:, 200:, :100].max()), 0)

    def test_levels(self):
        s = sheet(step=20.)
        s.xyz[5, 5] = -1
        small = level.down(s, 2)
        self.assertEqual(small.scale_xy, [.2, .2])
        changed = np.zeros(s.valid.shape, bool)
        changed[7, 7] = True
        back = level.up(s, small, changed, 2)
        np.testing.assert_array_equal(back.xyz[~changed], s.xyz[~changed])
        np.testing.assert_allclose(back.xyz[7, 7], s.xyz[7, 7], atol=1e-3)


class Slits(unittest.TestCase):
    def test_slit_that_runs_off_the_edge(self):
        s = sheet(n=120)
        true = s.xyz.copy()
        s.xyz[:, 50:58] = -1
        s.xyz[:9] = -1                 # open background joined to the slit
        self.assertEqual([r["skip"] for _, r in plan(s)], ["edge"])
        out, changed, suspect, records = slits.solve(s)
        self.assertEqual(int(changed.sum()), 111*8)
        self.assertFalse(changed[:9].any())
        self.assertLess(np.abs(out.xyz-true)[changed].max(), 1.)
        self.assertEqual(records[0]["written"], 888)

    def test_a_real_step_is_not_a_slit(self):
        s = sheet(n=80)
        s.xyz[:, 40:48] = -1
        s.xyz[:, 48:, 0] += 40         # the two sides are too far apart
        self.assertEqual(slits.find(s), [])

    def test_command(self):
        with tempfile.TemporaryDirectory() as t, redirect_stdout(io.StringIO()) as text:
            s = sheet(n=80)
            s.xyz[:, 40:48] = -1
            surface.write(Path(t)/"in", s)
            self.assertEqual(main([str(Path(t)/"in"), str(Path(t)/"out"), "--slits"]), 0)
            self.assertTrue(surface.read(Path(t)/"out").valid.all())
            self.assertIn("filled 640 points in 1 slits", text.getvalue())


class Command(unittest.TestCase):
    def test_standard_mode_reports_every_gap(self):
        with tempfile.TemporaryDirectory() as t, redirect_stdout(io.StringIO()) as text:
            s = sheet()
            s.xyz[22:38, 20:36] = -1
            s.xyz[:3, :3] = -1
            surface.write(Path(t)/"in", s)
            np.save(Path(t)/"ct.npy", scan())
            self.assertEqual(main([str(Path(t)/"in"), str(Path(t)/"out"), "--volume", str(Path(t)/"ct.npy")]), 0)
            report = json.loads((Path(t)/"out"/"repair.json").read_text())
            self.assertEqual(report["mode"], "standard")
            self.assertIn("1 holes completely, 0 in part, 1 left open", text.getvalue())
            self.assertIn("open to the edge of the segment", text.getvalue())


if __name__ == "__main__":
    unittest.main()
