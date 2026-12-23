"""Switched-off points, large boxes, counts that add up, and one clear line for broken input."""
from contextlib import redirect_stderr, redirect_stdout
import io
import itertools
import json
from pathlib import Path
import shutil
import tempfile
import tracemalloc
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from interop.mask import export
from mend.__main__ import main
from mend.access import Scan
from mend.fill import fill, fill_slits
from recto import surface
from recto.geometry import sample
from recto.long_repair import band_repair
from recto.repair import plan
from recto.surface import Surface
from recto.volume import Volume
from tests.test_fill import Memory, scan, sheet


def run(*args):
    """Exit code and everything printed. An exception other than SystemExit fails the test."""
    text = io.StringIO()
    with redirect_stdout(text), redirect_stderr(text):
        try:
            code = main([str(a) for a in args])
        except SystemExit as stop:
            code = stop.code
    return code, text.getvalue()


def contents(folder):
    return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


class Folder(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.src = self.root/"in"
        self.ct = self.root/"ct.npy"


class SwitchedOff(Folder):
    """A 32 x 32 grid on a bright sheet with one 6 x 6 hole, switched off in every way."""
    def write(self, black, marked):
        i, j = np.indices((32, 32), dtype=float)
        p = np.stack((32+4*j, 32+4*i, np.full((32, 32), 64.)), -1).astype("f4")
        p[10:16, 10:16] = -1
        surface.write(self.src, Surface(p, np.ones((32, 32), bool), [.25, .25]))
        mask, marks = np.full((32, 32), 255, np.uint8), np.zeros((32, 32), np.uint8)
        if black:
            mask[10:16, 10:16] = 0
        if marked:
            marks[10:16, 10:16] = 255
        tifffile.imwrite(self.src/"mask.tif", mask)
        tifffile.imwrite(self.src/"growth_exclusions.tif", marks)
        z = np.arange(128)[:, None, None]
        np.save(self.ct, np.broadcast_to(30+150*np.exp(-.5*((z-64)/2.2)**2), (128, 192, 192)).astype("u1"))

    def written(self, *options):
        out = self.root/f"out{len(list(self.root.iterdir()))}"
        code, text = run(self.src, out, *options)
        self.assertEqual(code, 0, text)
        self.assertEqual(surface.read(self.src).valid.sum(), 32*32-36)
        return int(np.count_nonzero(tifffile.imread(out/"repair.tif"))), out

    def test_alone_and_together_in_every_mode(self):
        modes = (["--volume", self.ct], ["--volume", self.ct, "--strict", "--include-flagged"], ["--slits"])
        for black, marked in itertools.product((False, True), repeat=2):
            shutil.rmtree(self.src, ignore_errors=True)
            self.write(black, marked)
            for options in modes:
                with self.subTest(black=black, marked=marked, options=options[-1]):
                    self.assertEqual(self.written(*options)[0], 0 if black or marked else 36)

    def test_the_mask_can_be_overruled_but_the_marks_cannot(self):
        for black, marked, expected in ((True, False, 36), (True, True, 0), (False, True, 0)):
            shutil.rmtree(self.src, ignore_errors=True)
            self.write(black, marked)
            for options in (["--volume", self.ct], ["--slits"]):
                with self.subTest(marked=marked, options=options):
                    self.assertEqual(self.written(*options, "--allow-masked-gaps")[0], expected)

    def test_marks_survive_so_that_a_second_run_honors_them(self):
        self.write(False, True)
        _, out = self.written("--volume", self.ct)
        np.testing.assert_array_equal(tifffile.imread(out/"growth_exclusions.tif"),
                                      tifffile.imread(self.src/"growth_exclusions.tif"))

    def test_the_reason_is_printed(self):
        self.write(False, True)
        self.assertIn("switched off in growth_exclusions.tif", run(self.src, self.root/"o", "--volume", self.ct)[1])

    def test_unreadable_marks_stop_the_run(self):
        self.write(False, True)
        (self.src/"growth_exclusions.tif").write_bytes(b"II")
        code, text = run(self.src, self.root/"o", "--volume", self.ct)
        self.assertEqual((code, text.count("\n")), (2, 1), text)
        self.assertFalse((self.root/"o").exists())

    def test_one_switched_off_cell_keeps_the_whole_hole_open_in_slits_too(self):
        def grid():
            s = sheet(n=80)
            s.xyz[5:75, 40:48] = -1     # the hole with the cell
            s.xyz[20:26, 50:53] = -1    # fewer than four points away
            s.xyz[:, 10:14] = -1        # another stripe
            return s
        near = np.zeros((80, 80), bool)
        near[5:75, 40:48] = near[20:26, 50:53] = True
        for cell in ((30, 44), (5, 40), (74, 47), (22, 51)):
            with self.subTest(cell=cell):
                s = grid()
                s.enabled[cell] = False
                _, changed, _, _ = fill_slits(s)
                self.assertEqual((int(changed[near].sum()), int(changed.sum())), (0, 80*4))
                self.assertTrue(fill_slits(s, allow_masked=True)[1][near].all())
                s = grid()
                s = Surface(s.xyz, s.enabled, s.scale_xy, s.uuid, np.zeros((80, 80), bool))
                s.excluded[cell] = True
                self.assertFalse(fill_slits(s, allow_masked=True)[1][near].any())

    def test_every_mode_prints_what_helps(self):
        modes = (["--volume", self.ct], ["--volume", self.ct, "--strict"], ["--slits"])
        for black, line in ((True, "1 hole: switched off in mask.tif (--allow-masked-gaps fills these)"),
                            (False, "1 hole: switched off in growth_exclusions.tif")):
            shutil.rmtree(self.src, ignore_errors=True)
            self.write(black, not black)
            for k, options in enumerate(modes):
                with self.subTest(black=black, options=options[-1]):
                    code, text = run(self.src, self.root/f"o{black}{k}", *options)
                    self.assertEqual(code, 0, text)
                    self.assertIn(line, text)
                    self.assertEqual("--allow-masked-gaps" in text, black)

    def refused(self, name):
        for options in (["--plan"], [self.root/"o", "--volume", self.ct], [self.root/"o", "--volume", self.ct, "--strict"],
                        [self.root/"o", "--slits"]):
            with self.subTest(name=name, options=options[-1]):
                code, text = run(self.src, *options)
                self.assertEqual((code, text.count("\n")), (2, 1), text)
                self.assertIn(name, text)
                self.assertFalse((self.root/"o").exists())

    def test_broken_links_are_refused(self):
        for name in ("mask.tif", "growth_exclusions.tif", ".vc-save-rollback"):
            shutil.rmtree(self.src, ignore_errors=True)
            self.write(False, False)
            (self.src/name).unlink(missing_ok=True)
            (self.src/name).symlink_to("nowhere")
            self.refused(name)

    def test_entries_that_cannot_be_read_are_refused(self):
        for name in ("mask.tif", "growth_exclusions.tif"):
            shutil.rmtree(self.src, ignore_errors=True)
            self.write(False, False)
            (self.src/name).chmod(0)
            try:
                (self.src/name).read_bytes()
            except PermissionError:
                self.refused(name)
            (self.src/name).unlink()
            (self.src/name).mkdir()
            self.refused(name)
        shutil.rmtree(self.src)
        self.write(False, False)
        (self.src/".vc-save-rollback").write_text("")
        self.refused(".vc-save-rollback")


class RoundHoles(Folder):
    def test_slits_on_holes_about_as_wide_as_the_limit(self):
        """Rows and columns each cover a part of such a hole. No written point may come from a missing one."""
        i, j = np.indices((60, 60))
        for radius in (5, 6, 7, 8):
            s = sheet()
            true = s.xyz.copy()
            s.xyz[(i-30)**2+(j-30)**2 <= radius**2] = -1
            s.xyz[(i-6)**2+(j-30)**2 <= radius**2] = -1
            shutil.rmtree(self.src, ignore_errors=True)
            surface.write(self.src, s)
            with self.subTest(radius=radius):
                code, text = run(self.src, self.root/f"o{radius}", "--slits")
                self.assertEqual(code, 0, text)
                out = surface.read(self.root/f"o{radius}")
                written = tifffile.imread(self.root/f"o{radius}"/"repair.tif") > 0
                self.assertGreater(written.sum(), 0)
                self.assertLess(np.abs(out.xyz-true)[written].max(), 3)


class LargeBoxes(Folder):
    def tilted(self):
        """A flat grid tilted through space. Its box holds 403,583,419 voxels, nearly all far from it."""
        i, j = np.indices((100, 100), dtype=float)
        p = np.stack((256+8*j, 256+8*i, 256+4*(i+j)), -1).astype("f4")
        p[10:90, 10:90] = -1
        return Surface(p, np.ones((100, 100), bool), [.112, .112])

    def test_area_schedule_handles_a_large_box(self):
        surface.write(self.src, self.tilted())
        with patch.object(Scan, "_connect", side_effect=AssertionError("network")):
            code, text = run(self.src, self.root/"out", "--strict", "--scan", "PHerc0800",
                             "--prioritize-area", "--max-read-mib", "1")
        self.assertEqual(code, 0, text)
        report = json.loads((self.root/"out"/"repair.json").read_text())
        self.assertEqual([r["skip"] for r in report["decisions"]], ["Skipped by area schedule"])
        self.assertEqual(report["charged_bytes"], 0)

    def test_area_schedule_plans_what_is_read(self):
        surface.write(self.src, self.tilted())
        (_, row), = plan(surface.read(self.src))
        self.assertLess(row["initial_remote_bytes"], row["crop_bytes"])
        with patch.object(Scan, "_connect"), patch("recto.volume.chunks") as chunks:
            chunks.side_effect = lambda client, url, lo, hi: (np.zeros((hi-lo)[::-1], np.uint8), {})
            code, text = run(self.src, self.root/"out", "--strict", "--scan", "PHerc0800",
                             "--prioritize-area", "--max-read-mib", "2000")
        self.assertEqual(code, 0, text)
        report = json.loads((self.root/"out"/"repair.json").read_text())
        self.assertEqual(report["charged_bytes"], row["initial_remote_bytes"])
        self.assertEqual(report["charged_bytes"], report["schedule"]["planned_bytes"])

    def test_blocks_sample_like_the_dense_box(self):
        ct = np.random.default_rng(3).integers(0, 255, (300, 280, 260), dtype=np.uint8)
        lo, hi = np.array([5, 7, 9]), np.array([255, 270, 290])
        corners = np.stack(np.meshgrid(*[np.arange(5, 290, 20.)]*3), -1).reshape(-1, 3)
        part, _ = Memory(ct).read_near(lo, hi, corners)
        dense = ct[9:290, 7:270, 5:255]
        p = np.random.default_rng(4).uniform(-3, 285, (4000, 3))
        np.testing.assert_allclose(sample(part, p), sample(dense, p), rtol=0, atol=2e-5)

    def test_memory_is_capped_before_anything_is_read(self):
        class Never(Memory):
            def read(self, lo, hi):
                raise AssertionError("read")
        ct = np.lib.stride_tricks.as_strided(np.zeros(1, np.uint8), (40000,)*3, (0, 0, 0), writeable=False)
        points = np.stack(np.meshgrid(*[np.arange(64., 64+128*11, 128)]*3), -1).reshape(-1, 3)
        with self.assertRaisesRegex(ValueError, "oversize-volume"):
            Never(ct, 10**6).read_near(np.zeros(3, int), np.full(3, 40000), points)


    def test_the_limit_leaves_room_for_the_block_being_read(self):
        """Jumping points make this surface need exactly 1024 blocks of 2 MiB, which alone fill the 2 GiB."""
        i, j = np.indices((60, 60))
        flat = np.stack((500+20*j, 500+20*i, np.full((60, 60), 5000)), -1).astype("f4")
        p = flat.copy()
        for k in range(383):
            p[(k*37) % 60, (k*53+k//60) % 60] = [100+(k*a) % 9000 for a in (7919, 6101, 4801)]
        rim = (i < 8) | (j < 8) | (i > 51) | (j > 51)
        p[rim] = flat[rim]
        p[28:34, 28:34] = -1
        p[(i == j) & (i >= 10) & (i < 49)] = -1
        (_, row), = plan(Surface(p, np.ones((60, 60), bool), [.05, .05]))
        self.assertEqual(row["skip"], "oversize-volume")


class Bands(unittest.TestCase):
    """Large rectangular holes. The 2 GiB cover the dense box and all tiles held next to it."""
    def tilted(self, n):
        i, j = np.indices((n, n), dtype=float)
        p = np.stack((400+5.2*j, 400+5.2*i, 400+3.9*(i+j)), -1).astype("f4")
        p[4:-4, 4:-4] = -1
        return Surface(p, np.ones((n, n), bool), [1/6.5]*2)

    def band(self, n):
        (gap, row), = plan(self.tilted(n))
        self.assertEqual((row["mode"], row["skip"]), ("band", ""))
        ct = np.lib.stride_tricks.as_strided(np.zeros(1, np.uint8), (4000,)*3, (0, 0, 0), writeable=False)
        s = self.tilted(n)
        return s.xyz[gap.region], Memory(ct, 10**5), np.array(row["lo_xyz"]), np.array(row["hi_xyz"]), gap.band

    def test_combined_peak_on_a_tilted_176_grid(self):
        """The box alone takes 2,044,145,664 bytes and its tiles 385,323,008. This test needs 2 GB of memory."""
        class Read(Exception):
            pass
        peak = []

        def stop(damaged, ct, lo):
            peak.append((tracemalloc.get_traced_memory()[1], ct.nbytes))
            raise Read
        args = self.band(176)
        with patch("recto.long_repair.initialize", stop):
            tracemalloc.start()
            try:
                with self.assertRaises(Read):
                    band_repair(*args, {})
            finally:
                tracemalloc.stop()
        (most, dense), = peak
        self.assertEqual(dense, 2044145664)
        self.assertLess(most, 2**31)

    def test_further_tiles_count_next_to_the_box(self):
        p, volume, lo, hi, mask = self.band(112)
        dense = int(np.prod(hi-lo))
        field = SimpleNamespace(base=p-lo, missing=p[..., 0] < 0, raw=np.zeros(1, "f4"), log=[dict(clipped=1)])
        far = [(None, None, np.array([[1000., 1000., 1000.]]))]
        with patch("recto.long_repair.initialize", return_value=field), patch("recto.long_repair.extensions", return_value=far), \
                patch("recto.volume.MAX_SCAN", dense+4*128**3+100):
            with self.assertRaisesRegex(ValueError, "oversize-volume"):
                band_repair(p, volume, lo, hi, mask, {})

    def test_tiles_read_in_place_are_the_same(self):
        ct = np.random.default_rng(5).integers(0, 255, (300, 280, 260), dtype=np.uint8)
        first, shape = np.array([2, 1, 3]), (12, 14, 11)
        mask = np.random.default_rng(6).random(shape) < .4
        keys = np.argwhere(mask)+first
        tiles, record = Memory(ct).read_tiles(keys)
        expected = np.zeros([16*n for n in shape], np.uint8)
        for (z, y, x), tile in zip((keys-first)*16, tiles):
            expected[z:z+16, y:y+16, x:x+16] = tile
        box = np.zeros_like(expected)
        self.assertEqual(Memory(ct).read_tiles(keys, into=box, first=first)[1], record)
        np.testing.assert_array_equal(box, expected)


class Counts(Folder):
    def test_missing_is_filled_plus_left_open(self):
        s = sheet()
        s.xyz[22:38, 20:36] = -1
        s.xyz[:3, :3] = -1
        _, _, _, report = fill(s, Memory(scan()))
        for row in report["decisions"]:
            self.assertEqual(row["missing"], row["written"]+row["left_open"])
        self.assertEqual(report["missing"], report["written"]+report["left_open"])
        self.assertEqual([r["left_open"] for r in report["decisions"]], [9, 0])

    def test_slits_too(self):
        s = sheet(n=80)
        s.xyz[:, 40:48] = -1
        _, _, _, report = fill_slits(s)
        self.assertEqual((report["missing"], report["written"], report["left_open"]), (640, 640, 0))


class BrokenInput(Folder):
    def prepare(self):
        shutil.rmtree(self.src, ignore_errors=True)
        s = sheet(n=30)
        s.xyz[10:15, 10:15] = -1
        surface.write(self.src, s)

    def one_line(self, *args):
        before = contents(self.src) if self.src.is_dir() else None
        code, text = run(*args)
        self.assertEqual(code, 2, text)
        self.assertEqual(text.count("\n"), 1, text)
        self.assertTrue(text.startswith("Mend: "), text)
        self.assertGreater(len(text), 25)
        if before is not None:
            self.assertEqual(contents(self.src), before)
        return text

    def test_metadata(self):
        for bad in ("null", "[]", "3", "", "{", "{}", '{"scale": null}', '{"scale": {"x": 1}}', '{"scale": [0, 1]}', "\udcff"):
            self.prepare()
            (self.src/"meta.json").write_text(bad, errors="surrogateescape")
            with self.subTest(bad):
                self.one_line(self.src, "--plan")

    def test_planes(self):
        for name, data in (("y.tif", b"II"), ("x.tif", b""), ("z.tif", b"II*\0\xff\xff\xff\xff"), ("mask.tif", b"MM\0")):
            self.prepare()
            (self.src/name).write_bytes(data)
            with self.subTest(name):
                self.assertIn(name, self.one_line(self.src, "--plan"))
        self.prepare()
        whole = (self.src/"y.tif").read_bytes()
        for size in range(3, len(whole), 211):
            (self.src/"y.tif").write_bytes(whole[:size])
            self.one_line(self.src, "--plan")
        (self.src/"y.tif").unlink()
        self.assertIn("y.tif is missing", self.one_line(self.src, "--plan"))
        self.prepare()
        tifffile.imwrite(self.src/"y.tif", np.ones((4, 4), "f4"))
        self.assertIn("different sizes", self.one_line(self.src, "--plan"))

    def test_points_in_one_place(self):
        np.save(self.ct, scan())
        for keep in (None, 1):
            s = sheet(n=30)
            s.xyz[:] = (100, 100, 100) if keep is None else -1
            s.xyz[3, 3] = 100
            s.xyz[10:15, 10:15] = -1
            shutil.rmtree(self.src, ignore_errors=True)
            surface.write(self.src, s)
            for args in (["--plan"], ["--plan", "--strict"], [self.root/"o", "--slits"], [self.root/"o", "--volume", self.ct],
                         [self.root/"o", "--volume", self.ct, "--strict"]):
                with self.subTest(keep=keep, args=args[-1]):
                    self.one_line(self.src, *args)

    def test_scans(self):
        self.prepare()
        (self.root/"bad.npy").write_bytes(b"\x93NUMPY")
        (self.root/"group.zarr").mkdir()
        np.save(self.root/"float.npy", np.zeros((4, 4, 4)))
        for name in ("none.zarr/0", "bad.npy", "group.zarr", "float.npy"):
            with self.subTest(name):
                self.one_line(self.src, self.root/"o", "--volume", self.root/name)

    def test_a_damaged_chunk(self):
        import zarr
        self.prepare()
        zarr.create_array(str(self.root/"ct.zarr"), data=scan(), chunks=(64, 64, 64), zarr_format=2)
        for p in (self.root/"ct.zarr").iterdir():
            if not p.name.startswith("."):
                p.write_bytes(b"\1\2\3")
        self.one_line(self.src, self.root/"o", "--volume", self.root/"ct.zarr")

    def test_an_unfinished_save_is_refused_and_untouched(self):
        self.prepare()
        (self.src/".vc-save-rollback").mkdir()
        (self.src/".vc-save-rollback"/".ready").write_text("ready\n")
        self.assertIn("did not finish saving", self.one_line(self.src, "--plan"))


class OlderReaders(Folder):
    def test_export_works_after_slits(self):
        s = sheet(n=80)
        s.xyz[:, 40:48] = -1
        s.xyz[0, 0] = -1
        surface.write(self.src, s)
        self.assertEqual(run(self.src, self.root/"filled", "--slits")[0], 0)
        self.assertEqual(export(self.root/"filled", self.root/"portable"), 1)
        self.assertEqual(int((~surface.read(self.root/"portable").enabled).sum()), 1)


class Plan(Folder):
    def test_plan_lists_the_holes_the_fill_reports(self):
        s = sheet()
        s.xyz[25:35, 25:35] = -1
        s.xyz[24, 28] = s.xyz[24, 26]
        surface.write(self.src, s)
        np.save(self.ct, scan())
        planned = [json.loads(line) for line in run(self.src, "--plan")[1].splitlines()]
        run(self.src, self.root/"out", "--volume", self.ct)
        done = json.loads((self.root/"out"/"repair.json").read_text())["decisions"]
        self.assertEqual([(r["component"], r["missing"]) for r in planned], [(r["component"], r["missing"]) for r in done])


if __name__ == "__main__":
    unittest.main()
