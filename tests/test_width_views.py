"""Exercise the optional figure path on synthetic, controlled surfaces."""
import base64
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

import imagecodecs
import numpy as np

from examples import reproduce as demo, width_views as views
from .test_reproduce import plane, record


def scene():
    y, x = np.mgrid[:12, :12]
    original = np.stack((x+5, y+5, x+4), axis=-1).astype("f4")
    mask = (x >= 4) & (x < 8) & (y >= 4) & (y < 8)
    z, y, x = np.ogrid[:20, :22, :25]
    volume = np.asarray(8*z+x+y, dtype="u1")
    smooth = original.copy()
    smooth[mask, 2] += 1
    reply = (("Mend", original.copy(), "refused"), ("biharmonic", smooth, ""))
    stats = [dict(scan="synthetic", study=4, part=1, row=40, method=method,
                  **demo.metrics(original, data, mask)) for method, data, _ in reply]
    return volume, np.zeros(3, int), original, mask, reply, stats, 8.


def tiles(body):
    document = ET.fromstring(body)
    images = []
    for tag in document.findall(".//{*}image"):
        data = tag.attrib["{http://www.w3.org/1999/xlink}href"]
        head, payload = data.split(",")
        if head != "data:image/png;base64":
            raise ValueError("Expected a local PNG")
        images.append(imagecodecs.png_decode(base64.b64decode(payload, validate=True)))
    return images


class WidthViews(unittest.TestCase):
    def test_paired_scale_images_and_labels(self):
        values = scene()
        svg = views.render(*values)
        self.assertEqual(svg, views.render(*values))
        self.assertIn("REFUSED", svg)
        self.assertIn("Mean normal error 0.707", svg)
        self.assertIn("16 vertices used as a reference", svg)
        self.assertNotIn("<script", svg)
        ref, raw, smooth, raw1, mend, raw2 = tiles(svg)
        self.assertTrue(np.array_equal(ref, mend))
        self.assertFalse(np.array_equal(smooth, mend))
        self.assertTrue(np.array_equal(raw, raw1) and np.array_equal(raw, raw2))
        self.assertIn("z 10", svg)
        self.assertEqual(raw.shape, (22, 25))
        self.assertIn('clip-path="url(#panel1)"', svg)

    def test_truncation_and_fallback(self):
        volume, origin, ref, *_ = scene()
        plane_image, corner, z, window = views.crop(np.full_like(volume, 61), origin, ref)
        self.assertEqual((tuple(corner), z, window), ((0, 0), 10, (0, 255)))
        self.assertTrue(np.all(plane_image == 61))
        with self.assertRaisesRegex(ValueError, "outside"):
            views.crop(volume[:8], origin, ref)

    def test_changed_reference_rejected(self):
        values = scene()
        values[2][0, 0, 0] += 4
        with self.assertRaisesRegex(ValueError, "Reference differs"):
            views.render(*values)

    def test_missing_support_mark(self):
        values = scene()
        values[4][0][1][values[3], 2] = 40
        proposal = tiles(views.render(*values))[4]
        self.assertTrue(np.any(np.all(proposal == [24, 68, 83], axis=-1)))

    def test_marked_bounds(self):
        hole = np.pad(np.ones((2, 2), bool), 1)
        art = views.brackets(hole, (4, 4), 2, 3, 40, 40)
        self.assertIn("M12.000 27.000v-14h14", art)
        hole[1, 1] = False
        with self.assertRaisesRegex(ValueError, "rectangle"):
            views.brackets(hole, (12, 12), 0, 0, 9, 14)

    def test_groups(self):
        rows = [dict(scan=group, normal=score) for group, score in
                [("PHerc0175A", 3), ("PHerc0175B", 1), ("PHerc0125", 6)]]
        self.assertEqual(demo.scroll_average(rows), (2, 4.0))

    def test_request_needs_new_folder_and_width(self):
        with (tempfile.TemporaryDirectory() as name, patch.object(demo, "records") as opened,
              redirect_stdout(StringIO()), redirect_stderr(StringIO())):
            args = ["--figures", name]
            atlas = ["--atlas", name, "--part", "0", "--fetch"]
            for cmd in [args, args+atlas, args+atlas+["--study", "width"]]:
                with self.assertRaises(SystemExit) as error:
                    demo.main(cmd)
                self.assertEqual(error.exception.code, 1)
            opened.assert_not_called()

    def test_end_to_end_from_single_read(self):
        row = record()
        jobs = list(demo.windows(plane(200), "widths"))
        lo, hi = jobs[-1][-2:]
        count = int(np.prod([len(r) for r in demo.chunk_ranges(lo, hi)]))
        entry = (0, 1, "PHerc0125", "widths", count, "unused")
        whole = np.zeros(tuple((hi-lo)[::-1]), dtype="u1")
        forecasts = [(("Mend", ref, "review"), ("biharmonic", ref, "")) for _, ref, *_ in jobs]
        with (tempfile.TemporaryDirectory() as d, patch.object(demo, "obtain", return_value=whole) as get,
              patch.object(demo, "forecasts", side_effect=forecasts)):
            directory = Path(d)
            rows = list(demo.evaluate(entry, row, figures=directory))
            files = sorted(directory.glob("*.svg"))
            self.assertEqual(len(rows), 6)
            self.assertEqual([f.name for f in files], [f"PHerc0125-w{i:03d}.svg" for i in (20, 40, 80)])
            self.assertTrue(all("REVIEW" in f.read_text() for f in files))
            self.assertEqual(get.call_count, 1)
