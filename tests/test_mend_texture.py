"""Matched support, coordinates, contrast and static output for the comparison."""
import base64
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

import imagecodecs
import numpy as np

from mend import texture
from mend.__main__ import main
from recto.volume import Volume
from examples.smoke import demo


class TextureTests(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[:11, :13].astype("f4")
        self.origin = np.array([110, 132, 157])
        self.xyz = (np.stack((3*x+2, 4*y+3, y*0+5), -1)+self.origin).astype("f4")
        self.m = np.zeros(y.shape, bool)
        self.m[4:7, 5:8] = True
        self.second = self.xyz.copy()
        self.second[self.m, 2] += 1
        z, y, x = np.mgrid[:12, :48, :44]
        self.ct = (2*x+y+4*z).astype("u1")
        self.box = self.ct, self.origin

    def test_affine_sampling_and_steps(self):
        axes, sizes = texture.chart(self.xyz, self.m)
        np.testing.assert_allclose(sizes, [4., 3.])
        gray, ok = texture.sample(self.xyz, self.ct, self.origin, axes)
        y, x = np.mgrid[:41, :37]
        np.testing.assert_allclose(gray, 2*x+y+27, atol=.0001)
        self.assertTrue(ok.all())
        self.assertEqual(gray.shape, (41, 37))

    def test_normal_orientation(self):
        axes, _ = texture.chart(self.xyz, self.m)
        gray, ok = texture.sample(self.second, self.ct, self.origin, axes)
        rev, good = texture.sample(self.second[:, ::-1], self.ct, self.origin, axes)
        np.testing.assert_allclose(rev[:, ::-1], gray, atol=.0001)
        np.testing.assert_array_equal(good[:, ::-1], ok)

    def test_blank_neighbor_normal_support(self):
        images, stats = texture.compare(self.box, self.xyz, self.second, self.m)
        (gray, support), (_, a), (other, b) = images
        self.assertTrue(a.all() and b.all())
        self.assertTrue(support[4, 3])
        self.assertFalse(support[4*3, 3*6])
        self.assertFalse(support[4*5, 3*6])
        np.testing.assert_array_equal(gray[support], other[support])
        self.assertEqual(stats["visible_pixels"], support.sum())
        self.assertTrue(stats["visible_pixels"] < stats["common_pixels"])
        self.assertGreater(abs(gray[4*5, 3*6]-other[4*5, 3*6]), 3.99)

    def test_out_of_crop_and_missing_tile(self):
        axes, _ = texture.chart(self.xyz, self.m)
        valid = np.ones_like(self.ct, bool)
        valid[6, 3, 2] = False
        s, support = texture.sample(self.xyz, self.ct, self.origin, axes, valid)
        self.assertFalse(support[0, 0])
        self.assertEqual(s[0, 0], 0)
        self.assertTrue(support[1, 1])
        _, ok = texture.sample(self.xyz, self.ct[:6], self.origin, axes)
        self.assertFalse(ok.any())

    def test_interpolation_requires_every_corner(self):
        axes, _ = texture.chart(self.xyz, self.m)
        valid = np.ones_like(self.ct, bool)
        valid[5, 4, 3] = False
        _, ok = texture.sample(self.xyz+.25, self.ct, self.origin, axes, valid)
        self.assertFalse(ok[0, 0])
        self.assertTrue(ok[2, 2])

    def test_static_images_and_shared_window(self):
        imgs, stats = texture.compare(self.box, self.xyz, self.second, self.m)
        def show():
            return texture.render(imgs, stats, 8., dict(scan="<chart> & scan"))
        xml = show()
        self.assertEqual(show(), xml)
        self.assertNotIn("<chart>", xml)
        self.assertIn("Biharmonic interpolation", xml)
        self.assertIn("review.svg", xml)
        ns = "{http://www.w3.org/2000/svg}"
        elements = ET.fromstring(xml).findall(".//"+ns+"image")
        self.assertEqual(len(elements), 3)
        for node, (gray, ok) in zip(elements, imgs):
            link = node.attrib["{http://www.w3.org/1999/xlink}href"]
            self.assertTrue(link.startswith("data:image/png;base64,"))
            got = imagecodecs.png_decode(base64.b64decode(link.split(",")[1]))
            np.testing.assert_array_equal(got, texture.colors(gray, ok, stats["window"]))
        self.assertIn("Local volume", texture.render(imgs, stats))

    def test_invalid_support_and_anchors(self):
        b = self.second.copy()
        b[0, 0] += 1
        with self.assertRaisesRegex(ValueError, "same observed"):
            texture.compare(self.box, self.xyz, b, self.m)
        with self.assertRaisesRegex(ValueError, "visible CT"):
            texture.compare(self.box, self.xyz, self.second, self.m, np.zeros_like(self.ct, bool))
        with self.assertRaisesRegex(ValueError, "uint8"):
            texture.compare((self.ct.astype("f4"), self.origin), self.xyz, self.second, self.m)

    def test_bounded_chart(self):
        axes, _ = texture.chart(self.xyz*60, self.m)
        self.assertEqual(max(map(len, axes)), 1024)
        for axis, n in zip(axes, self.m.shape):
            self.assertEqual(axis[0], 0.)
            self.assertEqual(axis[-1], n-1)


class TextureCommand(unittest.TestCase):
    def test_flag_requires_both_views(self):
        for args in ([], ["--sections"], ["--compare"]):
            with self.subTest(args=args), self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                main(["src", "dst", "--volume", "ct.npy", "--at", "1", "2", "--texture", *args])

    def test_one_read_and_same_files(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)/"demo"
            demo(root)
            first, second = root/"raw", root/"extra"
            args = ["--strict", "--volume", str(root/"ct.npy"), "--at", "12", "19", "--sections", "--compare"]
            self.assertEqual(main([str(root/"gap"), str(first), *args]), 0)
            with patch.object(Volume, "read", autospec=True, side_effect=Volume.read) as read:
                self.assertEqual(main([str(root/"gap"), str(second), *args, "--texture"]), 0)
            self.assertEqual(read.call_count, 1)
            files = {p.name for p in first.iterdir()}
            self.assertEqual({p.name for p in second.iterdir()}, files | {"texture.svg", "texture.json"})
            for name in files:
                self.assertEqual((first/name).read_bytes(), (second/name).read_bytes(), name)
            measurement = json.loads((second/"texture.json").read_text())
            self.assertGreater(measurement["visible_pixels"], 0)
            self.assertGreater(measurement["changed_support"], 0)
            self.assertEqual(measurement["offsets_voxels"], [-1, 0, 1])
            ET.parse(second/"texture.svg")

    def test_no_half_output_for_bad_texture(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            root = Path(tmp)/"demo"
            demo(root)
            output = root/"partial"
            with patch.object(texture, "compare", side_effect=ValueError("No support")), self.assertRaises(SystemExit):
                main([str(root/"gap"), str(output), "--strict", "--volume", str(root/"ct.npy"),
                      "--at", "12", "19", "--sections", "--compare", "--texture"])
            self.assertFalse(output.exists())
