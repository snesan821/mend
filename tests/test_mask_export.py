"""Test export across the older exact-mask and current missing-point conventions."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import tifffile

from interop.mask import export
from recto.__main__ import main
from recto.surface import read, write
from tests.test_application import plane, volume


class MaskTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.proposal = self.root/"proposal"
        self.target = self.root/"export"

    def prepare(self,zero=False):
        damaged = plane()
        damaged.enabled[0,2] = False
        if zero:
            damaged.xyz[0,0,2] = 0
        src = self.root/"source"
        write(src,damaged)
        path = self.root/"ct.npy"
        np.save(path,volume())
        with redirect_stdout(io.StringIO()):
            main([str(src),str(self.proposal),"--strict","--at","6","5","--volume",str(path)])

    def test_validity_and_immutable_coordinates(self):
        self.prepare()
        before = read(self.proposal)
        self.assertEqual(export(self.proposal,self.target),12)
        after = read(self.target)
        self.assertEqual(before.xyz.tobytes(),after.xyz.tobytes())
        self.assertEqual(before.identity(),read(self.proposal).identity())
        np.testing.assert_array_equal(before.valid,after.valid)
        np.testing.assert_array_equal(after.enabled,after.valid)
        self.assertFalse(after.enabled[0,2])
        self.assertFalse(after.enabled[11,19])
        self.assertTrue(after.enabled[6,5])
        for key in ("repair","suspect"):
            name = key+".tif"
            self.assertEqual((self.target/name).read_bytes(),(self.proposal/name).read_bytes())
        report=json.loads((self.target/"repair.json").read_text())
        self.assertEqual(report["output_uuid"],after.uuid)
        self.assertEqual(report["portable_export"]["source"],before.identity())
        self.assertNotEqual(before.uuid,after.uuid)
        with self.assertRaises(ValueError):
            export(self.target,self.root/"extra")
        with self.assertRaises(ValueError):
            export(self.proposal,self.target)
        with self.assertRaises(ValueError):
            export(self.proposal,self.proposal/"subfolder")

    def test_reject_invalid_zero(self):
        self.prepare(zero=True)
        with self.assertRaisesRegex(ValueError,"Z=0"):
            export(self.proposal,self.target)
        self.assertFalse(self.target.exists())

    def test_modified_overlay(self):
        self.prepare()
        name = self.proposal/"repair.tif"
        a = tifffile.imread(name)
        a[4,4] = 255
        tifffile.imwrite(name,a)
        with self.assertRaisesRegex(ValueError,"Modified repair"):
            export(self.proposal,self.target)
        self.assertFalse(self.target.exists())

    def test_changed_mask_on_unresolved(self):
        self.prepare()
        name = self.proposal/"mask.tif"
        a = tifffile.imread(name)
        a[11,19] = 0
        tifffile.imwrite(name,a)
        with self.assertRaisesRegex(ValueError,"metadata"):
            export(self.proposal,self.target)
        self.assertFalse(self.target.exists())
