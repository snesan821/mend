import base64
from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

import imagecodecs
import numpy as np

from examples.smoke import demo
from mend import example, sections
from mend.__main__ import main


class SectionChecks(unittest.TestCase):
    def test_intersection_and_priority(self):
        y,x=np.mgrid[:2,:2]
        xyz=np.stack([x,y,x+2],axis=-1)
        labels=np.array([[0,1],[2,0]])
        p,tag=sections.segments(xyz,labels,2,2.5)
        self.assertEqual(p.shape,(2,2,2))
        np.testing.assert_allclose(p[:,:,0],.5)
        np.testing.assert_allclose(np.sort(p[:,:,1].ravel()),[0.,.5,.5,1.])
        np.testing.assert_array_equal(tag,[1,2])
        self.assertEqual(len(sections.segments(xyz,labels,2,4.)[0]),0)

    def test_static_view_with_portrait_axis(self):
        y,x=np.mgrid[2:9,1:7]
        xyz=np.stack([x,y,20+x],axis=-1).astype(float)
        labels=np.zeros(x.shape,bool)
        labels[1:5,1:4]=True
        a=np.arange(58*13*9).reshape(58,13,9).astype("u1")
        body=sections.render((a,np.zeros(3,int)),xyz,labels,np.zeros_like(labels),(2,2))
        self.assertIn("Z →",body)
        self.assertNotIn("<script",body)
        tree=ET.fromstring(body)
        blobs=tree.findall(".//{http://www.w3.org/2000/svg}image")
        self.assertEqual(len(blobs),2)
        for b in blobs:
            href=b.attrib["{http://www.w3.org/1999/xlink}href"]
            self.assertTrue(href.startswith("data:image/png;base64,"))
            image=imagecodecs.png_decode(base64.b64decode(href.split(",")[1]))
            self.assertGreaterEqual(image.shape[1],image.shape[0])

    def test_optional_review_changes_no_grid_and_reads_no_more(self):
        with tempfile.TemporaryDirectory() as temp,redirect_stdout(io.StringIO()):
            folder=Path(temp)/"demo"
            demo(folder)
            dest=folder/"test"
            args=[str(folder/"gap"),str(dest),"--volume",str(folder/"ct.npy")]
            self.assertEqual(main([*args,"--strict","--at","12","19","--sections"]),0)
            prior=json.loads((folder/"proposal"/"repair.json").read_text())
            now=json.loads((dest/"repair.json").read_text())
            self.assertEqual(prior,now)
            ET.parse(dest/"review.svg")
            self.assertFalse((folder/"proposal"/"review.svg").exists())

    def test_comparison_uses_one_existing_ct_box(self):
        from recto.volume import Volume
        with tempfile.TemporaryDirectory() as tmp,redirect_stdout(io.StringIO()):
            root=Path(tmp)/"demo"
            demo(root)
            output=root/"two"
            reads=[]
            old=Volume.read
            def count(volume,lo,hi):
                reads.append(lo.tolist())
                return old(volume,lo,hi)
            with patch.object(Volume,"read",count):
                args=[str(root/"gap"),str(output),"--volume",str(root/"ct.npy"),
                      "--strict","--at","12","19","--sections","--compare"]
                self.assertEqual(main(args),0)
            self.assertEqual(len(reads),1)
            self.assertEqual(json.loads((output/"repair.json").read_text()),
                             json.loads((root/"proposal"/"repair.json").read_text()))
            data=json.loads((output/"comparison.json").read_text())
            self.assertGreater(data["count"],0)
            self.assertGreaterEqual(data["maximum"],data["mean"])
            self.assertIn("Biharmonic interpolation",(output/"review.svg").read_text())
            tree=ET.parse(output/"review.svg")
            ns="{http://www.w3.org/2000/svg}"
            self.assertEqual(len(tree.findall(".//"+ns+"image")),2)
            self.assertEqual(len(tree.findall(".//"+ns+"use")),6)

    def test_comparison_has_no_proposal_input_to_fit(self):
        from tests.test_application import plane
        src=plane().xyz
        missing=src[...,0]<0
        origin=np.array([10,11,13])
        out=src.copy()
        out[missing]=51
        first,_=sections.baseline(src,missing,out,origin)
        out[missing]+=30
        second,_=sections.baseline(src,missing,out,origin)
        np.testing.assert_array_equal(first,second)
        np.testing.assert_allclose(first[...,2],51,atol=1e-6)
        out[0,0]=10
        with self.assertRaises(ValueError):
            sections.baseline(src,missing,out,origin)

    def test_comparison_requires_sections(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as e:
            main(["s","t","--volume","v","--at","12","19","--compare"])
        self.assertEqual(e.exception.code,2)

    def test_requires_one_local_selection(self):
        with redirect_stderr(io.StringIO()):
            for args in (["--plan"],["t","--volume","v"],["t","--volume","v","--at","1","2","--at","3","4"]):
                with self.assertRaises(SystemExit) as e:
                    main(["s",*args,"--sections"])
                self.assertEqual(e.exception.code,2)

    def test_existing_directory_stops_before_fetch(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(example,"geometry") as read:
            with self.assertRaises(FileExistsError):
                example.prepare(Path(tmp),natural=True)
            read.assert_not_called()

    def test_source_mismatch_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            (path/"meta.json").write_text("{}")
            for natural in (True,False):
                with self.assertRaises(OSError):
                    example.prepare(path/"dest",path,natural=natural)
                self.assertFalse((path/"dest").exists())

    def test_budget_capture_and_bar(self):
        class Grid:
            def read(self,lo,hi):
                return np.zeros((4,4,4),dtype="u1"),{}
        seen=sections.Capture(Grid())
        a,_=seen.read([0]*3,[4]*3)
        self.assertIs(a,seen.box[0])
        with self.assertRaises(ValueError):
            seen.read([0]*3,[4]*3)
        self.assertEqual(sections.scale(360,10.),(100.,"1 mm"))
        self.assertEqual(sections.scale(100,None),(33,"33 voxels"))
