"""Small invented CT volumes exercise I/O, budgets, orientation and review behavior."""
from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from recto.__main__ import main
from recto.solver import estimate, Estimate
from recto.repair import plan, repair
from recto.surface import Surface, read, write
from recto.volume import Volume, catalog


def plane():
    i,j=np.indices((24,28))
    p=np.stack((40+j*2,40+i*2,np.full_like(i,51)),axis=-1).astype("f4")
    p[6:10,5:9]=-1
    p[11:15,19:22]=-1
    return Surface(p,np.ones_like(i,bool),[.5,.5],"test")


def volume():
    z=np.arange(112)[:,None,None]
    return np.broadcast_to((35+160*np.exp(-.5*((z-51)/2)**2)).astype(np.uint8),
                           (112,128,160)).copy()


class TestApplication(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.path=self.root/"ct.npy"
        self.ct=volume()
        np.save(self.path,self.ct)
        self.addCleanup(self.temp.cleanup)

    def test_cli(self):
        src=self.root/"surface"
        dest=self.root/"proposal"
        write(src,plane())
        with redirect_stdout(io.StringIO()) as stream:
            self.assertEqual(main([str(src),"--plan","--at","7","6"]),0)
            self.assertEqual(json.loads(stream.getvalue())["missing"],16)
            self.assertEqual(main([str(src),str(dest),"--strict","--volume",str(self.path),"--at","7","6"]),0)
        g=read(src)
        out=read(dest)
        self.assertTrue(out.enabled.all())
        np.testing.assert_array_equal(g.xyz[g.valid],out.xyz[g.valid])
        self.assertTrue((out.xyz[11:15,19:22]==-1).all())
        self.assertTrue(out.valid[6:10,5:9].all())
        self.assertEqual(np.count_nonzero(tifffile.imread(dest/"repair.tif")),16)
        self.assertEqual(np.count_nonzero(tifffile.imread(dest/"suspect.tif")),0)
        self.assertEqual(json.loads((dest/"repair.json").read_text())["written"],16)
        for path in (dest,src,src/"child"):
            with self.assertRaises(SystemExit),redirect_stderr(io.StringIO()):
                main([str(src),str(path),"--volume",str(self.path)])
        with self.assertRaises(FileExistsError):
            write(src,out)

    def test_protected(self):
        g=plane()
        g.enabled[6,5]=False
        g.enabled[10,19]=False
        self.assertEqual([row["skip"] for _,row in plan(g)],["protected-mask","protected-coordinates"])
        with Volume(self.path) as v:
            out,mask,_=repair(g,v,allow_masked=True,include_flagged=True)
        self.assertEqual(mask.sum(),16)
        self.assertTrue((out.xyz[10,19]==g.xyz[10,19]).all())
        self.assertFalse(out.enabled[10,19])
        with self.assertRaises(ValueError):
            list(plan(g,[(2,3)]))
        with self.assertRaises(ValueError):
            list(plan(g,[(99,8)]))

    def test_rejections(self):
        g=plane()
        g.xyz[0,0]=-1
        g.xyz[2,3]=-1
        g.xyz[9,11]=-1
        # The two gaps closer together than one rim are solved as one.
        rows=[row for _,row in plan(g)]
        self.assertEqual([row["skip"] for row in rows],["edge","narrow-rim","other-gap-in-rim",""])
        self.assertEqual(rows[2]["joined"],[3,4])
        g=plane()
        g.scale_xy=[.1,.1]
        self.assertEqual({row["skip"] for _,row in plan(g)},{"scale-mismatch"})
        invalid=plane().xyz
        invalid[7,6,2]=0
        with self.assertRaises(ValueError):
            Surface(invalid,np.ones_like(g.valid),[1.,1.])
        with self.assertRaises(ValueError):
            estimate(invalid,self.ct,[0,0,0])

    def test_mask_block(self):
        g=plane()
        dest=self.root/"in"
        write(dest,g)
        mask=np.ones((48,84),np.uint8)
        mask[5,8]=0
        tifffile.imwrite(dest/"mask.tif",mask)
        out=read(dest)
        self.assertFalse(out.enabled[2,2])
        self.assertEqual((~out.enabled).sum(),1)
        tifffile.imwrite(dest/"mask.tif",mask[:-1])
        with self.assertRaises(ValueError):
            read(dest)

    def test_guard(self):
        g=plane()
        np.save(self.path,np.zeros_like(self.ct))
        with Volume(self.path) as v:
            out,m,log=repair(g,v)
            self.assertEqual(m.sum(),0)
            self.assertTrue(all("low-contrast" in x["flags"] for x in log["decisions"]))
            _,changed,_=repair(g,v,include_flagged=True)
            self.assertEqual(changed.sum(),28)
            def bad_solver(p,ct,lo):
                return Estimate(p,{},["distortion"])
            _,mask,decisions=repair(g,v,solver=bad_solver,include_flagged=True)
            self.assertEqual(mask.sum(),0)
            self.assertTrue(all(x["skip"]=="refused" for x in decisions["decisions"]))
            self.assertEqual(out.identity(),g.identity())

    def test_flip(self):
        g=plane()
        d=g.xyz[2:14,1:13].copy()
        warped=self.ct.copy()
        warped[:,:,54:56]=np.roll(self.ct[:,:,54:56],2,axis=0)
        q=estimate(d,warped,[0]*3)
        r=estimate(d[:,::-1],warped,[0]*3)
        np.testing.assert_allclose(q.points,r.points[:,::-1],rtol=0,atol=1e-4)
        self.assertEqual(q.flags,r.flags)

    def test_tiles(self):
        rng=np.random.default_rng(13)
        x=rng.integers(0,256,size=self.ct.shape,dtype="u1")
        np.save(self.path,x)
        keys=np.array([[1,1,7],[5,5,8],[2,1,7],[5,5,9],[3,4,2]])
        with Volume(self.path,origin=(16,0,0)) as v:
            a,r=v.read_tiles(keys)
            self.assertEqual(v.consumed,r["charged_bytes"])
            for tile,(z,y,i) in zip(a,keys*16):
                np.testing.assert_array_equal(tile,x[z:z+16,y:y+16,i-16:i])
            with self.assertRaises(ValueError):
                v.read_tiles(np.array([[0,0,0]]))
        with Volume(self.path,limit_mib=1) as v:
            with self.assertRaisesRegex(ValueError,"budget"):
                v.read_tiles(np.array([[0,0,0],[6,7,7]]))
            self.assertEqual(v.consumed,0)
            with self.assertRaises(ValueError):
                v.read(np.array([0,0,0]),np.array([120,120,120]))

    def test_public_guard_before_request(self):
        scan=next(k for k,v in catalog().items() if v["exclude_z"])
        with Volume(scan=scan,limit_mib=1) as v, patch.object(v,"_connect",side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError,"budget"):
                v.read(np.zeros(3,int),np.ones(3,int))
            end=np.array([40,40,v.ceiling+1])
            with self.assertRaisesRegex(ValueError,"reserved"):
                v.read(end-10,end)
            with self.assertRaisesRegex(ValueError,"reserved"):
                v.read_tiles(np.array([[v.ceiling//16,0,0]]))
            self.assertEqual(v.consumed,0)

    def test_local_zarr(self):
        import zarr
        path=self.root/"test.zarr"
        zarr.config.set({"async.concurrency":1,"threading.max_workers":1})
        zarr.create_array(str(path),data=self.ct,chunks=(32,64,64),zarr_format=2,compressors=None)
        with Volume(path) as v:
            out,_,report=repair(plane(),v)
        self.assertEqual(report["written"],28)
        self.assertTrue(out.valid.all())


if __name__=="__main__":
    unittest.main()
