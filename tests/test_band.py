import unittest
import numpy as np

from recto.band import BLOCK,Tiles,neighborhood,check_reach,RADIUS,layout
from recto.geometry import sample
from recto.registration import profiles,rim_match,FINE


class SamplingTests(unittest.TestCase):
    def test_exact_block_crossings(self):
        rng=np.random.default_rng(92)
        ct=rng.integers(0,256,size=(64,48,80),dtype=np.uint8)
        points=np.vstack([rng.uniform(0,[78,46,62],(800,3)),
                          [[15,15,15],[31.9,15.2,31.3],[47.1,31.8,47.6]]])
        keys=neighborhood(points)
        tiles=np.stack([ct[z:z+BLOCK,y:y+BLOCK,x:x+BLOCK] for z,y,x in keys*BLOCK])
        np.testing.assert_allclose(Tiles(keys,tiles).sample(points),sample(ct,points),rtol=0,atol=2e-5)
        with self.assertRaises(ValueError):
            Tiles(keys[:-1],tiles[:-1]).sample(points)

    def test_reach(self):
        grid=np.mgrid[0:20,0:21].astype(float)
        y,x=grid*5+1000
        surface=np.stack((x,y,x*.2+y),axis=2)
        cut=surface.copy()
        cut[4:-4,4:-4]=-1
        lo,hi,mask=layout(cut)
        self.assertTrue(np.all(hi-lo==BLOCK*np.array(mask.shape[::-1])))
        self.assertLessEqual(check_reach(surface,surface+.3,96),.6)
        with self.assertRaises(ValueError):
            check_reach(surface,surface+20,RADIUS)
        rng=np.random.default_rng(297)
        directions=rng.normal(size=surface.shape)
        p=surface+directions*(RADIUS-1)/np.linalg.norm(directions,axis=-1,keepdims=True)
        idx=neighborhood((p-lo).reshape(-1,3))
        self.assertTrue(mask[tuple(idx.T)].all())

    def test_linear_depth(self):
        v=np.broadcast_to(np.arange(-12,13),(3,4,25))
        height=np.array([[-2.1,-.01,0.,3.4]]*3)
        np.testing.assert_allclose(profiles(v,height,4),height[...,None]+np.arange(-4,5),atol=1e-14)
        with self.assertRaises(ValueError):
            profiles(v,height,9)

    def test_template_polarity(self):
        seed=np.random.default_rng(148)
        raw=seed.normal(80,24,(5,4,21))
        seen=seed.random((5,4))<.6
        drift=rim_match(raw,seen,FINE)
        np.testing.assert_allclose(rim_match(255-raw,seen,FINE),drift,atol=1e-10)
        np.testing.assert_allclose(rim_match(raw[...,::-1],seen,FINE),-drift,atol=1e-10)


if __name__=="__main__":
    unittest.main()
