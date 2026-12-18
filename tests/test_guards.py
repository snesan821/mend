import unittest
import numpy as np
from recto.guard import neighbors, rim_evidence, weak_frame
from .test_application import plane, volume


class GuardTests(unittest.TestCase):
    def test_observed_only(self):
        d=plane().xyz[2:14,1:13].copy()
        ct=volume()
        a=rim_evidence(ct,d,np.zeros(3))
        self.assertFalse(weak_frame(dict(step=2,**a)))
        blank=rim_evidence(np.zeros_like(ct),d,np.zeros(3))
        self.assertTrue(weak_frame(dict(step=2,**blank)))
        b=rim_evidence(ct,d[::-1].copy(),[0]*3)
        self.assertAlmostEqual(b["rim_orientation"],a["rim_orientation"],places=9)
        self.assertAlmostEqual(b["rim_coherence"],a["rim_coherence"],places=9)

    def test_between_two_quads(self):
        y,x=np.indices((12,12),dtype=float)
        q=np.stack([x,y,x*0],axis=-1)
        m=np.zeros_like(x,bool)
        m[5:7,5:7]=True
        self.assertEqual(neighbors(q,m)["opposite_edges"],0)
        q[:,6:,0]=10-q[:,6:,0]
        r=neighbors(q,m)
        self.assertGreater(r["opposite_edges"],0)
        self.assertGreater(r["rim_opposite_edges"],0)
        self.assertLess(r["adjacent_min_cos"],0)


if __name__=="__main__":
    unittest.main()
