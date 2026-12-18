"""Compare the fast path to an independent sparse principal submatrix, including corners."""
import unittest

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from recto.plate import Clamped,box,fill
from recto.geometry import laplacian,interpolate


class PlateTests(unittest.TestCase):
    def test_separable(self):
        rng=np.random.default_rng(558)
        for h,w in [(1,1),(1,7),(8,1),(2,2),(6,9),(17,23),(40,24)]:
            m=np.zeros((h+7,w+8),bool)
            m[4:4+h,3:3+w]=True
            L=laplacian(m.shape)
            idx=m.ravel()
            d=L[idx][:,idx]
            b=(L@L)[idx][:,idx]
            for beta,g,pull in [(1,0,0),(35,1,.001),(.1,3,1)]:
                p=Clamped((h,w),beta,g,pull)
                A=beta*b+g*d+pull*sp.eye(h*w)
                for y in (rng.normal(size=h*w),rng.normal(size=(h*w,3))):
                    np.testing.assert_allclose(p.apply_bend(y),beta*b@y,atol=5e-12)
                    np.testing.assert_allclose(p.solve(y),spsolve(A,y),rtol=1e-9,atol=1e-10)

    def test_xyz(self):
        rng=np.random.default_rng(442)
        p=rng.normal(size=(47,60,3))+5000
        m=np.zeros(p.shape[:2],bool)
        m[4:-4,4:-4]=True
        p[m]=np.nan
        ref=interpolate(p,m)
        actual=fill(p,m)
        self.assertTrue(np.array_equal(actual[~m],p[~m]))
        np.testing.assert_allclose(ref,actual,atol=2e-7,rtol=0)
        m[5,6]=False
        self.assertIsNone(box(m))
        with self.assertRaises(ValueError):
            fill(p,m)


if __name__=="__main__":
    unittest.main()
