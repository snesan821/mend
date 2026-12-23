"""Exercise file I/O on an artificial curved sheet, with no model or network."""
import argparse
from pathlib import Path

import numpy as np

from recto import surface
from recto.__main__ import main


def demo(root):
    root.mkdir(exist_ok=False,parents=True)
    t = np.arange(144,dtype=float)
    y,x = np.meshgrid(t,t,indexing="ij")
    heights = 66. + 4.*np.cos((x-70.)/16.)*np.sin((y-56.)/21.)
    texture = 114.+16.*np.sin(x*.47)+12.*np.sin(y*.83)
    gaps = t[:,None,None]-heights
    ct = 22.+texture*np.exp(-.5*(gaps/2.3)**2)
    ct += 88.*np.exp(-.5*((gaps-15.)/2.)**2)
    np.save(root/"ct.npy",ct.astype("u1"))
    sel = np.s_[32:112:2,32:112:2]
    p = np.stack((x[sel],y[sel],heights[sel]),axis=-1).astype("f4")
    p[11:27,10:26] = -1
    g = surface.Surface(p,np.ones(p.shape[:2],bool),[.5,.5],"offline-example")
    src,dst = root/"gap",root/"proposal"
    surface.write(src,g)
    main([str(src),"--plan"])
    main([str(src),str(dst),"--strict","--volume",str(root/"ct.npy")])
    q = surface.read(dst)
    if not q.valid.all() or q.xyz[g.valid].tobytes()!=p[g.valid].tobytes():
        raise AssertionError("Expected exactly the artificial hole to change")
    print("Verified the new grid and unchanged rim. This is a file-format demonstration only.")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("new_directory",type=Path)
    demo(p.parse_args().new_directory)
