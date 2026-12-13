"""A slab interface lofted through depth contours read from a file.

The contours are written as ``contours.csv`` with columns id, x, y, z (one
id per contour), as you would digitise them from a slab model, and
``ContourFault`` lofts one smooth surface through them. Contours do not
need the same number of points or the same direction.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import cl, out, show  # noqa: E402
from faultmesher import FaultSystem  # noqa: E402
from faultmesher.contour import ContourFault  # noqa: E402

rows = []
for k, (z, x0) in enumerate([(-5000, 0), (-15000, 30000), (-30000, 62000), (-45000, 88000), (-60000, 108000)]):
    y = np.linspace(0, 200000, 12 + 3 * k)
    x = x0 + 9000 * np.sin(y / 200000 * 2 * np.pi + k / 3) + 4000 * k * ((y - 100000) / 100000) ** 2
    c = np.c_[np.full(len(y), k), x, y, np.full(len(y), z)]
    rows.append(c[::-1] if k % 2 else c)
np.savetxt(out("contours.csv"), np.vstack(rows), delimiter=",", header="id,x,y,z", comments="", fmt="%.1f")

f = ContourFault("slab", str(out("contours.csv")))
s = FaultSystem(cl=cl(6000))
s.add(f)
m = s.build_surface_mesh()
m.write(str(out("contours.vtu")))
print(f"{len(f.contours)} contours, {m.n_cells} triangles")
show({"mesh": m, "scalars": "depth", "lines": f.contours, "zoom": 0.95,
      "title": "slab lofted through 5 depth contours"},
     zscale=1.5, view=(0.5, -1.0, 0.9))
