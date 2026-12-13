"""A fault from down-dip profiles (cross-sections), as in an OpenQuake kite surface.

Five profiles along strike, each with its own shape: the fault is planar
at one end and listric at the other. ``ContourFault`` lofts across the
stack whatever the curves are, contours or profiles.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import cl, out, show  # noqa: E402
from faultmesher import FaultSystem  # noqa: E402
from faultmesher.contour import ContourFault  # noqa: E402

z = np.linspace(0, -15000, 12)
prof = []
for k, y in enumerate(np.linspace(0, 40000, 5)):
    a = k / 4
    dip = np.radians(70 - 45 * a * (-z / 15000))
    x = np.r_[0, np.cumsum(-np.diff(z) / np.tan(0.5 * (dip[1:] + dip[:-1])))] + 3000 * np.sin(np.pi * y / 40000)
    prof.append(np.c_[x, np.full(len(z), y), z])

s = FaultSystem(cl=cl(800))
s.add(ContourFault("kite", prof))
m = s.build_surface_mesh()
m.write(str(out("profiles.vtu")))
print(f"{m.n_cells} triangles")
show({"mesh": m, "scalars": "depth", "lines": prof, "title": "fault through 5 down-dip profiles"},
     view=(-1.0, -0.8, 0.5))
