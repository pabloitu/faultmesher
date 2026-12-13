"""Trace faults conformed with a curved fault fitted to a point cloud.

Point-cloud, fitted and gridded faults are lifted after meshing, so for
``conform`` faultmesher rebuilds each of them as a B-spline surface fitted
to its points and trimmed by its outline, cuts it against the trace
faults, and meshes it there. Here a steep fault bent by 3 km, known only
from a cloud of points, is crossed by two dipping trace faults.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import RED, cl, junctions, out, show  # noqa: E402
from faultmesher import Fault, FaultSystem, PointCloudFault  # noqa: E402

u, v = np.meshgrid(np.linspace(0, 30000, 61), np.linspace(0, 12000, 25))
u, v = u.ravel(), v.ravel()
pts = np.c_[3000 * np.sin(np.pi * u / 30000) + v / np.tan(np.radians(80)), u, -v]

s = FaultSystem(cl=cl(700))
s.add(PointCloudFault("cloud", pts, frame="plane"))
s.add(Fault("north", np.array([[-8000, 22000], [12000, 24000]])[::-1], 0, -10000, 65, curve_type="polyline"))
s.add(Fault("south", np.array([[-9000, 6000], [0, 9000], [11000, 7000]]), 0, -11000, 70))
m = s.build_surface_mesh(intersections="conform")
m.write(str(out("lifted.vtu")))
print(f"{m.n_cells} triangles, checks {m.check(conformed=True)}")
show({"mesh": m, "extra": [(junctions(m), RED)], "title": "point-cloud fault conformed with two trace faults"},
     view=(-1.0, -0.4, 0.8))
