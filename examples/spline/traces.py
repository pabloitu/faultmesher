"""Trace faults as B-spline and NURBS patches for isogeometric work.

``FaultSystem.to_splines`` gives one patch on [0, 1]^2 per fault. Trace
faults are ruled, degree (p, 1): a spline trace is exact (the cubic gmsh
meshes), a polyline is degree 1, and ``degree=3`` with ``n_ctrl`` smooths
its corners. Grey: control nets. Writes the patches to JSON.
"""
import sys
from pathlib import Path

import numpy as np
import pyvista as pv

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import out, show  # noqa: E402
from faultmesher import Fault, FaultSystem, spline  # noqa: E402

trace = np.array([[0, 0], [5000, 1000], [10000, 300], [15000, 1500], [20000, 600], [25000, 1200]])
s = FaultSystem(cl=1000)
s.add(Fault("spline", trace, 0, -10000, 70))
s.add(Fault("polyline", trace + [0, 9000], 0, -10000, 70, curve_type="polyline"))
surfs = s.to_splines(kind="nurbs")
surfs["smoothed"] = spline.fit(Fault("smoothed", trace + [0, 18000], 0, -10000, 70, curve_type="polyline"),
                               degree=3, n_ctrl=5)
spline.write(surfs, out("traces_splines.json"))

extra = []
for k, (n, f) in enumerate(surfs.items()):
    print(f"{n}: degree {f.p}, {f.shape} control points, fit rms {f.err['rms']:.0f} m, max {f.err['max']:.0f} m")
    extra.append((f.to_pyvista(60), {"color": ["#4C72B0", "#DD8452", "#55A868"][k], "smooth_shading": True}))
    extra.append((f.control_net().extract_all_edges(), {"color": "#444444", "line_width": 1.5}))
    extra.append((pv.PolyData(f.control_net().points), {"color": "#222222", "point_size": 6,
                                                         "render_points_as_spheres": True}))
show({"extra": extra, "title": "blue: spline trace, exact; orange: polyline, exact (degree 1); "
                         "green: polyline smoothed (degree 3, 5 control points)"},
     view=(-0.4, -1.0, 0.9))
