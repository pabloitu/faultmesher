"""Listric normal faults: map traces swept down with dip decreasing with depth.

``ContourFault.from_trace`` offsets each trace vertex along the trace
normal as the dip changes, so curved traces stay smooth at depth. The
right panel is a cross-section of the three faults.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import cl, out, show  # noqa: E402
from faultmesher import FaultSystem  # noqa: E402
from faultmesher.contour import ContourFault  # noqa: E402

x = np.linspace(0, 40000, 30)
s = FaultSystem(cl=cl(800))
for k, (y0, amp, dips) in enumerate([(0, 1500, [75, 50, 20]), (12000, -1000, [65, 40, 15]),
                                     (24000, 1800, [70, 45, 25])]):
    tr = np.c_[x, y0 + amp * np.sin(np.pi * x / 40000)][::-1]
    s.add(ContourFault.from_trace(f"listric{k}", tr, depths=[0, -5000, -12000], dips=dips, n_levels=16))
m = s.build_surface_mesh()
m.write(str(out("listric.vtu")))
print(f"{len(s.faults)} faults, {m.n_cells} triangles")

g = m.to_pyvista()
sec = g.slice(normal="x", origin=(20000, 0, 0))
show({"mesh": m, "scalars": "depth", "view": (0.5, -1.0, 1.2),
      "title": "three listric faults (75-50-20, 65-40-15, 70-45-25 deg)"},
     {"mesh": sec, "title": "section at x = 20 km", "view": (1, 0, 0),
      "extra": [(sec, {"color": "black", "line_width": 4})]})
