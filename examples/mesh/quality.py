"""Checking a mesh: defects and per-fault quality.

``mesh.check()`` counts degenerate triangles, orphan nodes, non-manifold
and flipped edges, self-intersections and, for conformed meshes, faults
that cross without sharing nodes. ``mesh.quality()`` gives per fault the
minimum angle, the share of triangles under 20 degrees, aspect ratio,
grading and ``gap_min``, the distance to the nearest non-touching
triangle of another fault in element sizes. Here two crossing faults are
meshed without conforming: the triangles that pierce each other
(``mesh.crossings``) are shown in red.
"""
import sys
from pathlib import Path

import numpy as np
import pyvista as pv

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import cl, show  # noqa: E402
from faultmesher import Fault, FaultSystem  # noqa: E402

x = np.linspace(0, 20000, 8)
s = FaultSystem(cl=cl(600))
s.add(Fault("a", np.c_[x, 1000 * np.sin(x / 5000)], 0, -10000, 75))
s.add(Fault("b", np.array([[8000, -8000], [12000, 9000]]), 0, -9000, 60, curve_type="polyline"))
m = s.build_surface_mesh(intersections="none", check=False)

print(m.check(conformed=True))
print(f"{'fault':6s} {'n':>6s} {'min angle':>9s} {'<20 deg':>8s} {'aspect p95':>10s} {'grading':>8s} {'gap':>6s}")
for n, q in m.quality().items():
    print(f"{n:6s} {q['n']:6d} {q['min_angle']:9.1f} {q['small']:8.3f} {q['aspect_p95']:10.2f} {q['grading']:8.2f} "
          f"{q['gap_min']:6.2f}")
cr = np.unique(m.crossings(same_fault=False))
bad = pv.PolyData(m.xyz, np.c_[np.full(len(cr), 3), m.ien[cr]])
show({"mesh": m, "scalars": m.aspect(), "label": "aspect", "clim": (1, 2), "cmap": "Greys",
      "extra": [(bad, {"color": "#d62728"})], "title": f"{len(cr)} triangles pierce the other fault"},
     view=(-0.4, -1.0, 0.7))
