"""A near T-junction: a tip that stops short at the surface and crosses at depth.

The splay ends 120 m short of the main fault at the surface, but the main
fault dips toward it, so the two cross from 1.4 km down and the tip
overshoots by 750 m at 10 km. Conforming alone leaves a thin wedge
between the crossing and the tip, meshed with slivers. ``tip_tol``
extends the tip just past the farthest crossing at every depth, cuts it
there and drops the overshoot, so the splay ends exactly on the main
fault. Triangles are coloured by their smallest angle.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import RED, cl, junctions, out, show  # noqa: E402
from faultmesher import Fault, FaultSystem  # noqa: E402

main = np.array([[0, 0], [10000, 600], [20000, 0]])
splay = np.array([[10200, -12000], [10500, -6000], [10450, 450]])

panels = []
for kw in ({}, {"tip_tol": 1000}):
    s = FaultSystem(cl=cl(500))
    s.add(Fault("main", main, 0, -10000, 85))
    s.add(Fault("splay", splay[::-1], 0, -10000, 60))
    m = s.build_surface_mesh(intersections="conform", **kw)
    a = m.angles().min(1)
    print(f"{kw or 'conform only'}: {m.n_cells} triangles, min angle {a.min():.1f}, under 20 deg: {(a < 20).sum()}")
    panels.append({"mesh": m, "scalars": a, "label": "min angle (deg)", "clim": (0, 60), "cmap": "RdYlGn",
                   "extra": [(junctions(m), RED)], "view": (0.9, 0.6, 0.5),
                   "title": f"tip_tol={kw.get('tip_tol')}: min angle {a.min():.1f} deg"})
m.write(str(out("tip_tol.vtu")))
show(*panels)
