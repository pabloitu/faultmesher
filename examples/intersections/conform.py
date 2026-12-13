"""Faults that cross and meet, meshed independently and conformed.

A rift-like network: two normal faults crossing in an X, a transfer fault that
ends on one of them (T), and a splay leaving the other (Y). With
``intersections="none"`` each fault is meshed on its own and the
surfaces pierce each other. ``"conform"`` cuts the faults against each
other before meshing, so they share nodes along every intersection line
(red), at the surface and at depth.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import RED, cl, junctions, out, show  # noqa: E402
from faultmesher import Fault, FaultSystem  # noqa: E402

x = np.linspace(0, 30000, 12)
faults = [Fault("east", np.c_[x, 1500 * np.sin(np.pi * x / 30000)], 0, -10000, 60),
          Fault("west", np.c_[x, -6000 + 0.4 * x], 0, -10000, 50, curve_type="polyline"),
          Fault("transfer", np.array([[15000, -7000], [15500, 3000]]), 0, -8000, 80, curve_type="polyline"),
          Fault("splay", np.array([[22000, 2400], [30000, 6500], [36000, 7000]]), 0, -6000, 70)]

panels = []
for mode in ("none", "conform"):
    s = FaultSystem(cl=cl(600))
    for f in faults:
        s.add(f)
    m = s.build_surface_mesh(intersections=mode)
    c = m.check(conformed=True)
    print(f"{mode}: {m.n_cells} triangles, {c['fault_crossings']} crossing triangle pairs")
    panels.append({"mesh": m, "extra": [(junctions(m), RED)], "view": (-0.6, -1.0, 0.8),
                   "title": f'intersections="{mode}": {c["fault_crossings"]} crossing pairs'})
m.write(str(out("conform.vtu")))
show(*panels)
