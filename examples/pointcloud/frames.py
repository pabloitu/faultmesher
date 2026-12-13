"""A steep fault from a point cloud, meshed in map view and in its own plane.

``frame="xy"`` meshes the outline in map view and lifts each node's z from
the cloud: fine for gentle dips, but a fault dipping 85 degrees is only a
few km wide in map view, and its triangles come out few and stretched.
``frame="plane"`` meshes in the cloud's best-fit plane and lifts along its
normal. Triangles are coloured by aspect ratio (1 = equilateral).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import cl, out, show  # noqa: E402
from faultmesher import FaultSystem, PointCloudFault  # noqa: E402

rng = np.random.default_rng(1)
u, v = rng.uniform(0, 30000, 6000), rng.uniform(0, 12000, 6000)
x = u
y = 2500 * np.sin(np.pi * u / 30000) + v / np.tan(np.radians(85)) + 300 * np.sin(v / 3000)
pts = np.c_[x, y, -v - 500] + rng.normal(scale=50, size=(6000, 3))

panels = []
for fr in ("xy", "plane"):
    s = FaultSystem(cl=cl(800))
    s.add(PointCloudFault("fault", pts, frame=fr))
    m = s.build_surface_mesh()
    a = m.aspect()
    print(f'frame="{fr}": {m.n_cells} triangles, aspect median {np.median(a):.2f}, max {a.max():.1f}')
    panels.append({"mesh": m, "scalars": a, "label": "aspect", "clim": (1, 3), "cmap": "magma_r",
                   "title": f'frame="{fr}": {m.n_cells} triangles', "view": (-0.2, -1.0, 0.3)})
m.write(str(out("frames.vtu")))
show(*panels)
