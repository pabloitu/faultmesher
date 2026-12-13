"""A point cloud with a non-convex outline, clamped to the free surface.

The default outline is the convex hull of the cloud, which here would
bridge the notch of this horseshoe-shaped patch. ``boundary`` gives the
outline instead (in the meshing frame, map view here), and ``zmax=0``
keeps the extrapolated nodes from rising above the surface.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import cl, out, show  # noqa: E402
from faultmesher import FaultSystem, PointCloudFault  # noqa: E402

t = np.linspace(0, np.pi, 60)
bnd = np.r_[np.c_[20000 * np.cos(t), 20000 * np.sin(t)], np.c_[9000 * np.cos(t[::-1]), 9000 * np.sin(t[::-1])]]
bnd = bnd + [25000, 0]
rng = np.random.default_rng(2)
xy = rng.uniform([5000, 0], [45000, 20000], (8000, 2))
r = np.hypot(xy[:, 0] - 25000, xy[:, 1])
xy = xy[(r < 20500) & (r > 8500)]
z = -200 - 0.35 * xy[:, 1] - 1500 * np.sin(xy[:, 0] / 8000) + rng.normal(scale=100, size=len(xy))
pts = np.c_[xy, z][z < -100]

panels = []
for title, kw in [("convex hull", {}), ("given outline, zmax=0", {"boundary": bnd, "zmax": 0})]:
    s = FaultSystem(cl=cl(1000))
    s.add(PointCloudFault("patch", pts, **kw))
    m = s.build_surface_mesh()
    print(f"{title}: {m.n_cells} triangles, area {m.areas().sum() / 1e6:.0f} km2, top {m.xyz[:, 2].max():.0f} m")
    panels.append({"mesh": m, "scalars": "depth", "clim": (0, 9), "points": pts[::10], "title": title,
                   "view": (-0.3, -0.6, 1.0)})
m.write(str(out("outline.vtu")))
show(*panels, zscale=2)
