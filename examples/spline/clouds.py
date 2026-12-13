"""A smooth spline surface fitted to a noisy point cloud, with its trimming outline.

``spline.fit_points`` fits the offset of the points from a frame (the
cloud's best-fit plane here) by penalized least squares: ``smooth``
weighs the curvature of the control net against the data, and also
fills parameter cells without points. The cloud's outline is stored as a
trimming polygon in parameter space. Left: the fit coloured by its
distance to the points' noise-free surface; right: the trimmed patch,
the control net and the points.
"""
import sys
from pathlib import Path

import numpy as np
import pyvista as pv

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import show  # noqa: E402
from faultmesher import spline  # noqa: E402
from faultmesher.spline import inside  # noqa: E402

rng = np.random.default_rng(6)
u, v = rng.uniform(0, 30000, 4000), rng.uniform(0, 14000, 4000)
keep = (u - 15000) ** 2 / 15000 ** 2 + (v - 7000) ** 2 / 9000 ** 2 < 1
u, v = u[keep], v[keep]


def true(u, v):
    return np.c_[u, 2000 * np.sin(np.pi * u / 30000) + v / np.tan(np.radians(70)) + 400 * np.sin(v / 3000), -v]


pts = true(u, v) + rng.normal(scale=150, size=(len(u), 3))
srf = spline.fit_points(pts, n_ctrl=10, frame="plane", smooth=1e-4)
print(f"fit: {srf.shape} control points, misfit to the points rms {srf.err['rms']:.0f} m (noise 150 m per axis)")

g = np.linspace(0, 1, 80)
uv = np.c_[np.repeat(g, 80), np.tile(g, 80)]
uv = uv[inside(uv, srf.trim)]
xyz = srf.eval(uv[:, 0], uv[:, 1])
d = np.abs(xyz[:, 1] - true(xyz[:, 0], -xyz[:, 2])[:, 1]) * np.sin(np.radians(70))
print(f"distance to the true surface: median {np.median(d):.0f} m, p95 {np.percentile(d, 95):.0f} m")
tri = pv.PolyData(np.c_[uv, np.zeros(len(uv))]).delaunay_2d()
tri.points = xyz
net = srf.control_net()
show({"mesh": tri, "scalars": d, "label": "distance to true surface (m)", "clim": (0, 150), "cmap": "magma",
      "title": "trimmed fit"},
     {"mesh": tri, "points": pts[::3], "extra": [(net.extract_all_edges(), {"color": "#333333", "line_width": 1.5})],
      "title": "points and control net"}, view=(-0.4, -1.0, 0.5))
