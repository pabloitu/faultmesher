"""Faults from background seismicity with the SURF workflow: cluster, merge, fit, mesh.

``seis.run`` is the port of SURF (Alongi et al., 2025, SRL,
https://doi.org/10.1785/0220250126; https://code.usgs.gov/esc/surf):
HDBSCAN clusters of hypocentres, neighbouring coplanar clusters merged,
and an SVR surface fitted in each cluster's own plane. The synthetic
catalogue has two strike-slip segments in line (merged into one fault)
and a 40 degree thrust. Needs ``pip install -e ".[seis]"``.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import cl, out, show  # noqa: E402
from faultmesher import FaultSystem, seis  # noqa: E402


def plane(strike, dip, n, shift, rng, size=(20000, 12000), bend=1000.0):
    s, d = rng.uniform(0, size[0], n), rng.uniform(0, size[1], n)
    a, b = np.radians(strike), np.radians(dip)
    sv = np.array([np.sin(a), np.cos(a), 0])
    dv = np.cos(b) * np.array([np.cos(a), -np.sin(a), 0]) + [0, 0, -np.sin(b)]
    w = bend * np.sin(s / size[0] * np.pi)
    p = s[:, None] * sv + d[:, None] * dv + w[:, None] * np.cross(sv, dv)
    return p + rng.normal(scale=150, size=p.shape) + shift


rng = np.random.default_rng(0)
xyz = np.r_[plane(0, 85, 600, (600000, 4000000, -500), rng),
            plane(0, 85, 600, (600000, 4021000, -500), rng),
            plane(100, 40, 600, (640000, 4000000, -500), rng)]

labels, fits = seis.run(xyz, min_size=50, merge_kw={"keep_single": True}, seed=0)
for i, f in fits.items():
    print(f"fault {i}: {np.sum(labels == i)} events, strike {f.strike:.0f}, dip {f.dip:.0f}")

sys_ = FaultSystem(cl=cl(500))
for i, f in fits.items():
    sys_.add(f.fault(f"f{i}"))
mesh = sys_.build_surface_mesh(intersections="none")
mesh.write(str(out("surf_workflow.vtu")))
print(f"{mesh.n_cells} triangles, {mesh.n_points} nodes")
show({"mesh": mesh, "points": (xyz, labels), "title": f"seis.run: {len(fits)} faults from {len(xyz)} events"},
     view=(0.4, -1.0, 0.8))
