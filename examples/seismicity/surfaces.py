"""An aftershock sequence as a fixed number of large, bent faults.

Density clustering cuts a sequence into blobs, and a surface fitted to a
blob points anywhere. ``seis.surfaces(xyz, n, tol)`` takes the number of
faults instead: it starts from the ``n`` planes holding the most events
within ``tol``, then alternates giving each event to the nearest surface
and refitting smooth surfaces that can bend and grow along their band.
Synthetic sequence: a curved 60 km main rupture, a crossing fault and a
dipping secondary, with 15 % scattered events.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import cl, out, show  # noqa: E402
from faultmesher import FaultSystem, seis  # noqa: E402

rng = np.random.default_rng(4)


def band(n, L, W, x0, az, dip, bend):
    u, v = rng.uniform(0, L, n), rng.uniform(1000, W, n)
    a, d = np.radians(az), np.radians(dip)
    s = np.array([np.sin(a), np.cos(a), 0])
    h = np.array([np.cos(a), -np.sin(a), 0])
    p = x0 + u[:, None] * s + (v / np.tan(d) + bend * np.sin(np.pi * u / L))[:, None] * h
    p[:, 2] = -v
    return p + rng.normal(scale=400, size=p.shape)


xyz = np.r_[band(6000, 60000, 14000, np.array([0, 0, 0]), 140, 85, 4000),
            band(2000, 25000, 12000, np.array([8000, -22000, 0]), 45, 88, 0),
            band(1200, 18000, 10000, np.array([25000, -10000, 0]), 150, 60, 1500),
            rng.uniform([-5000, -50000, -15000], [50000, 5000, 0], (1500, 3))]

labels, fits = seis.surfaces(xyz, 3, tol=1500, min_dip=50, seed=0, fit_kw={"n_iter": 3, "zmin": -15000})
for i, f in fits.items():
    print(f"f{i}: {np.sum(labels == i)} events, strike {f.strike:.0f}, dip {f.dip:.0f}")
print(f"unassigned: {np.sum(labels < 0)}")

s = FaultSystem(cl=cl(1000))
for i, f in fits.items():
    s.add(f.fault(f"f{i}", spacing=800))
m = s.build_surface_mesh(intersections="none")
m.write(str(out("surfaces.vtu")))
show({"mesh": m, "points": (xyz, labels), "title": f"seis.surfaces, n=3: {m.n_cells} triangles"},
     view=(-0.3, -1.0, 0.9))
