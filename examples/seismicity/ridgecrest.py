"""Fault surfaces of the 2019 Ridgecrest sequence from its aftershocks.

Data: Shelly (2020), "A high-resolution seismic catalog for the initial
2019 Ridgecrest earthquake sequence", USGS data release,
https://doi.org/10.5066/P9JN6H0N (public domain). Cropped to
35.4-36.2 N, 118.0-117.2 W, depth < 20 km: 33 738 events, 4-16 July 2019.

The sequence is two large faults: the NW-SE rupture of the Mw 7.1 and the
NE-SW one of the Mw 6.4. ``seis.surfaces`` starts from the two planes
holding the most events within 1.5 km (steeper than 70 degrees), then
alternates giving each event to the nearest surface and refitting a
smooth, possibly bent surface to each fault. Writes the figure, ``ridgecrest_events.vtp``
(events with their fault label) and ``ridgecrest.vtu``.
"""
import sys
from pathlib import Path

import numpy as np
import pyvista as pv

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import COARSE, cl, out, show  # noqa: E402
from faultmesher import FaultSystem, seis  # noqa: E402

csv = Path(__file__).parent / "data" / "shelly2020_ridgecrest.csv.gz"
cat = np.genfromtxt(csv, delimiter=",", names=True, dtype=None, encoding="utf-8")[::int(COARSE)]
xyz, crs = seis.project(cat["lon"], cat["lat"], cat["depth"])

labels, fits = seis.surfaces(xyz, 2, tol=1500, min_dip=70, seed=0, fit_kw={"n_iter": 4, "zmin": -15000})
print(f"{crs}: {len(fits)} faults from {np.sum(labels >= 0)} of {len(cat)} events")
for i, f in fits.items():
    print(f"  f{i}: {np.sum(labels == i):5d} events, strike {f.strike:5.1f}, dip {f.dip:4.1f}, "
          f"median misfit {np.median(f.misfit):4.0f} m, planarity {seis.planarity(xyz[labels == i]):.2f}")

cloud = pv.PolyData(xyz)
cloud.point_data["fault"] = labels
cloud.point_data["mag"] = cat["mag"]
cloud.save(out("ridgecrest_events.vtp"))

sys_ = FaultSystem(cl=cl(1000))
for i, f in fits.items():
    if len(f.grid(500)) >= 4:
        sys_.add(f.fault(f"f{i}", spacing=500))
mesh = sys_.build_surface_mesh(intersections="none")
mesh.write(str(out("ridgecrest.vtu")))
print(f"{mesh.n_cells} triangles on {len(mesh.fault_names)} faults")
show({"mesh": mesh, "points": (xyz, labels), "title": f"{len(fits)} faults from {np.sum(labels >= 0)} events"},
     view=(-0.6, -1.0, 0.9))
