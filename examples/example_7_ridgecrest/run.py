"""Fault surfaces of the 2019 Ridgecrest sequence from its aftershocks.

Data: Shelly (2020), "A high-resolution seismic catalog for the initial
2019 Ridgecrest earthquake sequence", USGS data release,
https://doi.org/10.5066/P9JN6H0N (public domain). Cropped to
35.4-36.2 N, 118.0-117.2 W, depth < 20 km: 33 738 events, 4-16 July 2019.

The sequence is two large faults: the NW-SE rupture of the Mw 7.1 and the
NE-SW one of the Mw 6.4. ``seis.surfaces`` starts from the two planes
holding the most events within 1.5 km (steeper than 70 degrees), then
alternates giving each event to the nearest surface and refitting a
smooth, possibly bent surface to each fault. Writes ``earthquakes.vtp``
(events with their fault label) and ``faults.vtu``.
"""
import numpy as np
import pyvista as pv

from faultmesher import FaultSystem, seis

cat = np.genfromtxt("shelly2020_ridgecrest.csv.gz", delimiter=",", names=True, dtype=None, encoding="utf-8")
xyz, crs = seis.project(cat["lon"], cat["lat"], cat["depth"])

labels, fits = seis.surfaces(xyz, 2, tol=1500, min_dip=70, seed=0, fit_kw={"n_iter": 4, "zmin": -15000})
print(f"{crs}: {len(fits)} faults from {np.sum(labels >= 0)} of {len(cat)} events")
for i, f in fits.items():
    print(f"  f{i}: {np.sum(labels == i):5d} events, strike {f.strike:5.1f}, dip {f.dip:4.1f}, "
          f"median misfit {np.median(f.misfit):4.0f} m, planarity {seis.planarity(xyz[labels == i]):.2f}")

cloud = pv.PolyData(xyz)
cloud.point_data["fault"] = labels
cloud.point_data["mag"] = cat["mag"]
cloud.save("earthquakes.vtp")

sys_ = FaultSystem(cl=1000)
for i, f in fits.items():
    if len(f.grid(500)) >= 4:
        sys_.add(f.fault(f"f{i}", spacing=500))
mesh = sys_.build_surface_mesh(intersections="none")
mesh.write("faults.vtu")
print(f"{mesh.n_cells} triangles on {len(mesh.fault_names)} faults")
