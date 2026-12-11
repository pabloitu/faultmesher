"""Fault surfaces of the 2019 Ridgecrest sequence from its aftershocks.

Data: Shelly (2020), "A high-resolution seismic catalog for the initial
2019 Ridgecrest earthquake sequence", USGS data release,
https://doi.org/10.5066/P9JN6H0N (public domain). Cropped to
35.4-36.2 N, 118.0-117.2 W, depth < 20 km: 33 738 events, 4-16 July 2019.

HDBSCAN's default ("eom") lumps the whole L-shaped sequence into one
cluster; "leaf" separates its faults. Writes ``earthquakes.vtp`` (events
with their fault label) and ``faults.vtu``.
"""
import numpy as np
import pandas as pd
import pyvista as pv

from faultmesher import FaultSystem, seis

cat = pd.read_csv("shelly2020_ridgecrest.csv.gz")
xyz, crs = seis.project(cat.lon, cat.lat, cat.depth)

labels, fits = seis.run(xyz, min_size=50, cluster_selection_method="leaf", seg=10e3, seed=0,
                        merge_kw={"keep_single": True}, fit_kw={"n_iter": 4, "zmin": -15000, "vertical_if": 0.6})
print(f"{crs}: {len(fits)} faults from {np.sum(labels >= 0)} of {len(cat)} events")
for i, f in sorted(fits.items(), key=lambda kv: -np.sum(labels == kv[0]))[:10]:
    print(f"  f{i}: {np.sum(labels == i):5d} events, strike {f.strike:5.1f}, dip {f.dip:4.1f}, "
          f"median misfit {np.median(f.misfit):4.0f} m, planarity {seis.planarity(xyz[labels == i]):.2f}")

cloud = pv.PolyData(xyz)
cloud.point_data["fault"] = labels
cloud.point_data["mag"] = cat.mag.to_numpy()
cloud.save("earthquakes.vtp")

sys_ = FaultSystem(cl=500)
for i, f in fits.items():
    if len(f.grid(250)) >= 4:
        sys_.add(f.fault(f"f{i}", spacing=250))
mesh = sys_.build_surface_mesh(intersections="none")
mesh.write("faults.vtu")
print(f"{mesh.n_cells} triangles on {len(mesh.fault_names)} faults")
