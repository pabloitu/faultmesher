"""Fault surfaces of the 2023 Kahramanmaras sequence from its aftershocks.

Data: Lomax (2023), "Precise, NLL-SSST-coherence hypocenter catalog for
the 2023 Mw 7.8 and Mw 7.6 SE Turkey earthquake sequence", v3.0, Zenodo,
https://doi.org/10.5281/zenodo.8089273 (CC-BY-4.0). Cropped to events
from 6 February 2023, 35.8-38.8 N, 35.4-39.6 E, depth < 30 km, with
horizontal error < 2 km and vertical error < 4 km: 10 734 events.

Location errors here are of the order of 1-2 km, so ``seis.planes``
groups events by the plane they line up on with a 1 km tolerance, keeps
patches connected within 3 km and twice as dense as their surroundings,
and searches planes steeper than 60 degrees (a strike-slip prior: the
aftershocks sit in a ~10 km depth band and shallow planes only slice
it). ``seg`` cuts the long strands into 30 km pieces before fitting.
Writes ``earthquakes.vtp`` and ``faults.vtu``.
"""
import numpy as np
import pandas as pd
import pyvista as pv

from faultmesher import FaultSystem, seis

cat = pd.read_csv("lomax2023_kahramanmaras.csv.gz")
xyz, crs = seis.project(cat.lon, cat.lat, cat.depth)

labels, fits = seis.run(xyz, min_size=100, seed=0, seg=30e3,
                        planes_kw={"tol": 1000, "eps": 3000, "min_dip": 60, "contrast": 2},
                        fit_kw={"n_iter": 4, "zmin": -20000})
print(f"{crs}: {len(fits)} faults from {np.sum(labels >= 0)} of {len(cat)} events")
for i, f in sorted(fits.items(), key=lambda kv: -np.sum(labels == kv[0]))[:10]:
    print(f"  f{i}: {np.sum(labels == i):5d} events, strike {f.strike:5.1f}, dip {f.dip:4.1f}, "
          f"median misfit {np.median(f.misfit):4.0f} m, planarity {seis.planarity(xyz[labels == i]):.2f}")

cloud = pv.PolyData(xyz)
cloud.point_data["fault"] = labels
cloud.point_data["mag"] = cat.mag.to_numpy()
cloud.save("earthquakes.vtp")

sys_ = FaultSystem(cl=1000)
for i, f in fits.items():
    if len(f.grid(500)) >= 4:
        sys_.add(f.fault(f"f{i}", spacing=500))
mesh = sys_.build_surface_mesh(intersections="none")
mesh.write("faults.vtu")
print(f"{mesh.n_cells} triangles on {len(mesh.fault_names)} faults")
