"""Fault surfaces of the 2023 Kahramanmaras sequence from its aftershocks.

Data: Lomax (2023), "Precise, NLL-SSST-coherence hypocenter catalog for
the 2023 Mw 7.8 and Mw 7.6 SE Turkey earthquake sequence", v3.0, Zenodo,
https://doi.org/10.5281/zenodo.8089273 (CC-BY-4.0). Cropped to events
from 6 February 2023, 35.8-38.8 N, 35.4-39.6 E, depth < 30 km, with
horizontal error < 2 km and vertical error < 4 km: 10 734 events.

The sequence is two large faults, the East Anatolian Fault (Mw 7.8) and
the northern strand of the Mw 7.6, plus a few secondaries.
``seis.surfaces`` starts from the five planes holding the most events
within 2.5 km (steeper than 70 degrees), alternates giving each event to
the nearest surface and refitting smooth surfaces that grow along their
band of events, and finally joins pieces that continue each other
(strikes within 30 degrees, ends within 6 km), so the bent East Anatolian
Fault comes out as one surface.
Writes the figure, ``kahramanmaras_events.vtp`` and ``kahramanmaras.vtu``.
"""
import sys
from pathlib import Path

import numpy as np
import pyvista as pv

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import COARSE, cl, out, show  # noqa: E402
from faultmesher import FaultSystem, seis  # noqa: E402

csv = Path(__file__).parent / "data" / "lomax2023_kahramanmaras.csv.gz"
cat = np.genfromtxt(csv, delimiter=",", names=True, dtype=None, encoding="utf-8")[::int(COARSE)]
xyz, crs = seis.project(cat["lon"], cat["lat"], cat["depth"])

labels, fits = seis.surfaces(xyz, 5, tol=2500, min_dip=70, eps=6000, n_iter=20, grow=0.5, link=30, k=50, seed=0,
                             fit_kw={"n_iter": 3, "zmin": -20000})
print(f"{crs}: {len(fits)} faults from {np.sum(labels >= 0)} of {len(cat)} events")
for i, f in fits.items():
    print(f"  f{i}: {np.sum(labels == i):5d} events, strike {f.strike:5.1f}, dip {f.dip:4.1f}, "
          f"median misfit {np.median(f.misfit):4.0f} m, planarity {seis.planarity(xyz[labels == i]):.2f}")

cloud = pv.PolyData(xyz)
cloud.point_data["fault"] = labels
cloud.point_data["mag"] = cat["mag"]
cloud.save(out("kahramanmaras_events.vtp"))

sys_ = FaultSystem(cl=cl(1000))
for i, f in fits.items():
    if len(f.grid(500)) >= 4:
        sys_.add(f.fault(f"f{i}", spacing=500))
mesh = sys_.build_surface_mesh(intersections="none")
mesh.write(str(out("kahramanmaras.vtu")))
print(f"{mesh.n_cells} triangles on {len(mesh.fault_names)} faults")
show({"mesh": mesh, "points": (xyz, labels), "title": f"{len(fits)} faults from {np.sum(labels >= 0)} events"},
     view=(-0.2, -0.6, 1.2))
