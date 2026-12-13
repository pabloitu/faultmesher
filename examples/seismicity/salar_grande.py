"""A crustal fault in northern Chile from microseismicity.

Data: Riedel-Hornig et al., "Automated seismicity catalogue and picks for
the Chilean margin", Zenodo, https://doi.org/10.5281/zenodo.15284376
(CC-BY-4.0), primary catalogue. Cropped to events classed "Crustal",
21.25-20.55 S, 70.5-69.8 W, with horizontal errors < 2 km and depth error
< 3 km: 440 events, 2017-2021, Ml up to about 3.

The main cluster sits a few km from the Salar Grande fault of the Chilean
crustal fault model (psha_chile). Writes the figure, ``salar_grande_events.vtp`` and
``salar_grande.vtu``.
"""
import sys
from pathlib import Path

import numpy as np
import pyvista as pv

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import COARSE, cl, out, show  # noqa: E402
from faultmesher import FaultSystem, seis  # noqa: E402

csv = Path(__file__).parent / "data" / "riedelhornig2026_salar_grande.csv.gz"
cat = np.genfromtxt(csv, delimiter=",", names=True, dtype=None, encoding="utf-8")[::int(COARSE)]
xyz, crs = seis.project(cat["lon"], cat["lat"], cat["depth"])

labels, fits = seis.surfaces(xyz, 1, tol=500, min_dip=30, eps=2000, seed=0, fit_kw={"n_iter": 4, "zmin": -15000})
print(f"{crs}: {len(fits)} faults from {np.sum(labels >= 0)} of {len(cat)} events")
for i, f in fits.items():
    print(f"  f{i}: {np.sum(labels == i):5d} events, strike {f.strike:5.1f}, dip {f.dip:4.1f}, "
          f"median misfit {np.median(f.misfit):4.0f} m, planarity {seis.planarity(xyz[labels == i]):.2f}")

cloud = pv.PolyData(xyz)
cloud.point_data["fault"] = labels
cloud.point_data["mag"] = cat["mag"]
cloud.save(out("salar_grande_events.vtp"))

sys_ = FaultSystem(cl=cl(300))
for i, f in fits.items():
    if len(f.grid(200)) >= 4:
        sys_.add(f.fault(f"f{i}", spacing=200))
mesh = sys_.build_surface_mesh(intersections="none")
mesh.write(str(out("salar_grande.vtu")))
print(f"{mesh.n_cells} triangles on {len(mesh.fault_names)} faults")
near = np.linalg.norm(xyz[:, :2] - mesh.xyz[:, :2].mean(0), axis=1) < 12000
show({"mesh": mesh, "points": (xyz[near], labels[near]),
      "title": f"{len(fits)} faults from {np.sum(labels >= 0)} events"},
     view=(-1.0, -0.3, 0.35))
