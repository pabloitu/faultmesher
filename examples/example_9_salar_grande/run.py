"""A crustal fault in northern Chile from microseismicity.

Data: Riedel-Hornig et al., "Automated seismicity catalogue and picks for
the Chilean margin", Zenodo, https://doi.org/10.5281/zenodo.15284376
(CC-BY-4.0), primary catalogue. Cropped to events classed "Crustal",
21.25-20.55 S, 70.5-69.8 W, with horizontal errors < 2 km and depth error
< 3 km: 440 events, 2017-2021, Ml up to about 3.

The main cluster sits a few km from the Salar Grande fault of the Chilean
crustal fault model (psha_chile). Writes ``earthquakes.vtp`` and
``faults.vtu``.
"""
import numpy as np
import pyvista as pv

from faultmesher import FaultSystem, seis

cat = np.genfromtxt("riedelhornig2026_salar_grande.csv.gz", delimiter=",", names=True, dtype=None, encoding="utf-8")
xyz, crs = seis.project(cat["lon"], cat["lat"], cat["depth"])

labels, fits = seis.surfaces(xyz, 1, tol=500, min_dip=30, eps=2000, seed=0, fit_kw={"n_iter": 4, "zmin": -15000})
print(f"{crs}: {len(fits)} faults from {np.sum(labels >= 0)} of {len(cat)} events")
for i, f in fits.items():
    print(f"  f{i}: {np.sum(labels == i):5d} events, strike {f.strike:5.1f}, dip {f.dip:4.1f}, "
          f"median misfit {np.median(f.misfit):4.0f} m, planarity {seis.planarity(xyz[labels == i]):.2f}")

cloud = pv.PolyData(xyz)
cloud.point_data["fault"] = labels
cloud.point_data["mag"] = cat["mag"]
cloud.save("earthquakes.vtp")

sys_ = FaultSystem(cl=300)
for i, f in fits.items():
    if len(f.grid(200)) >= 4:
        sys_.add(f.fault(f"f{i}", spacing=200))
mesh = sys_.build_surface_mesh(intersections="none")
mesh.write("faults.vtu")
print(f"{mesh.n_cells} triangles on {len(mesh.fault_names)} faults")
