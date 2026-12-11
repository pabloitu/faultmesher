"""Faults from a synthetic catalogue: cluster, merge, fit and mesh.

Two strike-slip segments in line (merged into one fault) and a 40 deg
thrust. Writes the catalogue with its fault labels to ``earthquakes.vtp``
and the meshes to ``faults.vtu`` / ``faults.npz``. Needs
``pip install -e ".[seis]"``.
"""
import numpy as np
import pyvista as pv

from faultmesher import FaultSystem, seis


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

cloud = pv.PolyData(xyz)
cloud.point_data["fault"] = labels
cloud.save("earthquakes.vtp")

sys_ = FaultSystem(cl=500)
for i, f in fits.items():
    sys_.add(f.fault(f"f{i}"))
mesh = sys_.build_surface_mesh(intersections="none")
mesh.write("faults.vtu")
mesh.write("faults.npz")
print(f"{mesh.n_cells} triangles, {mesh.n_points} nodes")
