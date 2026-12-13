"""Remeshing triangulated surfaces: GOCAD TSurf and STL, as from a community fault model.

``io.read_mesh`` takes the vertices of each surface as a point cloud,
fitted in the surface's own best-fit plane, with its boundary loop as
the outline, and faultmesher remeshes it at the model's element size.
Left: the coarse input triangulations (TSurf, three surfaces, plus one
STL); right: the remeshed faults.
"""
import sys
from pathlib import Path

import meshio
import numpy as np
import pyvista as pv

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import cl, out, show  # noqa: E402
from faultmesher import FaultSystem, io  # noqa: E402

surfs = []
for k, (y0, dip, L) in enumerate([(0, 80, 40000), (12000, 55, 30000), (-9000, 70, 25000), (24000, 85, 20000)]):
    uu, vv = np.meshgrid(np.linspace(0, L, 21), np.linspace(0, 15000, 9), indexing="ij")
    x = uu + 4000 * k
    y = y0 + 2500 * np.sin(uu / L * np.pi * (1 + k / 2)) + vv / np.tan(np.radians(dip))
    z = -vv * (1 + 0.1 * np.sin(uu / L * 2 * np.pi))
    i = np.arange(uu.size).reshape(uu.shape)
    a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
    surfs.append((f"cfm{k}", np.c_[x.ravel(), y.ravel(), z.ravel()], np.r_[np.c_[a, b, c], np.c_[a, c, d]]))
io.write_tsurf(out("cfm.ts"), surfs[:3])
meshio.write(out("cfm3.stl"), meshio.Mesh(surfs[3][1], [("triangle", surfs[3][2])]))

s = FaultSystem(cl=cl(800))
for f in io.read_mesh(out("cfm.ts")) + io.read_mesh(out("cfm3.stl")):
    s.add(f)
m = s.build_surface_mesh(intersections="none")
m.write(str(out("tsurf.vtu")))
print(f"{len(s.faults)} surfaces, {sum(len(t) for _, _, t in surfs)} input triangles -> {m.n_cells}")

raw = pv.merge([pv.PolyData(p, np.c_[np.full(len(t), 3), t]) for _, p, t in surfs])
show({"mesh": raw, "title": "input: TSurf + STL"}, {"mesh": m, "title": f"remeshed: {m.n_cells} triangles"},
     view=(-0.5, -1.0, 0.8))
