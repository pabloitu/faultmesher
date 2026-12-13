"""Writing and reading meshes and scenes: VTU, gmsh MSH, tectosaur NPZ and YAML.

``mesh.write`` picks the format from the extension; per-fault tags are
kept as cell data (``tag``) and the NPZ maps onto tectosaur's
``CombinedMesh`` (``names``, ``pts``, ``tris``, ``bounds``).
``FaultSystem.to_yaml`` writes the whole scene, geometry inline, and
``from_yaml`` rebuilds it. The figure shows the re-read mesh coloured by
the z component of each triangle's normal, written as cell data.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import cl, out, show  # noqa: E402
from faultmesher import Fault, FaultSystem, SurfaceMesh  # noqa: E402
from faultmesher.contour import ContourFault  # noqa: E402

x = np.linspace(0, 20000, 10)
s = FaultSystem(cl=cl(700))
s.add(Fault("strike_slip", np.c_[x, 800 * np.sin(x / 6000)], 0, -10000, 88))
s.add(ContourFault.from_trace("listric", np.c_[x, 6000 + 0.2 * x][::-1], [0, -4000, -9000], [65, 45, 25]))
m = s.build_surface_mesh()

m.write(str(out("export.vtu")), cell_data={"nz": m.normals()[:, 2]})
m.write(str(out("export.msh")))
m.write(str(out("export.npz")))
s.to_yaml(out("export.yaml"))

d = np.load(out("export.npz"), allow_pickle=True)
print(f"npz: names {list(d['names'])}, pts {d['pts'].shape}, tris {d['tris'].shape}, bounds {d['bounds'].tolist()}")
r = SurfaceMesh.read(str(out("export.vtu")))
print(f"vtu re-read: {r.n_cells} triangles, faults {r.fault_names}")
s2 = FaultSystem.from_yaml(out("export.yaml"))
print(f"yaml re-read: {[type(f).__name__ for f in s2.faults]}, {s2.build_surface_mesh().n_cells} triangles")
show({"mesh": r, "scalars": np.abs(r.normals()[:, 2]), "label": "|n_z|", "cmap": "cividis",
      "title": "re-read VTU, |normal z|"}, view=(-0.6, -1.0, 0.8))
