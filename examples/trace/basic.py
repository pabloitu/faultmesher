"""One fault from a map trace, a depth range and a dip.

The fault dips to the right of the trace walked in the order given
(right-hand rule): this trace runs west to east, so the fault dips south.
Reverse it to dip north. Writes the mesh as .vtu (ParaView), .msh (gmsh)
and .npz (tectosaur), and ``basic.png``.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import cl, out, show  # noqa: E402
from faultmesher import Fault, FaultSystem  # noqa: E402

trace = np.array([[0, 0], [6000, 1500], [12000, 900], [18000, 2600], [24000, 2000], [30000, 3500]])

s = FaultSystem(cl=cl(600))
s.add(Fault("fault", trace, top_depth=0, bottom_depth=-12000, dip=60, curve_type="spline"))
m = s.build_surface_mesh()
for ext in ("vtu", "msh", "npz"):
    m.write(str(out(f"basic.{ext}")))

print(f"{m.n_cells} triangles, {m.n_points} nodes, z {m.xyz[:, 2].min():.0f} .. {m.xyz[:, 2].max():.0f}")
show({"mesh": m, "scalars": "depth", "lines": [trace], "title": "trace fault, dip 60 to the south"})
