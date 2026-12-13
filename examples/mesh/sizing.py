"""Element size: a uniform ``cl`` against a proximity size field.

A strike-slip fault with two splays and a parallel strand 1.5 km away (one element at this cl).
With ``proximity=0.5`` the element size on each trace fault is capped at
half its distance to the nearest other fault (never below ``min_size``),
so faults that come close stay a few elements apart and the size grades
toward junctions, as near-singular quadrature and QBX schemes need.
Triangles are coloured by their size (square root of twice the area).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import cl, out, show  # noqa: E402
from faultmesher import Fault, FaultSystem  # noqa: E402

x = np.linspace(0, 40000, 15)
faults = [Fault("main", np.c_[x, 1200 * np.sin(np.pi * x / 40000)], 0, -12000, 88),
          Fault("strand", np.c_[x[2:10], 1500 + 1200 * np.sin(np.pi * x[2:10] / 40000)][::-1], 0, -10000, 80),
          Fault("splay0", np.array([[30000, 600], [36000, -3000], [42000, -5000]]), 0, -8000, 70),
          Fault("splay1", np.array([[9000, -5000], [12000, -2000], [14000, 770]])[::-1], 0, -8000, 75)]

panels = []
for title, kw in [("cl = 1500", {}), ("cl = 1500, proximity = 0.5", {"proximity": 0.5, "min_size": cl(150)})]:
    s = FaultSystem(cl=cl(1500))
    for f in faults:
        s.add(f)
    m = s.build_surface_mesh(intersections="conform", **kw)
    q = m.quality()
    print(f"{title}: {m.n_cells} triangles, "
          f"{q['strand']['gap_min']:.1f} elements between strand and main, triangles under 20 deg: "
          f"{sum(v['small'] * v['n'] for v in q.values()):.0f}")
    panels.append({"mesh": m, "scalars": np.sqrt(2 * m.areas()) / 1000, "label": "size (km)", "clim": (0, 2),
                   "cmap": "plasma", "title": f"{title}: {m.n_cells} triangles", "view": (0.3, -0.6, 1.2)})
m.write(str(out("sizing.vtu")))
show(*panels)
