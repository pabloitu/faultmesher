"""How the trace is interpolated: polyline, spline, and spline through a resampled trace.

The same unevenly spaced control points give a faceted fault (polyline),
a smooth one that can overshoot between far-apart points (spline), and a
smooth one held close to the drawn line (``spline_resample``).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import cl, show  # noqa: E402
from faultmesher import Fault, FaultSystem  # noqa: E402

trace = np.array([[0, 0], [2000, 1200], [3000, 1300], [12000, 200], [13000, 1800], [22000, 2400], [23000, 600],
                  [30000, 0]])

panels = []
for title, kw in [("polyline", {"curve_type": "polyline"}), ("spline", {"curve_type": "spline"}),
                  ("spline, spline_resample=500", {"curve_type": "spline", "spline_resample": 500})]:
    s = FaultSystem(cl=cl(500))
    s.add(Fault("f", trace, 0, -8000, 75, **kw))
    m = s.build_surface_mesh()
    print(f"{title}: {m.n_cells} triangles, area {m.areas().sum() / 1e6:.1f} km2")
    panels.append({"mesh": m, "scalars": "depth", "lines": [trace], "title": title, "view": (-0.2, -1.0, 1.4)})
show(*panels)
