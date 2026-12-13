"""Faults that meet: a main fault, a splay from its tip and a buried fault.

With ``intersections="weld"`` (the default) nodes closer than 0.1 cl are
fused after meshing, so the splay and the main fault share their node at
the junction. The buried fault has its top at 3 km depth.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import cl, out, show  # noqa: E402
from faultmesher import Fault, FaultSystem  # noqa: E402

main = np.array([[0, 0], [8000, 600], [16000, 0], [24000, 1500]])
splay = np.array([[24000, 1500], [28000, 5000], [31000, 9500]])
buried = np.array([[4000, -9000, -3000], [14000, -7000, -3000], [24000, -8500, -3000]])

s = FaultSystem(cl=cl(500))
s.add(Fault("main", main, 0, -10000, 80))
s.add(Fault("splay", splay, 0, -7000, 55, curve_type="polyline"))
s.add(Fault("buried", buried[::-1, :2], -3000, -12000, 45))
m = s.build_surface_mesh(intersections="weld")
m.write(str(out("junction.vtu")))

for n in m.fault_names:
    print(f"{n}: {int(m.tag_mask(n).sum())} triangles")
show({"mesh": m, "lines": [main, splay, buried], "title": "main fault, splay (welded) and a buried fault"})
