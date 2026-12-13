"""OpenQuake NRML sources: a simple fault, a complex fault and a kite fault.

``io.read_nrml`` reads ``simpleFaultGeometry`` (trace, dip, seismogenic
depths) as a trace ``Fault``, and the edges of a ``complexFaultGeometry``
and the profiles of a ``kiteSurface`` as ``ContourFault``. NRML depths
are km, positive down. The file is a small subduction source model: an
interface from five edges, a crustal fault from profiles, and two
simple faults in the upper plate.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import cl, out, show  # noqa: E402
from faultmesher import FaultSystem, io  # noqa: E402


def pos(a):
    return " ".join(f"{v:.4f}" for v in np.ravel(a))


lat = np.linspace(-36.0, -33.0, 20)
edges = [np.c_[-73.0 + d + 0.1 * np.sin((lat + 36) * 1.6), lat, np.full(20, z)]
         for d, z in [(0, 5), (0.3, 15), (0.55, 25), (0.8, 37), (1.0, 50)]]
tags = ["faultTopEdge"] + ["intermediateEdge"] * 3 + ["faultBottomEdge"]
cplx = "".join(f"<{t}><gml:LineString><gml:posList>{pos(e)}</gml:posList></gml:LineString></{t}>"
               for t, e in zip(tags, edges))
prof = []
for k, la in enumerate(np.linspace(-35.4, -34.6, 4)):
    z = np.linspace(0, 15, 6)
    prof.append(np.c_[-71.3 + 0.004 * k + 0.035 * (z / 15) ** 0.6 * (1 + k / 3), np.full(6, la), z])
kite = "".join(f"<profile><gml:LineString><gml:posList>{pos(p)}</gml:posList></gml:LineString></profile>"
               for p in prof)
simple = ""
for k, (lo, la) in enumerate([(-71.6, -34.0), (-71.45, -33.6)]):
    tr = np.c_[lo + np.linspace(0, 0.08, 5), la + np.linspace(0, 0.4, 5)]
    simple += (f'<simpleFaultSource id="s{k}" name="crustal{k}"><simpleFaultGeometry><gml:LineString><gml:posList>'
               f"{pos(tr)}</gml:posList></gml:LineString><dip>{60 + 10 * k}</dip><upperSeismoDepth>0</upperSeismoDepth>"
               f"<lowerSeismoDepth>15</lowerSeismoDepth></simpleFaultGeometry></simpleFaultSource>")
xml = ('<?xml version="1.0" encoding="utf-8"?>\n<nrml xmlns="http://openquake.org/xmlns/nrml/0.5" '
       'xmlns:gml="http://www.opengis.net/gml"><sourceModel name="example">'
       f'<complexFaultSource id="c0" name="interface"><complexFaultGeometry>{cplx}</complexFaultGeometry>'
       f'</complexFaultSource><kiteFaultSource id="k0" name="kite"><kiteSurface>{kite}</kiteSurface>'
       f"</kiteFaultSource>{simple}</sourceModel></nrml>")
path = out("source_model.xml")
path.write_text(xml)

faults = io.read_nrml(path, "EPSG:32719", curve_type="spline")
s = FaultSystem(cl=cl(4000))
for f in faults:
    print(f"{f.name}: {type(f).__name__}")
    s.add(f)
m = s.build_surface_mesh(intersections="none")
m.write(str(out("nrml.vtu")))
show({"mesh": m, "title": "NRML: complex (interface), kite and two simple faults"}, zscale=2,
     view=(-0.7, -0.5, 1.0))
