"""Scenes from YAML files, as ``faultmesher run <file>.yaml`` builds them.

- ``trace.yaml``: one trace fault.
- ``two_faults.yaml``: a buried main fault and a splay.
- ``scene.yaml``: a trace, a listric fault, a contour fault from a CSV of
  contours and a point cloud from a CSV of events.
- ``slab.yaml``: a Slab2 raster with a strip up to the trench.
- ``lofs.yaml``: a shapefile through ``imports``, reprojected with ``crs``.

Relative paths in a YAML are taken from its folder. From the shell::

    faultmesher run scene.yaml --report
    faultmesher run lofs.yaml --conform --tip-tol 500 -o lofs.vtu
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import COARSE, out, show  # noqa: E402
from faultmesher import FaultSystem  # noqa: E402

HERE = Path(__file__).parent
panels = []
for name in ("trace", "two_faults", "scene", "slab", "lofs"):
    s = FaultSystem.from_yaml(HERE / f"{name}.yaml")
    s.cl *= COARSE
    m = s.build_surface_mesh()
    m.write(str(out(f"{name}.vtu")))
    print(f"{name}.yaml: {len(s.faults)} faults, {m.n_cells} triangles")
    panels.append({"mesh": m, "title": f"{name}.yaml"})
show(*panels[:3], name="run")
show(*panels[3:], name="run_files", zscale=4, view=(-1.0, -0.4, 0.8))
