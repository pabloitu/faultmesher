"""The Liquine-Ofqui fault system (southern Chile): 75 traces from a shapefile, conformed.

``data/lofs.shp`` holds the LOFS segments of the Chilean crustal fault
model, with dip, dip direction and seismogenic depths as attributes.
``io.read_table`` reads them into faults (the traces are reversed where
needed to dip toward ``dip_dir``), and the network is conformed with
``tip_tol``, so splays that end near a strand end exactly on it.
Triangles are coloured by their smallest angle.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import DATA, RED, cl, junctions, out, show  # noqa: E402
from faultmesher import FaultSystem, io  # noqa: E402

cols = {"name": "id_seg", "top": "upp_sd", "bottom": "low_sd"}
faults = io.read_table(DATA / "lofs.shp", out_crs="EPSG:32718", columns=cols)
s = FaultSystem(cl=cl(2000))
for f in faults:
    s.add(f)
m = s.build_surface_mesh(intersections="conform", tip_tol=500)
m.write(str(out("lofs.vtu")))
a = m.angles().min(1)
print(f"{len(faults)} faults, {m.n_cells} triangles, min angle {a.min():.1f}, under 10 deg: {(a < 10).sum()}")
print(f"checks {m.check(conformed=True)}")
show({"mesh": m, "scalars": a, "label": "min angle (deg)", "clim": (0, 60), "cmap": "RdYlGn",
      "extra": [(junctions(m), RED)], "title": f"LOFS: {len(faults)} faults, conformed, tip_tol=500"},
     zscale=3, view=(-0.7, -0.25, 1.0), size=(800, 1000), zoom=1.4)
