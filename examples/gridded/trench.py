"""A slab segment extended up to the free surface, and depth smoothing.

Slab2 starts a few km below the trench. In a half-space BEM model an edge
inside the medium acts as locked, so ``extend_to_surface`` adds a steep
strip from the trench edge (found as the boundary edges striking within
``trench_strike_tol`` of ``trench_strike``) up to z = 0. Left: raw
raster depths; right: smoothed with a 10 km Gaussian, with the strip.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import DATA, cl, out, show  # noqa: E402
from faultmesher import FaultSystem, GriddedFault  # noqa: E402

panels = []
for title, kw in [("raw depths", {}),
                  ("smoothed 10 km, extended to the surface",
                   {"depth_smooth_km": 10, "extend_to_surface": True, "trench_strike": 10, "trench_strike_tol": 30})]:
    s = FaultSystem(cl=cl(6000))
    s.add(GriddedFault("slab", str(DATA / "depth.tif"), "EPSG:4326", "EPSG:32719", bbox=((-76, -69), (-36, -30)),
                       max_depth=-60000, depth_units="km", boundary_smooth=1, **kw))
    m = s.build_surface_mesh()
    print(f"{title}: {m.n_cells} triangles, top at {m.xyz[:, 2].max() / 1000:.1f} km")
    panels.append({"mesh": m, "scalars": "depth", "title": title, "clim": (0, 60)})
m.write(str(out("trench.vtu")))
show(*panels, zscale=4, view=(-1.0, -0.5, 0.5), zoom=1.3)
