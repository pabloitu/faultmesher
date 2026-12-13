"""The Nazca slab under Chile from a Slab2-style depth raster.

``data/depth.tif`` is a crop of Slab2 (Hayes et al., 2018) for South
America, depth in km. The valid pixels become an outline, the outline is
meshed in UTM 19S and every node takes its depth from the raster. Here
the slab is cut at 70 km depth between 48 and 18 S.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import DATA, cl, out, show  # noqa: E402
from faultmesher import FaultSystem, GriddedFault  # noqa: E402

s = FaultSystem(cl=cl(8000))
s.add(GriddedFault("slab", str(DATA / "depth.tif"), "EPSG:4326", "EPSG:32719", bbox=((-79, -68), (-48, -18)),
                   max_depth=-70000, depth_units="km", boundary_smooth=2, depth_smooth_km=5))
m = s.build_surface_mesh()
m.write(str(out("slab.vtu")))
print(f"{m.n_cells} triangles, {m.n_points} nodes, z {m.xyz[:, 2].min() / 1000:.0f} .. {m.xyz[:, 2].max() / 1000:.0f} km")
show({"mesh": m, "scalars": "depth", "title": "Nazca slab to 70 km, 48-18 S"}, zscale=6, view=(-0.25, -0.5, 1.0), zoom=1.0,
     size=(700, 1000))
