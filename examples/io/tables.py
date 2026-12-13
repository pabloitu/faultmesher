"""Trace faults from a GeoJSON table in lon/lat with database-style attributes.

``io.read_table`` (also .shp and .gpkg) maps common attribute spellings:
here GEM-style ``average_dip`` tuples "(60,45,75)", compass ``dip_dir``
and ``upper_sd``/``lower_sd`` in km. Each trace is reprojected to UTM and
reversed where needed, so that the fault dips toward its ``dip_dir``.
The table is a graben with antithetic faults across a 60 km rift.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import cl, out, show  # noqa: E402
from faultmesher import FaultSystem, io  # noqa: E402
from faultmesher.io import project  # noqa: E402

rng = np.random.default_rng(8)
feats = []
for k in range(10):
    side = k % 2
    lat = -33.4 + 0.12 * (k // 2) + np.linspace(0, 0.35, 9)
    lon = -70.6 + 0.3 * side + 0.04 * k / 10 + 0.01 * np.sin(np.linspace(0, 3, 9) + k) + 0.001 * rng.standard_normal(9)
    feats.append({"type": "Feature", "geometry": {"type": "LineString", "coordinates": np.c_[lon, lat].tolist()},
                  "properties": {"fault_name": f"graben{k}", "average_dip": f"({60 + 3 * (k % 3)},45,75)",
                                 "dip_dir": "E" if side == 0 else "W", "upper_sd": 0, "lower_sd": 12 + k % 3}})
path = out("graben.geojson")
path.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))

faults = io.read_table(path, out_crs="EPSG:32719", curve_type="spline")
s = FaultSystem(cl=cl(800))
for f in faults:
    v = f.dip_direction()
    print(f"{f.name}: dip {f.dip:.0f} toward {np.degrees(np.arctan2(v[0], v[1])) % 360:.0f}, "
          f"{-f.bottom_depth / 1000:.0f} km deep")
    s.add(f)
m = s.build_surface_mesh()
m.write(str(out("tables.vtu")))
tr = [project(np.array(ft["geometry"]["coordinates"]), "EPSG:4326", "EPSG:32719")[:, :2] for ft in feats]
show({"mesh": m, "lines": tr, "title": f"{len(faults)} faults read from GeoJSON (lon/lat, GEM-style columns)"},
     view=(-0.3, -1.0, 0.9))
