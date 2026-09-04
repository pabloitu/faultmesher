import warnings

import numpy as np
import shapefile
from pyproj import Transformer

from faultmesher import Fault, FaultSystem


SHAPEFILE = "lofs"
IN_CRS = "EPSG:4326"
OUT_CRS = "EPSG:32718"

DIP = 89.0
DEPTH = -15000.0
CL = 3000.0
NAME_FIELD = "id_seg"

# Several traces end on top of a neighbour: five T-junctions where a
# splay abuts a main strand, plus one pair of near-colinear tips that
# overshoot. Extruded down-dip these surfaces interpenetrate, putting
# triangle centroids from different faults arbitrarily close together,
# which degrades the conditioning of the BEM influence matrix. Pulling
# the abutting tips back by one element length keeps the surfaces
# disjoint at a cost of about 0.4% of total trace length.
TRIM_GAP = CL


tfm = Transformer.from_crs(IN_CRS, OUT_CRS, always_xy=True)
reader = shapefile.Reader(SHAPEFILE)
fields = [f[0] for f in reader.fields[1:]]
name_idx = fields.index(NAME_FIELD)

sys_ = FaultSystem(cl=CL)

used_names = set()
n_skipped = 0
# at 89 deg the horizontal offset from top to bottom edge is only
# depth/tan(89) ~= 260 m over 15 km, so the parallelogram-skew warning
# on bent traces is not actionable here.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    for i, (sh, rec) in enumerate(zip(reader.shapes(), reader.records())):
        if len(sh.points) < 2:
            n_skipped += 1
            continue

        raw_name = str(rec[name_idx]).strip() or f"flt_{i:04d}"
        name = raw_name
        suffix = 2
        while name in used_names:
            name = f"{raw_name}_{suffix}"
            suffix += 1
        used_names.add(name)

        lons, lats = zip(*sh.points)
        xs, ys = tfm.transform(lons, lats)
        trace = np.column_stack([xs, ys])

        sys_.add(Fault(
            name=name,
            trace=trace,
            top_depth=0.0,
            bottom_depth=DEPTH,
            dip=DIP,
            curve_type="polyline",
        ))

print(f"loaded {len(sys_.faults)} faults from {SHAPEFILE} "
      f"(skipped {n_skipped})")

sys_.trim_intersections(gap=TRIM_GAP)

surf = sys_.build_surface_mesh(intersections="none")
surf.write("lofs.vtu")
surf.write("lofs.npz")

print(f"{surf.n_cells} triangles, {surf.n_points} nodes")
print(f"  x: {surf.xyz[:, 0].min():.0f} .. {surf.xyz[:, 0].max():.0f}")
print(f"  y: {surf.xyz[:, 1].min():.0f} .. {surf.xyz[:, 1].max():.0f}")
print(f"  z: {surf.xyz[:, 2].min():.0f} .. {surf.xyz[:, 2].max():.0f}")