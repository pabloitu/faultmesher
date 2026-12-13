# faultmesher

Surface meshing of faults for boundary-element models.

Faults come as a map trace with a depth range and dip, as depth contours or cross-sections, as depth rasters (Slab2), as point clouds or seismicity, or as triangulated surfaces. faultmesher reads them, also straight from shapefiles, GeoJSON, GeoPackage, OpenQuake NRML and GOCAD TSurf, hands the geometry to gmsh, and gives back a checked triangle mesh you can write to disk or feed into a BEM solver.

![gallery](examples/gallery/img/gallery.png)

## Install

```bash
pip install -e .
```

Python 3.10+. Pulls in numpy, scipy, gmsh, meshio, pyvista, pyyaml, rasterio, pyproj and shapely. Extras: `[seis]` (scikit-learn, for faults from seismicity), `[io]` (pyshp, for shapefiles), `[all]`.

## A small example

```python
import numpy as np
from faultmesher import Fault, FaultSystem

sys_ = FaultSystem(cl=300)
sys_.add(Fault(
    name="fault",
    trace=np.array([[0, 0], [3000, 500], [6000, 0], [9000, 1000]]),
    top_depth=0,
    bottom_depth=-8000,
    dip=70,
))

mesh = sys_.build_surface_mesh()
mesh.write("fault.vtu")
```

Open `fault.vtu` in ParaView.

## How the trace works

The fault dips to the right of the trace walked in the order given (right-hand rule on strike). Reverse the trace to flip the dip side.

For curved or bent traces, use `curve_type="spline"` (the default) for a smooth surface or `curve_type="polyline"` for a faceted one. Splines through unevenly-spaced control points can overshoot; passing `spline_resample=200` (or similar) densifies the trace first and keeps the result close to the polyline you drew.

## Contours, edges, cross-sections and listric faults

`ContourFault` lofts a smooth surface through a stack of 3D curves: depth contours of a fault or slab, the top, intermediate and bottom edges of an OpenQuake complex fault, or down-dip cross-sections. The curves are sorted across the stack and drawn in one direction first, so one curve given backwards cannot twist the surface. On a synthetic listric fault, 5 contours reproduce the surface within 9 m and 9 contours within 0.1 m.

```python
from faultmesher.contour import ContourFault

slab = ContourFault("slab", [c0, c1, c2, c3])            # (n_i, 3) arrays, or a file with id, x, y, z columns
det = ContourFault.from_trace("detachment", trace, depths=[0, -4000, -12000], dips=[70, 45, 20])
```

`from_trace` sweeps a map trace down with dip varying with depth (listric or kinked faults), offsetting each vertex along the trace's own normal. Contour faults are real OCC surfaces, so `conform`, `tip_tol` and `proximity` work on them like on trace faults.

## Reading fault databases

`faultmesher.io` turns distributed fault models into faults:

```python
from faultmesher import io

faults = io.read_table("gem_active_faults.shp", out_crs="EPSG:32719")   # also .geojson, .gpkg
faults = io.read_nrml("source_model.xml", "EPSG:32719")                  # simple, complex and kite faults
faults = io.read_mesh("cfm.ts")                                          # GOCAD TSurf, STL, VTK, OBJ, PLY
```

- `read_table` maps attribute columns (`name`, `dip`, `dip_dir`, `top`, `bottom`) from common spellings (`average_dip`, `usd`/`lsd`, `z_top`/`z_bot`, GEM-style `(60,45,75)` tuples, compass dip directions); pass `columns=` to override. Traces are reversed where needed so that each fault dips toward its `dip_dir`, and multi-part lines become one fault per part.
- `read_nrml` reads `simpleFaultGeometry` as a trace fault and `complexFaultGeometry` edges and `kiteSurface` profiles as contour faults (NRML depths are km, positive down).
- `read_mesh` keeps each triangulated surface's vertices as a point cloud, fitted in its own best-fit plane, with the surface's boundary loop as the outline.

## Checks

Inputs are validated with readable errors: non-finite coordinates, repeated vertices (dropped with a warning), self-crossing traces, collinear or near-vertical clouds in map view, traces that look like lon/lat degrees. Every mesh is checked after generation (`check=True`): degenerate triangles, orphan nodes, non-manifold or flipped edges within a fault, self-intersections, and, with `conform`, faults that cross without sharing nodes. Problems come back as one warning; `mesh.check()` gives the counts.

## Gridded surfaces

For things like subduction interfaces, give faultmesher a raster:

```python
from faultmesher import GriddedFault, FaultSystem

sys_ = FaultSystem(cl=10000)
sys_.add(GriddedFault(
    name="slab",
    source="depth.tif",
    in_crs="EPSG:4326",
    out_crs="EPSG:32719",    # must be projected, in meters
    max_depth=-70000,
    depth_units="km",
))
mesh = sys_.build_surface_mesh()
```

Any rasterio-supported format works. The raster's valid pixels become a polygon, that polygon is meshed, and each vertex z is sampled from the depth field.

## Faults from seismicity

`faultmesher.seis` ports the SURF workflow (Alongi et al., 2025, SRL, https://doi.org/10.1785/0220250126; code at https://code.usgs.gov/esc/surf): HDBSCAN clustering of hypocentres, merging of neighbouring coplanar clusters, and an SVR surface fitted in each cluster's best-fit plane. Needs `pip install -e ".[seis]"` (scikit-learn).

```python
from faultmesher import FaultSystem, seis

xyz, crs = seis.project(cat.lon, cat.lat, cat.depth)     # UTM metres, z up
labels, fits = seis.run(xyz, min_size=50)

sys_ = FaultSystem(cl=500)
for i, f in fits.items():
    print(i, f.strike, f.dip)
    sys_.add(f.fault(f"f{i}"))
mesh = sys_.build_surface_mesh(intersections="none")
```

`fit.fault()` meshes in the fault's own plane, so steep and vertical faults get even triangles. Any point cloud can do the same with `PointCloudFault(..., frame="plane")`.

On aftershock sequences SURF's density clustering gives blobs (or one cluster for the whole sequence), and a surface fitted to a blob points anywhere. A sequence is usually a few large faults, so `seis.surfaces(xyz, n, tol)` takes their number: it starts from the `n` planes holding the most events within `tol`, then alternates giving each event to the nearest surface and refitting smooth surfaces that can bend and grow along their band of events, and with `link` joins pieces that continue each other. The Ridgecrest example uses 2 faults, Kahramanmaras 5 pieces joined into 4. `seis.planarity` tells whether a cluster constrains its dip at all; `vertical_if` and `min_dip` in `fit` fall back to the vertical plane through its long axis when it does not.

Three examples in `examples/seismicity/` run the workflow on real catalogues, with the cropped data in `examples/seismicity/data/` and the source and licence in each script:

- `ridgecrest.py`: Shelly (2020) USGS relocations of the 2019 Ridgecrest sequence.
- `kahramanmaras.py`: Lomax (2023) NLL-SSST-coherence relocations of the 2023 SE Turkey sequence.
- `salar_grande.py`: crustal microseismicity from the Riedel-Hornig et al. Chilean margin catalogue, next to the Salar Grande fault.

## YAML and CLI

For runs that you want to repeat or share, write the scene as YAML:

```yaml
cl: 300
faults:
  - name: fault
    trace: [[0, 0], [3000, 500], [6000, 0], [9000, 1000]]
    top_depth: 0
    bottom_depth: -8000
    dip: 70
```

then:

```bash
faultmesher run scene.yaml
```

That writes `scene.vtu` next to the YAML. `-o some_dir/` or `-o some_file.msh` overrides the destination. `-f npz` produces a tectosaur-compatible archive.

Gridded faults work the same way:

```yaml
cl: 10000
faults:
  - name: slab
    kind: gridded
    source: depth.tif
    in_crs: EPSG:4326
    out_crs: EPSG:32719
    max_depth: -70000
    depth_units: km
```

Every fault kind has a YAML form (`trace`, `gridded`, `pointcloud`, `contours`, `listric`), and whole files come in through `imports`. A top-level `crs` projects inline coordinates, and relative paths are taken from the YAML file's folder:

```yaml
version: 1
cl: 6000
crs: {in: EPSG:4326, out: EPSG:32719}
faults:
  - {kind: contours, name: slab, contours: slab_contours.csv}
  - {kind: listric, name: det, trace: [[-71.2, -33.0], [-71.1, -32.6]], depths: [0, -4000, -12000], dips: [70, 45, 20]}
  - {kind: pointcloud, name: swarm, points: events.csv, frame: plane}
imports:
  - {file: crustal.geojson, columns: {dip: average_dip}}
  - {file: interface.xml}
  - {file: cfm.ts}
```

`FaultSystem.to_yaml` writes any system back, geometry inline.

## Intersections

When two faults share a trace endpoint, each gets its own vertex there. The default `intersections="weld"` fuses near-duplicate vertices after meshing so the result is watertight at the junction. `intersections="none"` leaves them alone.

`intersections="conform"` (or `faultmesher run --conform`) goes further for trace faults: it cuts them against each other in gmsh before meshing, so faults that cross or meet, at the surface or at depth, share nodes and edges along the intersection line. Gridded and point-cloud faults (also `seis` fits) take part too: each is rebuilt as a B-spline surface fitted to its points (or raster) and trimmed by its outline, cut against the others, and meshed on that surface, so their nodes sit on the fit (within its error, a few metres on smooth data) and not on the raw interpolation. The fit is cut at the data's highest and lowest level, so a cloud reaching z = 0 stays level with trace faults that start there.

Pieces narrower than `cl` (a crossing just below the top edge, say) are meshed finer so their triangles stay well shaped. A trace tip that misses or overshoots another trace by a few metres would leave a sliver; faultmesher warns, and `sys_.snap_tips(tol)` moves such tips exactly onto the other trace before meshing. Coplanar faults that overlap are rejected.

Near T-junctions are worse at depth: a tip that stops 100 m short of a neighbour at the surface can cross it a few km down when the two dip differently, leaving a wedge-shaped sliver. `tip_tol` (or `--tip-tol`) handles this in 3D: a tip whose strike line meets another fault within a few `tip_tol` at every shared depth (including tips that only reach it at depth, or overshoot at the surface and fall short below) is extended just past the farthest crossing, cut there, and the overshoot dropped, so it ends exactly on the other fault from top to bottom. Pieces narrower than `tip_tol` that a crossing cuts off along a tip, top or bottom edge (say the top of a buried fault sitting 40 m past another fault) are dropped too. On the 75-fault LOFS network (cl = 2 km, `tip_tol=500`) this took the minimum angle from 0.05 to 1.7 degrees, triangles under 10 degrees from 72 to 34, and the length of conforming junctions from 54 to 184 km. `tests/test_conform.py` checks all of this against exact geometry: X, T, L and Y junctions, dip combinations, crossings only at depth, small angles, and near-misses. `tests/test_conform_curved.py` does the same for spline faults against the exact OCC surfaces: waves crossing planes and each other, dipping splines, curvature radii close to `cl`, and grazing crossings. One known gap: two faults that only touch tangentially (no crossing) are not joined.

## Mesh quality and proximity

BEM near-singular quadrature gets slower and less accurate on slivers, and when a fault comes within an element or two of another fault without sharing nodes with it. `mesh.quality()` (or `faultmesher run --report`) reports, per fault: minimum angle, fraction of triangles with an angle under 20 degrees, aspect ratio (1 for equilateral), grading (largest size ratio between neighbours), and `gap_min`, the distance to the nearest non-touching triangle of another fault in element sizes.

`build_surface_mesh(proximity=0.5, min_size=200)` (or `--proximity 0.5 --min-size 200`) caps the element size on each trace fault at 0.5 times its distance to the nearest other trace fault, and to the free surface for buried tops, never below `min_size` (default cl/10). Nearby faults then stay a few elements apart and the size grades smoothly toward junctions, as expansion-based (QBX) and adjacency-based (tectosaur) schemes need. Gridded and point-cloud faults are lifted after meshing and are not included.

## Examples

`examples/` has one folder per feature (trace faults, contours, gridded, point clouds, seismicity, intersections, io, YAML, mesh sizing and checks, splines), each with short scripts that write a mesh and a figure; see `examples/README.md` for the list. `tests/test_examples.py` runs all of them at a coarse element size.

## Gallery

`examples/gallery/run.py` builds six scenarios from generated input files, checks them and renders them: a rift of listric normal faults with an antithetic and a transfer fault (conformed), a strike-slip system with a restraining bend, splays and a stepover (conformed, `tip_tol`, `proximity`), a megathrust from OpenQuake complex-fault edges with crustal faults from a GeoJSON table (through a YAML file with imports), two faults from 7000 synthetic hypocentres, three remeshed GOCAD TSurf surfaces, and a Slab2 raster. `tests/test_gallery.py` meshes all of them at a coarse size and requires zero defects.

## Tectosaur output

`mesh.write("scene.npz")` produces a numpy archive that maps directly onto tectosaur's `CombinedMesh`:

```python
import numpy as np
from tectosaur import CombinedMesh

data = np.load("scene.npz", allow_pickle=True)
m = CombinedMesh(list(data["names"]), data["pts"], data["tris"],
                 data["bounds"].tolist())
```

Per-fault names are preserved so you can apply boundary conditions by fault.

## Spline surfaces

For isogeometric work, each fault can also be smoothed into one B-spline or NURBS patch on [0, 1]^2:

```python
from faultmesher import spline

surfs = sys_.to_splines(kind="nurbs", n_ctrl=12)   # or spline.fit(fault, ...)
s = surfs["main"]
s.err                       # fit error in m: rms, p95, max, n
s.eval(u, v, d=1)           # points and first derivatives
s.closest(xyz); s.normals(u, v); s.tessellate(50)
spline.write(surfs, "faults_splines.json")         # or .npz; spline.read(...)
```

Trace faults become ruled surfaces, degree (p, 1). By default they are exact: the cubic through a spline trace is the surface gmsh meshes, and a polyline is degree 1. `degree=3` with `n_ctrl` smooths a polyline's corners. Gridded and point-cloud faults (also `seis` fits) are fitted as an offset over a frame (`frame="xy"` or `"plane"`, the fault's own by default) by penalized least squares (`smooth`). Their outline is stored as a trimming polygon `s.trim` in parameter space. `extend_to_surface` strips are not included. `kind="nurbs"` writes the same surface with unit weights, since the fits are non-rational. The JSON holds degrees, knots, the control net (row-major, u then v), weights, trim and fit error per fault.

CLI: `faultmesher splines config.yaml --kind nurbs --n-ctrl 20 --vtk splines.vtp` prints each fault's fit error and writes `config_splines.json`. On the example 3 slab, 20 x 20 control points fit the raster nodes to 18 m rms, 158 m max.

Fault junctions are not handled: each fault is its own patch, and patches of crossing faults do not share curves.

## What faultmesher won't do

- Volume meshing. Surfaces only.
- Anything beyond the meshing step itself. No BEM solving, no boundary conditions, no post-processing.
- Reprojection on the trace-based faults. If your traces are in lon/lat, project them yourself before passing them in.

## Repository layout

```
faultmesher/
├── faultmesher/
│   ├── fault.py            Fault, FaultSystem, YAML loader
│   ├── gridded.py          GriddedFault and raster helpers
│   ├── gmsh_backend.py     mesh_surface (calls gmsh OCC)
│   ├── mesh.py             SurfaceMesh container and IO
│   └── cli.py              the `faultmesher` command
├── examples/               one folder per feature, runnable scripts and YAMLs
└── tests/                  pytest suite
```
