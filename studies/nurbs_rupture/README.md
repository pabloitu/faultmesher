# Feasibility: spline/NURBS faults for BEM, and rupture animations

Prototype study, 2026-12-11. Nothing here is wired into the package; scripts run from the repo root with
`venv/bin/python -P studies/nurbs_rupture/<script>.py`.

## 1. B-spline / NURBS fault surfaces

### Can every faultmesher fault be a spline surface?

| fault kind | representation | result (`rep.py`, `rep2.py`) |
|---|---|---|
| trace, `spline` | exact ruled B-spline, degree (3, 1): chord-length cubic interpolant of the trace, bottom row = top + dip offset | gmsh mesh nodes lie on it to 1e-8 m, so this is the same surface OCC meshes |
| trace, `polyline` | exact degree (1, 1) B-spline (C0 at the vertices) | 1e-8 m |
| gridded (Slab2 tif) | x, y, z as bicubic splines over (lat, lon) on the same knots = one B-spline surface | 220x220 control net in 0.02 s; agrees with the mesh to 4 m median, 342 m max (mesh is lifted with bilinear sampling, spline is cubic). Only 13% of the (lat, lon) box is valid slab, so the patch must be **trimmed** |
| point cloud / seis fits | least-squares bicubic in the plane frame, control points rotated back (affine invariance) | synthetic bent fault, 150 m noise: 21 m median, 60 m p95 error vs the true surface with a 6x6 net (dip 85 and 40 alike); denser nets start fitting noise |

`spl.py` has the `Surf` class (B-spline or NURBS, eval + first derivatives, Gauss-Newton closest point, tessellation) and
`from_fault`, `from_graph`, `from_cloud`, `cylinder`.

B-spline vs NURBS: weights only buy exact conics (circle arcs, cylinders, as in `cylinder()`). Faults are fits to data,
so a plain B-spline is enough; NURBS is the same class with `w != 1`. Offering both costs nothing.

Where it stops generalizing:
- **Trimming.** Gridded and point-cloud faults have irregular outlines (raster mask, convex hull). The spline is
  defined on a rectangle and the fault is a trimmed piece of it. Trimmed quadrature in BEM is its own research topic
  (see references). For band-like faults a reparametrization (along-strike x down-dip) avoids it; not for general outlines.
- **Fault networks.** Intersection curves of two spline surfaces are not spline curves in either surface's
  parameters. Conforming multi-patch IGA needs trimming or approximation at every junction. Today's `conform`
  (OCC fragment + shared nodes) has no exact spline equivalent.
- Multi-valued faults in the chosen frame (overturned, listric beyond 90 deg from the frame) need multi-patch.

### Does it help near-singular / singular stress evaluation?

`bem_demo.py` is a scalar analogue: double-layer potential (displacement-like) and its gradient (stress-like,
hypersingular kernel 1/r^3) of a smooth tapered density sin(pi u) sin(pi v) on a cylindrical fault patch
(R = 10 km, 60 deg x 10 km, exact NURBS). Compared:
- **spline**: exact geometry + smooth density, polar coordinates about the closest parameter point with a sinh map in
  the radius (24 x 24 Gauss per sub-triangle), checked against 120 x 120.
- **facets**: flat triangles (h ~ 1.2 km, and h/4), constant density per element, analytic solid angle and
  analytic gradient (the cutde-style setup).

Relative errors vs reference (`bem_demo.out`), point at distance d off the surface:

| site | d | potential: spline / facets | gradient: spline / facets h / facets h/4 |
|---|---|---|---|
| above a node | 1 m | 2e-11 / 2e-2 | 5e-6 / 0.14 / 0.03 |
| near an edge | 1 m | 2e-11 / **1.8** (wrong side) | 5e-6 / 0.97 / **8.6** |
| near an edge | 10 m | 3e-13 / 1.8 | 6e-9 / 3.0 / 0.77 |
| centroid | 1 m | 1e-11 / 1.8 | 5e-6 / 0.17 / 0.17 |
| any | 1000 m | 1e-14 / 2e-3 to 8e-3 | 1e-14 / 4e-3 to 1e-2 / 3e-4 to 6e-4 |

What this shows:
1. With smooth geometry **and** a smooth density, near-surface evaluation is a solved quadrature problem: polar + sinh
   around the closest point gives ~1e-6 at 1 m from a 10 km fault with modest point counts. The spline gives that
   closest point, the true normal and the Jacobian exactly, which is what these schemes need.
2. Facets fail in two separate ways. Geometry: closer than the sagitta h^2/8R (19 m here) on the convex side, points
   fall on the wrong side of the facet and the displacement-like field jumps by the full discontinuity. Density:
   piecewise-constant slip puts a line singularity on every element edge, so the stress-like field near any edge is
   wrong by O(1) and **refining makes it worse at a fixed point** (8.6 with h/4), because an edge just moves closer.
3. The second failure is the one that matters for stress, and it comes from the slip basis, not the geometry.
   A spline surface alone, with cutde's constant-slip TDEs on top, does not remove it.
4. Offset-surface ("circumscribed surface") evaluation + extrapolation is the same idea as QBX: it needs the field to
   be smooth up to the surface from one side. That holds for smooth slip on a smooth (G1) surface, and fails near
   facet edges and kinks. The spline makes the offset surface and normals well defined; smooth slip makes the
   extrapolation valid. At d ~ h even facets are ~1% accurate here, so a cheap middle path is: evaluate at d >= h along the spline normal and
   extrapolate, but with constant slip the limit you extrapolate to is still the facet one.

Physical singularities stay whatever the basis: fault tips/edges with non-zero slip, and intersection lines where slip
is discontinuous between faults.

### Verdict (part 1)
- Representing faults as splines: **easy and exact for trace faults** (already B-splines inside OCC), **easy as an
  approximation for gridded and point-cloud faults**, **hard for irregular outlines and junctions** (trimming).
- Better near-fault stress: needs a **full isogeometric BEM** (smooth slip basis, collocation at Greville points,
  hypersingular quadrature, trimmed patches, and a half-space kernel or a meshed free surface, which cutde gives you
  for free with TDEs). That is a research-code project of weeks to months, and the network case is not solved in general.

### Recommendations (part 1)
1. Cheap and useful now: a `faultmesher.spline` module (the `Surf` prototype) giving exact closest point, normals,
   curvature and offset surfaces per fault, plus an export of control nets (npz/json). Use it for evaluating stress at
   offsets along the true normal, for curvature-driven mesh size, and for second-order (curved) gmsh meshes.
2. If near-fault stress quality is the goal, the bigger win per effort is a **smooth slip basis** before smooth geometry:
   linear or higher-order slip on triangles with numerical near-singular quadrature (tectosaur moved away from
   constant-slip elements, per its author's slides; I have not checked its basis), keeping
   the triangle mesh. Spline geometry can then be added under it.
3. Full IGABEM only for a single-patch, untrimmed study fault (e.g. one trace fault) as a benchmark, not as the
   general faultmesher path.

## 2. Rupture fields and animations

### How the Thesis did it (`tesis/presentation/codes`)
- `1_slip_distribution.py`: von Karman lognormal slip on a regular strike x dip grid (dense covariance, Hurst 0.99),
  interpolated in map view onto the Delaunay mesh of the Alpine fault point cloud.
- `2_rupture.py`: t0 = straight-line (3D Euclidean) distance from the max-slip cell / vr; fixed rise time; cosine ramp;
  a python double loop fills slip(cell, t); **300 full `.vtu` files** (353 MB), rendered with ParaView state files.
- Not general: Euclidean distance cuts through rock (wrong for curved or multi-fault ruptures), map-view interpolation
  fails on steep faults, and every frame repeats the geometry.

### Prototype (`rupture.py`, `rtest.py`, `rup.gif`)
- `arrival(mesh, hypo, vr, jump, delay, ring)`: arrival times as shortest paths **along the faults** (scipy Dijkstra on
  the mesh graph). Second-ring links cut the graph-metric excess from 5.2% (max 9.7%) to 0.8% (max 1.7%) on a plane.
  vr can vary per node. Faults that share nodes (conform) are crossed naturally; `jump` links nodes of different faults
  within a distance, with an optional delay, so jumps across gaps are an explicit physical knob. Example 2's splay is
  1.15 km from the main fault: unreachable without a jump, reached at 5.3 s with `jump=1500, delay=0.5`.
- Source time functions (boxcar, triangle, cosine), slip and slip rate analytic: `slip_at(t, t0, tr, D)`.
- The whole history is three point fields `t0, tr, D` (+ rake). One static file (436 kB for 5.4k nodes) replaces the
  frame series; any frame is computed on the fly.
- Outputs: `write_pvd` (ParaView `.pvd` + frames, 120 steps in 4 s, 39 MB) and `animate` (pyvista off-screen,
  updates one actor in place, gif works; mp4 needs `imageio-ffmpeg`, not installed in the venv).

### Verdict (part 2)
Easy and general. Everything works on any faultmesher mesh (trace, gridded, point cloud, networks), since it only needs
nodes, triangles and fault tags. The hard parts are physics choices, not code: rupture speed laws, rise-time/slip
scaling, and whether jumps are allowed.

### Proposed design
- `faultmesher/rupture.py`: `arrival`, `STF`, `slip_at`, `kinematic` (returns t0/tr/D/rake), plus a stochastic slip
  generator on the mesh (von Karman via a dense covariance up to ~5k nodes using along-fault distances; for larger
  meshes, a spectral field in the plane frame sampled at the nodes).
- I/O: static fields in the mesh file (`.vtu`/`.npz`); `write_pvd` for ParaView; optional XDMF+HDF5 (geometry
  written once) behind an extra `faultmesher[anim]` = h5py, imageio-ffmpeg.
- Viewing: `animate()` for movies, and in catviewer a fault-mesh layer whose time slider/play loop recomputes slip
  rate from t0/tr/D (catviewer already has `animate` and a play loop for catalogs), so ruptures and seismicity can
  play on one clock.
- CLI: `faultmesher rupture config.yaml --hypo x y z --vr 2800 --tr 1.5 --gif out.gif`.

## References (not read; listed as pointers only)
- Simpson, Bordas et al., IGABEM for 2D elastostatics: https://ar5iv.arxiv.org/html/1302.5305
- Peng et al., dual IGABEM for cracks: https://orbilu.uni.lu/bitstream/10993/27806/1/dual_igabem4.pdf ; 3D thesis https://orca.cardiff.ac.uk/id/eprint/92543/1/2016PengXPhD.pdf
- Beer et al., trimmed NURBS in BEM: https://www.arxiv.org/abs/1406.3499 ; Marussig et al.: https://arxiv.org/pdf/1603.09660
- Peng & Lian 2022, near-singular integration on distorted/trimmed NURBS: https://www.techscience.com/CMES/v130n1/45716/html
- Thompson (tectosaur), near-field integration and critique of constant-slip elements: https://central.scec.org/node/5229
- QBX overview: https://arxiv.org/pdf/2504.13809

## 3. Meshing that makes singular/near-singular schemes cheaper (2026-12-12, `mesh_cost.py`, `mesh_cost.out`)

The test integral is a 1/r^3 (stress-like) kernel over one triangle of area 1, with the target at height d.
- **Generic adaptive subdivision** (7-pt vs 3-pt, tol 1e-6): about 5.6k kernel calls at d/h = 1, 145k at 0.2, 434k at
  0.05 and 780k at 0.01 for an equilateral triangle. Aspect 10 costs 1.3-2.8x more, aspect 30 3-8x more.
- **Singularity-aware polar + sinh** about the projection point: a fixed 768 calls, 1e-7 to 1e-5 relative error on
  equilateral and right-isosceles triangles. On slivers it breaks down (aspect 10: 1e-2 to 1e-1). Near an edge
  (projection 2% of h inside it) it gives 2e-2 even on good triangles unless the angular direction is also split.
- **Near-field reuse:** on a 20 x 10 km planar fault with h = 500 m, a structured right-triangle grid has 84k
  near-field pairs (centroids within 3h) but only **118 distinct up to translation**. The gmsh unstructured mesh has
  137k pairs, **all distinct**. Kelvin and half-space kernels are translation invariant along strike (only along strike
  for the half-space), so a structured planar mesh needs each near-field integral computed once. The far field then
  becomes block-Toeplitz, so FFT matvecs also apply.

What this means for faultmesher meshing, best first:
1. **Element quality is the cheapest win.** Every scheme gets slower or less accurate with slivers. Fault junctions
   (conform) and tips are where slivers appear. A hard quality target (aspect or min angle) plus a report per fault
   would directly bound quadrature cost.
2. **Structured (mapped) meshes for planar and ruled faults.** gmsh transfinite meshing works on 4-sided surfaces,
   which is what every trace fault is. Planar segments give exact translation reuse (118 vs 137k integrals here).
   Curved spline faults give only approximate reuse, which is still useful for tectosaur-style lookup tables indexed
   by triangle shape, since a mapped mesh has few shapes. Conformed fragments are often not 4-sided, so networks
   would need a mixed approach.
3. **Proximity-aware size field.** Cost depends on d/h. A size field with h <= c x (distance to the nearest other
   fault, and to the free surface for buried tops) keeps inter-fault targets at d/h >= O(1), where every scheme is cheap.
4. **Smooth normals and offsets** (spline normals or node-averaged ones) with smoothly graded h (neighbouring sizes
   within 2x). Offset-surface and QBX-type evaluation put centres at ~h/2 along the normal. They need those centres
   not to land closer to another element than to their own, which is again a proximity and grading condition on the
   mesh.
5. Grading toward tips and edges for the physical 1/sqrt(r) singularity, and curved order-2 elements on the exact
   surface (fewer elements for the same geometry error). These help accuracy per element more than speed.

## 4. tectosaur, QBX, and what each needs from the mesh (2026-12-12)

### tectosaur (3D), source read from github.com/tbenthompson/tectosaur, master
- Galerkin BEM with a **linear, continuous** basis: 9 dofs per triangle, 3 nodes x 3 components
  (`nearfield_op.py` reshapes the blocks to (9, 9)). Continuity constraints are in `continuity.py`.
- Hypersingular kernels are **regularized** (the `derive_semiregularized_hypersingular` notebook). Element pairs
  are split into coincident, edge-adjacent, vertex-adjacent, close-but-not-touching and far
  (`find_near_adj.split_adjacent_close`). Adjacent pairs use dedicated polar-type rules (`triangle_rules.py`: Paget
  and tanh-sinh radial rules). Close pairs use higher-order quadrature, minus a far-field correction.
  `near_threshold` is ~2-2.5 element sizes in its examples.
- Its own mesh checks (`check_for_problems.py`): slivers (a minimum internal angle for its tables), the minimum
  angle between edge-adjacent triangles (folds), and triangle-triangle intersections between near pairs. In master
  that file calls `standardize` and `edge_adj_setup` modules that are not in the repo, so those checks look stale.
- What it needs from faultmesher: **conforming meshes** where faults touch. Its singular handling is by adjacency,
  so a weld-free or non-conforming junction turns into close-but-not-touching pairs at distance ~0, which is the
  most expensive and least accurate case. It also needs no slivers, and no near-touching faults without shared
  nodes. `intersections="conform"`, `tip_tol` and the new quality report cover this.

### QBX (tectosaur2 is the 2D version; I did not find a 3D QBX in either repo)
tectosaur2's `refine_surfaces` refines panels on curvature, on user control points, and so that a panel is never
more than 2x larger than any panel within 1.2 panel lengths, **including panels of other surfaces**. Its docstring
says nearby surfaces with very different panel sizes make the integration struggle.

My 3D prototype (`qbx_demo.py`, `qbx_demo.out`) is a line QBX for the hypersingular-like normal derivative of a
Laplace double layer with smooth density on the curved spline fault. The centre is at distance r along the normal,
and the coefficients come from smooth Gauss panels.
- With 250 m panels of 8x8 points and r = 500 m, p = 8 gives 5e-8 relative error at 1 m and 10 m from the fault.
  The direct polar scheme needed exact geometry to get there.
- It needs r >= ~2 panel sizes. With r = 1 panel or 4x4 points per panel, errors are 1e-3 to 1. High p needs
  oversampling: p = 24 blows up without it.
- **Another fault inside the centre ball kills it.** With a parallel fault 300 m in front (r = 250 m), the error is
  1e6 to 1e18. At 600 m it is 5e-4.
- So the mesh requirement is element size <= ~1/3-1/4 of the distance to any other fault, graded smoothly (2:1).
  That is exactly the proximity size field below. QBX also needs smooth, high-order density and geometry: on flat
  triangles with constant slip the field is not smooth near edges, and the expansion has nothing to converge to.

### Structured meshes
Pablo's objection holds: a mapped (transfinite) mesh cannot follow arbitrary intersection lines, so it is not
compatible with conforming junctions, which tectosaur-style adjacency handling needs. The reuse gain (section 3)
only exists on planar faults without junctions. I dropped it.

### Added to faultmesher
- `SurfaceMesh.quality()` / `angles()` / `aspect()` / `gaps()` and `faultmesher run --report`. Per fault: minimum
  angle, fraction < 20 deg, aspect p95/max, grading (max size ratio of edge neighbours), and `gap_min`, the distance
  to the nearest non-touching triangle of another fault in units of element size.
- `build_surface_mesh(proximity=c, min_size=h)` / `--proximity`: element size <= c x distance to the nearest other
  trace fault (gmsh Distance + Restrict fields), and to z = 0 for buried tops, floored at `min_size`. Two parallel
  faults 400 m apart with cl = 1 km: gap_min goes from 0.4 to 1.7 with c = 0.5.

Real networks (conform, cl = 2 km, tip_tol = 500 m), without and with `proximity=0.5, min_size=250`:

| set | tris | time | min angle | grading max | faults with gap_min < 0.5 |
|---|---|---|---|---|---|
| Chile (136 faults) | 97k -> 274k | 3 s -> 128 s | 0.39 -> 3.1 deg | 12.0 -> 3.3 | 31 -> 15 |
| GEM (144 faults) | 105k -> 260k | 4 s -> 161 s | 3.2 -> 15.3 deg | 3.6 -> 1.9 | 12 -> 6 |

Caveats. Near conformed junctions the second ring of triangles is about one element from the other fault by
construction, so the share of gap < 1 does not drop (it is not a defect there). The remaining gap_min < 0.5 faults
are at the `min_size` floor, or are lifted faults. The gmsh Distance fields are slow on big networks (Sampling 100
per surface). Lower sampling or a precomputed size field would cut the time.

## 5. Making faultmesher robust, and which inputs to accept (2026-12-12)

Scripts: `probe.py` (edge cases), `loft.py` (contour lofting), `occspl.py` (spline surfaces in gmsh).

### What breaks today (`probe.py`)
| input | result |
|---|---|
| duplicate consecutive trace points | crash, `Could not create line` / bare `OpenCASCADE exception` |
| NaN in a trace | bare `OpenCASCADE exception` |
| trace shorter than cl | meshes, but with **zero-area triangles**, silently |
| trace in lon/lat by mistake | meshes a 1 m-wide fault with zero-area triangles, silently |
| self-intersecting trace, or a hairpin trace with dip | meshes a **self-intersecting surface**, silently |
| collinear point cloud | raw Qhull error |
| two identical faults with conform | clear error (good) |
| `to_yaml` with a point-cloud fault | `AttributeError` (writes trace faults only) |
| YAML raster path from another working directory | not found: paths resolve against the cwd, not the YAML file |
Also: YAML knows only `trace` and `gridded` (no point cloud, seismicity or spline kinds); `pandas` is a dependency
but unused; `scikit-image` is pulled in only for one contour call; nothing checks the final mesh (degenerate
triangles, non-manifold edges, self-intersections, orientation).

### Two prototypes that change the design
1. **Depth contours (isocurves) work.** gmsh/OCC lofts a list of 3D contours into one smooth B-spline surface
   (`addThruSections`). On a synthetic listric, curved fault: 3 contours fit within 101 m, 5 within 8.5 m and 9
   within 0.1 m. Ruled lofting (flat between contours) is worse (147 m with 5). Staggered tips (shorter deep
   contours) are fine. One contour drawn in the opposite direction **twists the surface by 1.6 km, silently**, so
   contour order and direction must be normalized before lofting. It meshes in 0.06 s and is a real OCC surface,
   so conform, tip_tol and proximity work on it unchanged.
2. **Gridded and point-cloud faults can become real OCC surfaces.** A fitted spline (`faultmesher.spline`) goes
   into gmsh as a trimmed B-spline surface (`occ.addBSplineSurface` with the outline as a parameter-space wire).
   OCC and `Surf.eval` agree to 1e-9 m, and every mesh node lies on the spline to 1e-5 m. Today these faults are
   meshed flat and lifted afterwards, which is why conform, tip_tol and proximity skip them. Going through the
   spline removes that exception: **every fault kind becomes an exact surface in gmsh**, and the spline module
   becomes the common geometry layer. To fix: the helper trim points stay as orphan nodes (remove them), and the
   raster outline must be resampled first (886 trim edges gave 66k triangles at cl = 12 km).

### Inputs worth supporting, and how each maps
| input | where it comes from | maps to |
|---|---|---|
| trace + dip + depths | GEM, national databases, OQ simpleFaultSource | existing `Fault` |
| depth contours / isocurves | Slab2 contours, interpreted fault maps, seismic interpretation | **new `ContourFault`** (loft) |
| top, intermediate and bottom edges | OQ complexFaultSource | `ContourFault` (same loft) |
| along-dip profiles / cross-sections | OQ kite faults (oq-mbtk), sections | loft in the other direction |
| trace + dip profile with depth (listric) | geology | generated contours, then loft |
| depth raster | Slab2 grids | existing `GriddedFault`, via spline into OCC |
| point cloud / seismicity | relocated catalogues, SURF | existing, via spline into OCC |
| triangulated surface (GOCAD TSurf, STL, VTK) | SCEC CFM, other community models | gmsh remeshing of discrete surfaces (`classifySurfaces` + `createGeometry`), or vertices as a cloud |
| spline JSON/npz | faultmesher itself | `addBSplineSurface` directly |
| shapefile / GeoPackage / GeoJSON tables | every database | one reader with a column map (dip, dip_dir, depths), as in the Chile and GEM test loaders |
I have not checked the exact file layouts of SCEC CFM or the oq-mbtk kite format; those rows are based on what I
know of them, to be confirmed before writing readers.

### Plan, in priority order
1. **Validate inputs** with clear messages: drop duplicate points, reject NaN, warn when coordinates look like
   lon/lat or a trace is shorter than ~2 cl, detect self-intersecting traces and surfaces, normalize contour
   direction.
2. **Check every mesh** after generation (degenerate triangles, non-manifold edges, crossing triangles of
   different faults, orientation) and fold it into `quality()`. Raise on hard errors, warn on the rest.
3. **One geometry layer:** every fault kind becomes an OCC surface (trace, contours, or a spline for
   gridded/cloud/TSurf), so conform, tip_tol and proximity apply to all.
4. **`ContourFault`** (isocurves, OQ complex edges, profiles), plus listric dip profiles on traces.
5. **Readers:** vector tables with a column map, OQ NRML, TSurf/STL. YAML gets every kind, paths relative to the
   file, a top-level CRS (so traces can be given in lon/lat), and a working `to_yaml`.
6. **Packaging:** drop pandas, make scikit-image optional or replace it, add example configs as CI smoke tests,
   and version the YAML schema.
