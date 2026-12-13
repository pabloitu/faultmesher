# Examples

One folder per feature. Each script is short, runs from anywhere, and writes its mesh and a figure next to itself:

```bash
python examples/trace/basic.py
```

`common.py` holds the shared bits (element size, output folder, off-screen rendering). `FM_COARSE=4` multiplies every element size by 4 (and thins the real catalogues), `FM_OUT=dir` sends outputs elsewhere, and `FM_FIG=0` skips the figures, `FM_WEB=dir` also writes each figure as a JSON scene for the browser 3D viewer; `tests/test_examples.py` runs every script that way. Input data shared by several folders is in `data/`: the Liquine-Ofqui fault traces (`lofs.shp`) and a Slab2 depth raster for South America (`depth.tif`).

| folder | script | what it shows |
|---|---|---|
| `trace/` | `basic.py` | one fault from a map trace, depth range and dip; dip side by the right-hand rule; .vtu, .msh, .npz output |
| | `curves.py` | polyline, spline and `spline_resample` on the same control points |
| | `junction.py` | a splay welded to a main fault, and a buried fault |
| `contours/` | `contours.py` | a slab lofted through depth contours read from a CSV |
| | `listric.py` | listric faults from a trace and dips varying with depth (`ContourFault.from_trace`) |
| | `profiles.py` | a fault from down-dip profiles, planar at one end and listric at the other |
| `gridded/` | `slab.py` | the Nazca slab from the Slab2 raster |
| | `trench.py` | depth smoothing and `extend_to_surface` up to the trench |
| `pointcloud/` | `frames.py` | a steep cloud meshed in map view (`frame="xy"`) and in its own plane (`frame="plane"`) |
| | `outline.py` | a non-convex `boundary` and `zmax=0` |
| `seismicity/` | `surf_workflow.py` | the SURF workflow (`seis.run`: cluster, merge, fit) on background seismicity |
| | `surfaces.py` | `seis.surfaces`: an aftershock sequence as a fixed number of bent faults |
| | `ridgecrest.py` | 2019 Ridgecrest sequence, Shelly (2020) relocations |
| | `kahramanmaras.py` | 2023 Kahramanmaras sequence, Lomax (2023) relocations |
| | `salar_grande.py` | crustal microseismicity next to the Salar Grande fault, northern Chile |
| `intersections/` | `conform.py` | crossing, T and Y junctions, `intersections="none"` against `"conform"` |
| | `tip_tol.py` | a near T-junction that crosses only at depth, fixed with `tip_tol` |
| | `lifted.py` | a point-cloud fault conformed with trace faults |
| | `lofs.py` | 75 LOFS faults from the shapefile, conformed with `tip_tol` |
| `io/` | `tables.py` | GeoJSON (also .shp, .gpkg) with GEM-style columns, reprojected (`io.read_table`) |
| | `nrml.py` | OpenQuake simple, complex and kite faults (`io.read_nrml`) |
| | `tsurf.py` | remeshing GOCAD TSurf and STL surfaces (`io.read_mesh`) |
| | `export.py` | writing and re-reading VTU, MSH, tectosaur NPZ and YAML |
| `yaml/` | `run.py` | five YAML scenes (`trace`, `two_faults`, `scene` with every inline kind, `slab`, `lofs` through `imports`), as `faultmesher run` builds them |
| `mesh/` | `sizing.py` | uniform `cl` against the `proximity` size field |
| | `quality.py` | `check()`, `quality()` and `crossings()` |
| `spline/` | `traces.py` | trace faults as exact B-spline/NURBS patches, control nets, JSON output |
| | `clouds.py` | a trimmed spline fitted to a noisy cloud (`spline.fit_points`) |
| `gallery/` | `run.py` | six larger scenarios, the montage in the top-level README |

The seismicity examples need `pip install -e ".[seis]"`, the shapefile ones `".[io]"`. The SURF port follows Alongi et al. (2025), SRL, https://doi.org/10.1785/0220250126, code at https://code.usgs.gov/esc/surf. Catalogue sources and licences are in each script's docstring.
