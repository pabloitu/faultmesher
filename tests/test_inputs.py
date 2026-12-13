import json
import sqlite3
import struct
import warnings

import numpy as np
import pytest

import faultmesher
from faultmesher import Fault, FaultSystem, PointCloudFault, SurfaceMesh, io, spline
from faultmesher.contour import ContourFault, orient, read_contours
from faultmesher.cli import main


@pytest.fixture(autouse=True)
def silence():
    prev = faultmesher.verbose
    faultmesher.verbose = False
    yield
    faultmesher.verbose = prev


def mesh(*fs, cl=1000.0, **kw):
    s = FaultSystem(cl=cl)
    for f in fs:
        s.add(f)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return s.build_surface_mesh(**kw)


ARC = np.c_[np.linspace(0, 20000, 25), 1500 * np.sin(np.linspace(0, np.pi, 25))]


def listric(name="L"):
    return ContourFault.from_trace(name, ARC, [0, -4000, -12000], [70, 45, 20])


# validation
def test_repeated_vertices_dropped_with_warning():
    with pytest.warns(RuntimeWarning, match="repeated"):
        f = Fault("a", [[0, 0], [5000, 0], [5000, 0], [9000, 1000]], 0, -5000, 60, curve_type="polyline")
    assert len(f.trace) == 3
    assert mesh(f).check()["degenerate"] == 0


@pytest.mark.parametrize("tr, msg", [([[0, 0], [np.nan, 1], [5, 5]], "NaN"),
                                     ([[0, 0], [0, 0]], "2 distinct"),
                                     ([[0, 0], [1e4, 0], [5e3, 3e3], [5e3, -3e3]], "crosses itself")])
def test_bad_traces_raise_clear_errors(tr, msg):
    with pytest.raises(ValueError, match=msg):
        Fault("a", tr, 0, -5000, 90)


def test_lonlat_trace_warns():
    with pytest.warns(RuntimeWarning, match="lon/lat"):
        Fault("a", [[-71.0, -33.0], [-70.5, -32.0]], 0, -15000, 60)


def test_short_trace_meshes_without_degenerate_triangles():
    m = mesh(Fault("a", [[0, 0], [200, 0]], 0, -5000, 60))
    assert m.check()["degenerate"] == 0 and m.angles().min() > 20


@pytest.mark.parametrize("pts, msg", [(np.c_[np.linspace(0, 1e4, 50), np.zeros(50), np.zeros(50)], "collinear"),
                                      (np.c_[np.zeros(40), np.linspace(0, 1e4, 40), -np.repeat(np.arange(4), 10) * 1e3],
                                       "near-vertical")])
def test_bad_clouds_raise_clear_errors(pts, msg):
    with pytest.raises(ValueError, match=msg):
        PointCloudFault("p", pts)


# mesh checks
def test_check_detects_defects():
    xyz = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.2, 0.2, -1], [0.2, 0.2, 1], [0.9, 0.9, 0], [2, 2, 2],
                    [0.5, 0, 0]], float)
    ien = np.array([[0, 1, 2], [3, 4, 5], [0, 1, 7]])
    m = SurfaceMesh(xyz, ien, np.array(["a", "b", "a"], dtype=object))
    c = m.check(conformed=True)
    assert c["fault_crossings"] == 1 and c["orphan_nodes"] == 1 and c["degenerate"] == 1
    assert m.check(conformed=False)["fault_crossings"] == 0


def test_check_flags_overlapping_hairpin():
    f = Fault("a", [[0, 0], [10000, 0], [0, 500]], 0, -5000, 45, curve_type="polyline")
    c = mesh(f).check()
    assert c["nonmanifold_edges"] + c["self_crossings"] + c["flipped"] > 0


def test_conform_has_no_crossings():
    m = mesh(Fault("a", [[0, 0], [20000, 0]], 0, -10000, 90, curve_type="polyline"),
             Fault("c", [[10000, -6000], [10000, 6000]], 0, -10000, 60, curve_type="polyline"),
             intersections="conform")
    assert m.check(conformed=True)["fault_crossings"] == 0
    none = mesh(Fault("a", [[0, 0], [20000, 0]], 0, -10000, 90, curve_type="polyline"),
                Fault("c", [[10000, -6000], [10000, 6000]], 0, -10000, 60, curve_type="polyline"),
                intersections="none")
    assert none.check(conformed=True)["fault_crossings"] > 0


# contours
def test_orient_fixes_order_and_direction():
    f = listric()
    cs = [c.copy() for c in f.contours]
    cs[3] = cs[3][::-1]
    cs = [cs[i] for i in np.random.default_rng(0).permutation(len(cs))]
    for a, b in zip(orient(cs), f.contours):
        assert np.allclose(a, b)


def test_listric_geometry_and_mesh():
    f = listric()
    z = np.array([c[0, 2] for c in f.contours])
    assert np.isclose(z[0], 0) and np.isclose(z[-1], -12000)
    m = mesh(f, cl=800)
    q = m.quality()["L"]
    assert m.check() == dict.fromkeys(m.check(), 0) and q["min_angle"] > 20
    off = np.linalg.norm(f.contours[-1][12, :2] - f.contours[0][12, :2])
    cot = lambda d: 1 / np.tan(np.radians(d))
    zz = np.linspace(0, 12000, 2001)
    dip = np.interp(zz, [0, 4000, 12000], [70, 45, 20])
    assert np.isclose(off, np.trapezoid(cot(dip), zz), rtol=0.02)


def test_contours_conform_with_trace_fault():
    m = mesh(listric(), Fault("X", [[10000, -8000], [10000, 6000]], 0, -15000, 80, curve_type="polyline"),
             cl=1000, intersections="conform")
    assert m.check(conformed=True)["fault_crossings"] == 0
    assert np.isfinite(m.gaps()).any()


def test_contour_spline_fit_and_mesh_agree():
    f = listric()
    s = spline.fit(f)
    assert s.err["max"] < 20
    assert s.distance(mesh(f, cl=600).xyz).max() < 60


def test_contours_from_file(tmp_path):
    f = listric()
    rows = np.vstack([np.c_[np.full(len(c), i), c] for i, c in enumerate(f.contours)])
    p = tmp_path / "c.csv"
    np.savetxt(p, rows, delimiter=",", header="id,x,y,z", comments="")
    g = ContourFault("g", str(p))
    assert len(g.contours) == len(f.contours) and np.allclose(g.contours[2], f.contours[2])
    assert len(read_contours(str(p))) == len(f.contours)


def test_contour_validation():
    with pytest.raises(ValueError, match="at least 2 contours"):
        ContourFault("c", [np.zeros((3, 3))])
    with pytest.raises(ValueError, match="decrease"):
        ContourFault.from_trace("c", ARC, [0, -5000, -3000], [60, 50, 40])


# readers
def write_geojson(p, feats):
    p.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": pr, "geometry": {"type": "LineString", "coordinates": c}}
        for c, pr in feats]}))


def test_read_table_geojson_dip_dir_and_units(tmp_path):
    p = tmp_path / "f.geojson"
    write_geojson(p, [([[-71.0, -33.0], [-71.0, -32.8]], {"fault_name": "A", "average_dip": "(60,50,70)",
                                                          "dip_dir": "W", "usd": 0, "lsd": 15}),
                      ([[-70.6, -33.0], [-70.6, -32.8]], {"fault_name": "B", "dip": 45, "dip_dir": 90})])
    a, b = io.read_table(p, out_crs="EPSG:32719")
    assert a.name == "A" and a.dip == 60 and a.bottom_depth == -15000 and a.top_depth == 0
    assert a.dip_direction()[0] < 0 and b.dip_direction()[0] > 0
    assert np.ptp(a.trace[:, 1]) > 20000


def test_read_table_shapefile(tmp_path):
    shapefile = pytest.importorskip("shapefile")
    w = shapefile.Writer(str(tmp_path / "f"), shapeType=shapefile.POLYLINE)
    w.field("name", "C")
    w.field("dip", "N", decimal=1)
    w.line([[[-71.0, -33.0], [-71.0, -32.7]], [[-70.0, -33.0], [-70.0, -32.7]]])
    w.record("multi", 70)
    w.close()
    fs = io.read_table(tmp_path / "f.shp", out_crs="EPSG:32719")
    assert [f.name for f in fs] == ["multi", "multi_1"] and fs[0].dip == 70


def test_read_table_geopackage(tmp_path):
    from shapely import wkb
    from shapely.geometry import LineString
    p = tmp_path / "f.gpkg"
    con = sqlite3.connect(p)
    con.execute("CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT)")
    con.execute("INSERT INTO gpkg_geometry_columns VALUES ('faults', 'geom')")
    con.execute("CREATE TABLE faults (fid INTEGER, name TEXT, dip REAL, geom BLOB)")
    g = wkb.dumps(LineString([(-71.0, -33.0), (-70.8, -32.8)]))
    blob = b"GP" + bytes([0, 0]) + struct.pack("<i", 4326) + g
    con.execute("INSERT INTO faults VALUES (1, 'gp', 80, ?)", (blob,))
    con.commit()
    con.close()
    (f,) = io.read_table(p, out_crs="EPSG:32719")
    assert f.name == "gp" and f.dip == 80


NRML = """<?xml version="1.0" encoding="utf-8"?>
<nrml xmlns="http://openquake.org/xmlns/nrml/0.5" xmlns:gml="http://www.opengis.net/gml">
<sourceModel name="m">
 <simpleFaultSource id="1" name="Simple One">
  <simpleFaultGeometry><gml:LineString><gml:posList>-71.0 -33.0 -70.9 -32.8</gml:posList></gml:LineString>
   <dip>50</dip><upperSeismoDepth>2</upperSeismoDepth><lowerSeismoDepth>18</lowerSeismoDepth></simpleFaultGeometry>
 </simpleFaultSource>
 <complexFaultSource id="2" name="Interface">
  <complexFaultGeometry>
   <faultTopEdge><gml:LineString><gml:posList>-72.0 -34.0 5 -72.0 -33.0 5</gml:posList></gml:LineString></faultTopEdge>
   <intermediateEdge><gml:LineString><gml:posList>-71.7 -34.0 20 -71.7 -33.0 22</gml:posList></gml:LineString></intermediateEdge>
   <faultBottomEdge><gml:LineString><gml:posList>-71.3 -34.0 45 -71.3 -33.0 45</gml:posList></gml:LineString></faultBottomEdge>
  </complexFaultGeometry>
 </complexFaultSource>
</sourceModel>
<geometryModel name="g"><section id="7"><kiteSurface>
  <profile><gml:LineString><gml:posList>-70.0 -33.0 0 -69.98 -33.0 10</gml:posList></gml:LineString></profile>
  <profile><gml:LineString><gml:posList>-70.0 -32.9 0 -69.98 -32.9 10</gml:posList></gml:LineString></profile>
</kiteSurface></section></geometryModel>
</nrml>"""


def test_read_nrml_all_geometries(tmp_path):
    p = tmp_path / "m.xml"
    p.write_text(NRML)
    a, b, c = io.read_nrml(p, "EPSG:32719")
    assert isinstance(a, Fault) and a.name == "Simple_One" and a.top_depth == -2000 and a.dip == 50
    assert isinstance(b, ContourFault) and len(b.contours) == 3 and b.contours[-1][0, 2] == -45000
    assert isinstance(c, ContourFault) and len(c.contours) == 2
    m = mesh(a, b, c, cl=4000)
    assert m.check() == dict.fromkeys(m.check(), 0)


def tsurf_bowl(tmp_path):
    u, v = np.meshgrid(np.linspace(0, 20000, 21), np.linspace(0, 10000, 11), indexing="ij")
    x, z = u.ravel(), -v.ravel()
    y = 800 * np.sin(x / 20000 * np.pi) + 0.15 * z
    k = np.arange(len(x)).reshape(u.shape)
    a, b, c, d = k[:-1, :-1].ravel(), k[1:, :-1].ravel(), k[1:, 1:].ravel(), k[:-1, 1:].ravel()
    tri = np.r_[np.c_[a, b, c], np.c_[a, c, d]]
    p = tmp_path / "s.ts"
    io.write_tsurf(p, [("bowl", np.c_[x, y, z], tri), ("flat", np.c_[x, y + 5000, z], tri)])
    return p, np.c_[x, y, z]


def test_read_tsurf_and_remesh(tmp_path):
    p, xyz = tsurf_bowl(tmp_path)
    names = [n for n, _, _ in io.read_tsurf(p)]
    assert names == ["bowl", "flat"]
    bowl, flat = io.read_mesh(p)
    m = mesh(bowl, cl=1000)
    assert m.check() == dict.fromkeys(m.check(), 0)
    area = m.areas().sum()
    assert np.isclose(area, 20000 * 10000 * np.hypot(1, 0.15), rtol=0.05)


def test_read_mesh_meshio_formats(tmp_path):
    import meshio
    p, xyz = tsurf_bowl(tmp_path)
    (_, x, t), _ = io.read_tsurf(p)
    meshio.write(tmp_path / "s.stl", meshio.Mesh(x, [("triangle", t)]))
    (f,) = io.read_mesh(tmp_path / "s.stl", name="stl")
    assert f.name == "stl" and len(f.points) == len(x)


# yaml
def test_yaml_all_kinds_round_trip(tmp_path):
    (tmp_path / "data").mkdir()
    rows = np.vstack([np.c_[np.full(len(c), i), c] for i, c in enumerate(listric().contours)])
    np.savetxt(tmp_path / "data" / "c.csv", rows, delimiter=",")
    pts = np.random.default_rng(0).uniform(0, 1, (200, 3)) * [20000, 0, -10000] + [0, 30000, 0]
    pts[:, 1] += 500 * np.sin(pts[:, 0] / 20000 * np.pi)
    np.savetxt(tmp_path / "data" / "p.csv", pts, delimiter=",")
    write_geojson(tmp_path / "data" / "t.geojson", [([[-71.0, -33.0], [-71.0, -32.8]], {"name": "imp", "dip": 70})])
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        "version: 1\ncl: 1500\ncrs: {in: EPSG:32719, out: EPSG:32719}\nfaults:\n"
        "  - {name: t, trace: [[0, -10000], [20000, -10000]], top_depth: 0, bottom_depth: -8000, dip: 60}\n"
        "  - {kind: contours, name: c, contours: data/c.csv}\n"
        "  - {kind: listric, name: l, trace: [[0, 60000], [20000, 60000]], depths: [0, -8000], dips: [60, 30]}\n"
        "  - {kind: pointcloud, name: p, points: data/p.csv, frame: plane}\n"
        "imports:\n  - {file: data/t.geojson, in_crs: EPSG:4326}\n")
    s = FaultSystem.from_yaml(cfg)
    assert [f.name for f in s.faults] == ["t", "c", "l", "p", "imp"]
    out = tmp_path / "out.yaml"
    s.to_yaml(out)
    s2 = FaultSystem.from_yaml(out)
    assert [type(f).__name__ for f in s2.faults] == ["Fault", "ContourFault", "ContourFault", "PointCloudFault",
                                                    "Fault"]
    assert np.allclose(s2.faults[3].points, s.faults[3].points)
    assert np.allclose(s2.faults[2].contours[3], s.faults[2].contours[3])


def test_yaml_errors(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("cl: 1000\nfaults:\n  - {kind: banana, name: x}\n")
    with pytest.raises(ValueError, match="unknown kind"):
        FaultSystem.from_yaml(cfg)
    cfg.write_text("cl: 1000\nversion: 3\nfaults:\n  - {name: t, trace: [[0, 0], [1, 1]], top_depth: 0, bottom_depth: -1}\n")
    with pytest.raises(ValueError, match="version"):
        FaultSystem.from_yaml(cfg)
    cfg.write_text("cl: 1000\nimports:\n  - {file: m.xml}\n")
    with pytest.raises(ValueError, match="crs.out"):
        FaultSystem.from_yaml(cfg)


def test_cli_run_on_yaml_with_imports(tmp_path):
    p = tmp_path / "m.xml"
    p.write_text(NRML)
    cfg = tmp_path / "c.yaml"
    cfg.write_text("cl: 4000\ncrs: {in: EPSG:4326, out: EPSG:32719}\nimports:\n  - {file: m.xml}\n")
    assert main(["run", str(cfg), "-q", "--report"]) == 0
    assert (tmp_path / "c.vtu").is_file()


def test_read_nrml_kite_fault_source(tmp_path):
    p = tmp_path / "k.xml"
    p.write_text('<nrml xmlns="http://openquake.org/xmlns/nrml/0.5" xmlns:gml="http://www.opengis.net/gml">'
                 '<sourceModel name="m"><kiteFaultSource id="k" name="kite"><kiteSurface>'
                 '<profile><gml:LineString><gml:posList>-70.0 -33.0 0 -69.98 -33.0 10</gml:posList>'
                 '</gml:LineString></profile><profile><gml:LineString><gml:posList>-70.0 -32.9 0 -69.98 -32.9 10'
                 '</gml:posList></gml:LineString></profile></kiteSurface></kiteFaultSource></sourceModel></nrml>')
    (f,) = io.read_nrml(p, "EPSG:32719")
    assert isinstance(f, ContourFault) and f.name == "kite" and len(f.contours) == 2
