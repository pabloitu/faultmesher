import json
import os

import numpy as np
import pytest

import faultmesher
from faultmesher import Fault, FaultSystem, GriddedFault, PointCloudFault, spline
from faultmesher.cli import main

TIFF = os.path.join(os.path.dirname(__file__), "..", "examples", "data", "depth.tif")
TRACE = np.array([[0, 0], [3000, 500], [6000, 0], [9000, 1000]], float)


@pytest.fixture(autouse=True)
def silence():
    prev = faultmesher.verbose
    faultmesher.verbose = False
    yield
    faultmesher.verbose = prev


def bent(n=1500, dip=88.0, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    s, d = rng.uniform(0, 20000, n), rng.uniform(0, 12000, n)
    b = np.radians(dip)
    sv, dv = np.array([0, 1, 0.]), np.array([np.cos(b), 0, -np.sin(b)])
    nv = np.cross(sv, dv)
    w = 1000 * np.sin(s / 20000 * np.pi)
    p = s[:, None] * sv + d[:, None] * dv + w[:, None] * nv
    return p + rng.normal(scale=noise, size=p.shape) if noise else p


# trace faults
@pytest.mark.parametrize("ct", ["spline", "polyline"])
def test_trace_default_is_exact_mesh_surface(ct):
    f = Fault("f", TRACE, 0, -3000, 70, curve_type=ct)
    sys_ = FaultSystem(cl=300)
    sys_.add(f)
    m = sys_.build_surface_mesh()
    s = spline.fit(f)
    assert s.q == 1 and s.p == (3 if ct == "spline" else 1)
    assert s.err["max"] < 1e-6
    assert s.distance(m.xyz).max() < 1e-6


def test_polyline_smoothing_error_grows_with_fewer_points():
    f = Fault("f", TRACE, 0, -3000, 70, curve_type="polyline")
    e6 = spline.fit(f, degree=3, n_ctrl=6).err
    e4 = spline.fit(f, degree=3, n_ctrl=4).err
    assert 0 < e6["rms"] < e4["rms"]
    assert e4["max"] < 500


def test_trace_normal_matches_dip():
    f = Fault("f", np.array([[0, 0], [10000, 0]]), 0, -5000, 60, curve_type="polyline")
    n = spline.fit(f).normals([0.3], [0.6])[0]
    assert np.isclose(abs(n[2]), np.cos(np.radians(60)), atol=1e-9)


def test_n_ctrl_must_exceed_degree():
    with pytest.raises(ValueError):
        spline.fit(Fault("f", TRACE, curve_type="spline"), n_ctrl=3)
    with pytest.raises(ValueError):
        spline.fit_points(bent(), n_ctrl=3)


# point clouds
@pytest.mark.parametrize("dip", [88.0, 40.0])
def test_cloud_plane_frame_recovers_surface(dip):
    p = bent(dip=dip)
    s = spline.fit(PointCloudFault("pc", p, frame="plane"), n_ctrl=8)
    assert s.err["rms"] < 5 and s.err["n"] == len(p)
    assert s.trim is not None and s.trim.min() >= -1e-9 and s.trim.max() <= 1 + 1e-9
    xyz, ien, uv = s.tessellate(30)
    assert len(ien) > 1000
    assert np.median(spline.fit_points(p, n_ctrl=12).distance(xyz)) < 10


def test_cloud_noise_is_smoothed():
    true = bent(noise=0.0, seed=1)
    s = spline.fit(PointCloudFault("pc", bent(noise=150.0, seed=1), frame="plane"), n_ctrl=6)
    assert np.median(s.distance(true)) < 60


def test_nurbs_kind_same_surface():
    pc = PointCloudFault("pc", bent(), frame="plane")
    b, n = spline.fit(pc), spline.fit(pc, kind="nurbs")
    assert not b.rational and n.rational and np.all(n.w == 1)
    u, v = np.random.default_rng(0).uniform(0, 1, (2, 20))
    assert np.allclose(b.eval(u, v), n.eval(u, v))
    with pytest.raises(ValueError):
        spline.fit(pc, kind="tspline")


def test_rational_eval_exact_circle():
    a = np.pi / 4
    ring = np.array([[np.cos(-a), np.sin(-a)], [1 / np.cos(a), 0], [np.cos(a), np.sin(a)]])
    P = np.stack([np.c_[ring, np.zeros(3)], np.c_[ring, -np.ones(3)]], 1)
    w = np.array([[1, 1], [np.cos(a)] * 2, [1, 1]])
    s = spline.Surf([0, 0, 0, 1, 1, 1], [0, 0, 1, 1], 2, 1, P, w)
    S = s.eval(np.linspace(0, 1, 11), np.full(11, 0.5))
    assert np.allclose(np.hypot(S[:, 0], S[:, 1]), 1, atol=1e-12)


def test_bad_control_net():
    with pytest.raises(ValueError):
        spline.Surf([0, 0, 1, 1], [0, 0, 1, 1], 1, 1, np.zeros((3, 2, 3)))


# io
@pytest.mark.parametrize("ext", [".json", ".npz"])
def test_write_read_round_trip(tmp_path, ext):
    pc = PointCloudFault("pc", bent(), frame="plane")
    surfs = {"pc": spline.fit(pc, kind="nurbs"), "f": spline.fit(Fault("f", TRACE))}
    r = spline.read(spline.write(surfs, tmp_path / f"s{ext}"))
    assert set(r) == {"pc", "f"}
    u, v = np.random.default_rng(1).uniform(0, 1, (2, 10))
    for k, s in surfs.items():
        assert np.allclose(r[k].eval(u, v), s.eval(u, v))
        assert r[k].rational == s.rational and r[k].err["rms"] == s.err["rms"]
    assert np.allclose(r["pc"].trim, surfs["pc"].trim) and r["f"].trim is None


def test_write_unknown_format(tmp_path):
    with pytest.raises(ValueError):
        spline.write([spline.fit(Fault("f", TRACE))], tmp_path / "s.txt")


# systems and cli
def test_system_to_splines():
    sys_ = FaultSystem(cl=1000)
    sys_.add(Fault("a", TRACE))
    sys_.add(PointCloudFault("b", bent(), frame="plane"))
    out = sys_.to_splines(kind="nurbs")
    assert set(out) == {"a", "b"} and all(s.rational for s in out.values())
    assert out["a"].to_pyvista(10).n_cells > 0


def test_cli_splines(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("cl: 500\nfaults:\n  - name: a\n    trace: [[0, 0], [5000, 0], [9000, 1500]]\n"
                   "    dip: 60\n    top_depth: 0\n    bottom_depth: -5000\n")
    assert main(["splines", str(cfg), "--kind", "nurbs", "--vtk", str(tmp_path / "s.vtp")]) == 0
    d = json.loads((tmp_path / "c_splines.json").read_text())
    assert d["surfaces"][0]["kind"] == "nurbs" and "weights" in d["surfaces"][0]
    assert (tmp_path / "s.vtp").is_file()


@pytest.mark.skipif(not os.path.isfile(TIFF), reason="example TIFF not present")
def test_gridded_fit():
    g = GriddedFault(name="slab", source=TIFF, in_crs="EPSG:4326", out_crs="EPSG:32719",
                     max_depth=-70000, depth_units="km", bbox=((-74, -70), (-30, -25)))
    s = spline.fit(g, n_ctrl=12)
    assert s.err["n"] > 100 and s.err["rms"] < 200
    xyz, ien, _ = s.tessellate(40)
    assert len(ien) > 100 and xyz[:, 2].min() > -80000 and xyz[:, 2].max() < 5000
