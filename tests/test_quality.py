import numpy as np
import pytest

import faultmesher
from faultmesher import Fault, FaultSystem, SurfaceMesh
from faultmesher.cli import main


@pytest.fixture(autouse=True)
def silence():
    prev = faultmesher.verbose
    faultmesher.verbose = False
    yield
    faultmesher.verbose = prev


def parallel(gap=400.0, cl=1000.0):
    sys_ = FaultSystem(cl=cl)
    sys_.add(Fault("a", np.array([[0, 0], [20000, 0]]), 0, -10000, 90, curve_type="polyline"))
    sys_.add(Fault("b", np.array([[5000, gap], [15000, gap]]), -1000, -8000, 90, curve_type="polyline"))
    return sys_


def test_angles_aspect_on_known_triangles():
    xyz = np.array([[0, 0, 0], [1, 0, 0], [0.5, np.sqrt(3) / 2, 0], [0, 1, 0]], float)
    m = SurfaceMesh(xyz, np.array([[0, 1, 2], [0, 1, 3]]), np.array(["x", "x"]))
    assert np.allclose(np.sort(m.angles(), 1), [[60, 60, 60], [45, 45, 90]])
    assert np.isclose(m.aspect()[0], 1.0) and m.aspect()[1] > 1


def test_quality_keys_and_gaps_single_fault():
    sys_ = FaultSystem(cl=1000)
    sys_.add(Fault("a", np.array([[0, 0], [10000, 0]]), 0, -5000, 60, curve_type="polyline"))
    q = sys_.build_surface_mesh().quality()
    assert set(q["a"]) == {"n", "min_angle", "small", "aspect_max", "aspect_p95", "grading", "gap_min"}
    assert q["a"]["gap_min"] == np.inf and q["a"]["min_angle"] > 20 and q["a"]["grading"] < 2.5


def test_gaps_skip_shared_nodes():
    sys_ = FaultSystem(cl=1000)
    sys_.add(Fault("a", np.array([[0, 0], [20000, 0]]), 0, -10000, 90, curve_type="polyline"))
    sys_.add(Fault("c", np.array([[10000, -6000], [10000, 6000]]), 0, -10000, 60, curve_type="polyline"))
    m = sys_.build_surface_mesh(intersections="conform")
    g = m.gaps()
    assert np.isfinite(g).any() and np.nanmin(g[np.isfinite(g)]) > 0.3


def test_proximity_spaces_nearby_faults():
    q0 = parallel().build_surface_mesh(intersections="none").quality()
    m = parallel().build_surface_mesh(intersections="none", proximity=0.5)
    q1 = m.quality()
    assert q0["b"]["gap_min"] < 0.6
    assert q1["b"]["gap_min"] > 1.2 and q1["a"]["gap_min"] > 1.2
    assert q1["a"]["grading"] < 2.5 and q1["a"]["min_angle"] > 20


def test_proximity_floor_and_far_faults_unchanged():
    far = parallel(gap=20000).build_surface_mesh(intersections="none")
    farp = parallel(gap=20000).build_surface_mesh(intersections="none", proximity=0.5)
    assert farp.tag_mask("a").sum() == far.tag_mask("a").sum()
    m = parallel(gap=50).build_surface_mesh(intersections="none", proximity=0.5, min_size=250)
    h = np.sqrt(2 * m.areas())
    assert h.min() > 100


def test_proximity_buried_top_refines_toward_surface():
    sys_ = FaultSystem(cl=1000)
    sys_.add(Fault("b", np.array([[0, 0], [10000, 0]]), -300, -6000, 90, curve_type="polyline"))
    m0, m1 = sys_.build_surface_mesh(), sys_.build_surface_mesh(proximity=0.5)
    top = lambda m: np.sqrt(2 * m.areas())[m.centroids()[:, 2] > -600].mean()
    assert top(m1) < 0.6 * top(m0)


def test_cli_report(tmp_path, capsys):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("cl: 1000\nfaults:\n  - name: a\n    trace: [[0, 0], [10000, 0]]\n"
                   "    top_depth: 0\n    bottom_depth: -5000\n    dip: 70\n")
    assert main(["run", str(cfg), "--report", "--proximity", "0.5"]) == 0
    out = capsys.readouterr().out
    assert "min ang" in out and "gap min" in out
