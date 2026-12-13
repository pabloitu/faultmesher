"""Conforming intersections with point-cloud, fitted and gridded faults.

These faults are built flat and lifted after meshing; with "conform" they
are rebuilt as filled OCC surfaces, cut against the others, and their
nodes lifted back onto the exact surface.
"""
import os

import numpy as np
import pytest

import faultmesher
from faultmesher import Fault, FaultSystem, GriddedFault, PointCloudFault, mesh_surface, seis
from test_conform import edges, min_angle, pierce

TIFF = os.path.join(os.path.dirname(__file__), "..", "examples", "data", "depth.tif")


@pytest.fixture(autouse=True)
def silence():
    prev = faultmesher.verbose
    faultmesher.verbose = False
    yield
    faultmesher.verbose = prev


def shared(m, a, b):
    eb = set(map(tuple, edges(m.ien[m.tag_mask(b)])))
    sh = np.array([x for x in map(tuple, edges(m.ien[m.tag_mask(a)])) if x in eb], dtype=int).reshape(-1, 2)
    return np.linalg.norm(m.xyz[sh[:, 0]] - m.xyz[sh[:, 1]], axis=1).sum()


def check(m, a, b):
    ia, ib = m.ien[m.tag_mask(a)], m.ien[m.tag_mask(b)]
    return pierce(m.xyz, edges(ia), ib) + pierce(m.xyz, edges(ib), ia), shared(m, a, b)


def bent(n=60, amp=800.0, dip=80.0, shift=(0.0, 0.0)):
    s, d = np.meshgrid(np.linspace(-10000, 10000, n), np.linspace(0, 12000, n // 3))
    s, d = s.ravel(), d.ravel()
    b = np.radians(dip)
    x = d * np.cos(b) + amp * np.sin(s / 10000 * np.pi / 2)
    return np.c_[x + shift[0], s + shift[1], -d * np.sin(b)]


def test_point_cloud_crosses_trace_fault():
    pc = PointCloudFault(name="P", points=bent(), frame="plane")
    tr = Fault(name="T", trace=np.array([[-6000, 0], [6000, 0]]), top_depth=0, bottom_depth=-10000,
               curve_type="polyline")
    m0 = mesh_surface(FaultSystem(cl=500, faults=[pc, tr]), intersections="none")
    m = mesh_surface(FaultSystem(cl=500, faults=[pc, tr]), intersections="conform")
    assert check(m0, "P", "T")[0] > 0
    p, s = check(m, "P", "T")
    assert p == 0 and s == pytest.approx(10000, rel=0.05)
    assert min_angle(m.xyz, m.ien) > 15
    c, R = pc.frame
    q = m.xyz[np.unique(m.ien[m.tag_mask("P")])]
    uvw = (q - c) @ R.T
    from faultmesher.pointcloud import sample_z
    w = sample_z((pc.points - c) @ R.T, uvw[:, :2])
    assert np.median(np.abs(uvw[:, 2] - w)) < 1.0


def test_two_fitted_faults_cross():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(0)
    a = bent(n=90, amp=500, dip=85) + rng.normal(scale=100, size=(2700, 3))
    r = np.radians(60)
    b = bent(n=90, amp=0, dip=88) @ np.array([[np.cos(r), np.sin(r), 0], [-np.sin(r), np.cos(r), 0], [0, 0, 1]])
    b += rng.normal(scale=100, size=b.shape)
    fa = seis.fit(a, n_iter=1, seed=0, zmin=-10000)
    fb = seis.fit(b, n_iter=1, seed=0, zmin=-10000)
    sys_ = FaultSystem(cl=800, faults=[fa.fault("A", spacing=400), fb.fault("B", spacing=400)])
    m = sys_.build_surface_mesh(intersections="conform")
    p, s = check(m, "A", "B")
    assert p == 0 and s == pytest.approx(10000, rel=0.1)
    assert m.xyz[:, 2].max() <= 1e-6
    for f, n in ((fa, "A"), (fb, "B")):
        q = m.xyz[np.unique(m.ien[m.tag_mask(n)])]
        uvw = (q - f.c) @ f.R.T
        assert np.median(np.abs(uvw[:, 2] - f.svr.predict(uvw[:, :2]))) < 20


@pytest.mark.skipif(not os.path.exists(TIFF), reason="example TIFF not present")
def test_gridded_slab_crosses_vertical_fault():
    slab = dict(name="slab", source=TIFF, in_crs="EPSG:4326", out_crs="EPSG:32719",
                max_depth=-70000, depth_units="km", boundary_step=30000)
    m0 = mesh_surface(FaultSystem(cl=30000, faults=[GriddedFault(**slab)]), intersections="none")
    z = m0.xyz[:, 2]
    k = np.argmin(np.abs(z + 40000))
    x0, y0 = m0.xyz[k, :2]
    tr = Fault(name="T", trace=np.array([[x0 - 60000, y0], [x0 + 60000, y0]]), top_depth=0,
               bottom_depth=-80000, curve_type="polyline")
    m = mesh_surface(FaultSystem(cl=30000, faults=[GriddedFault(**slab), tr]), intersections="conform")
    p, s = check(m, "slab", "T")
    assert p == 0 and s > 50000


@pytest.mark.parametrize("amp", [800.0, 3000.0])
def test_bent_cloud_crossed_by_dipping_faults(amp):
    u, v = np.meshgrid(np.linspace(0, 30000, 61), np.linspace(0, 12000, 25))
    u, v = u.ravel(), v.ravel()
    pts = np.c_[amp * np.sin(np.pi * u / 30000) + v / np.tan(np.radians(80)), u, -v]
    s = FaultSystem(cl=700)
    s.add(PointCloudFault("cloud", pts, frame="plane"))
    s.add(Fault("north", np.array([[12000, 24000], [-8000, 22000]]), 0, -10000, 65, curve_type="polyline"))
    s.add(Fault("south", np.array([[-9000, 6000], [0, 9000], [11000, 7000]]), 0, -11000, 70))
    m = s.build_surface_mesh(intersections="conform")
    assert len(m.crossings(same_fault=False)) == 0
    assert min_angle(m.xyz, m.ien) > 8
    for n in ("north", "south"):
        assert check(m, "cloud", n)[1] > 9000
    assert m.xyz[:, 2].max() == pytest.approx(0, abs=1e-6)


def test_scattered_cloud_conform_is_fast():
    import time
    rng = np.random.default_rng(5)
    u, v = rng.uniform(0, 30000, 5000), rng.uniform(0, 12000, 5000)
    pts = np.c_[3000 * np.sin(np.pi * u / 30000) + v / np.tan(np.radians(80)), u, -v]
    s = FaultSystem(cl=700)
    s.add(PointCloudFault("cloud", pts, frame="plane"))
    s.add(Fault("south", np.array([[-9000, 6000], [0, 9000], [11000, 7000]]), 0, -11000, 70))
    t = time.time()
    m = s.build_surface_mesh(intersections="conform")
    assert time.time() - t < 30
    assert len(m.crossings(same_fault=False)) == 0
