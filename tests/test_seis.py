import numpy as np
import pytest

from faultmesher import FaultSystem, PointCloudFault, mesh_surface
from faultmesher import seis


def plane(strike, dip, n=500, size=(20000, 12000), bend=0.0, noise=100.0, shift=(0, 0, -500), seed=0):
    rng = np.random.default_rng(seed)
    s, d = rng.uniform(0, size[0], n), rng.uniform(0, size[1], n)
    a, b = np.radians(strike), np.radians(dip)
    sv = np.array([np.sin(a), np.cos(a), 0])
    dv = np.cos(b) * np.array([np.cos(a), -np.sin(a), 0]) + [0, 0, -np.sin(b)]
    w = bend * np.sin(s / size[0] * np.pi)
    p = s[:, None] * sv + d[:, None] * dv + w[:, None] * np.cross(sv, dv)
    return p + rng.normal(scale=noise, size=p.shape) + shift


def area(m):
    a = m.xyz[m.ien]
    return 0.5 * np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1)


# frame and orientation

@pytest.mark.parametrize("strike,dip", [(0, 30), (120, 60), (45, 85), (300, 90)])
def test_frame_recovers_strike_dip(strike, dip):
    p = plane(strike, dip, noise=1)
    c, R = seis.frame(p)
    st, dp = seis.strike_dip(R[2])
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-10)
    assert R[1, 2] <= 1e-9
    assert dp == pytest.approx(dip, abs=0.1)
    if dip < 89:
        assert (st - strike + 180) % 360 - 180 == pytest.approx(0, abs=0.1)


def test_ransac_ignores_outliers():
    rng = np.random.default_rng(3)
    p = np.r_[plane(0, 90, n=400, noise=20), rng.uniform(-5000, 5000, (100, 3))]
    n, d, inl = seis.ransac(p, tol=100, n_iter=300, seed=1)
    assert abs(n[0]) == pytest.approx(1, abs=0.01)
    assert len(inl) >= 390


# point-cloud meshing in the fault plane

@pytest.mark.parametrize("dip", [30, 70, 88, 90])
def test_plane_frame_meshes_steep_faults(dip):
    p = plane(0, dip, noise=0, n=3000)
    m = mesh_surface(FaultSystem(cl=500, faults=[PointCloudFault(name="f", points=p, frame="plane")]),
                     intersections="none")
    assert area(m).sum() / 1e6 == pytest.approx(240, rel=0.08)
    assert area(m).max() < 4 * 500 ** 2
    c, R = seis.frame(p)
    assert np.abs((m.xyz - c) @ R[2]).max() < 1.0


def test_plane_frame_rejects_unknown_name():
    with pytest.raises(ValueError, match="frame"):
        PointCloudFault(name="f", points=plane(0, 45), frame="uv")


def test_xy_frame_unchanged():
    p = plane(0, 30, noise=0, n=2000)
    m = mesh_surface(FaultSystem(cl=500, faults=[PointCloudFault(name="f", points=p)]), intersections="none")
    r = np.abs(m.xyz[:, 2] + 500 + np.tan(np.radians(30)) * m.xyz[:, 0])
    assert r.max() < 1


# clustering, merging and fitting

def test_fit_recovers_bent_surface():
    pytest.importorskip("sklearn")
    p = plane(60, 80, n=800, bend=1500, noise=100)
    f = seis.fit(p, n_iter=3, seed=0)
    assert f.dip == pytest.approx(80, abs=3)
    c, R = seis.frame(p)
    assert np.median(f.misfit) < 0.6 * np.median(np.abs((p - c) @ R[2]))
    g = f.grid(500)
    assert len(g) and g[:, 2].max() == 0 and g[:, 2].min() == -15000


def test_fit_to_mesh():
    pytest.importorskip("sklearn")
    f = seis.fit(plane(0, 89, n=600), n_iter=2, seed=0)
    m = mesh_surface(FaultSystem(cl=500, faults=[f.fault("f")]), intersections="none")
    uvw = (m.xyz - f.c) @ f.R.T
    assert np.abs(uvw[:, 2] - f.svr.predict(uvw[:, :2])).max() < 50
    assert area(m).max() < 4 * 500 ** 2


def test_merge_joins_coplanar_and_drops_single():
    a = plane(0, 60, n=300, size=(8000, 8000), noise=50)
    b = plane(0, 60, n=300, size=(8000, 8000), noise=50, shift=(0, 9000, -500), seed=1)
    c = plane(90, 60, n=300, size=(8000, 8000), noise=50, shift=(40000, 40000, -500), seed=2)
    xyz = np.r_[a, b, c]
    lab = np.repeat([0, 1, 2], 300)
    out = seis.merge(xyz, lab, tol=200, n_iter=200, seed=0)
    assert len(np.unique(out[:600])) == 1 and out[0] >= 0
    assert (out[600:] == -1).all()
    out = seis.merge(xyz, lab, tol=200, n_iter=200, keep_single=True, seed=0)
    assert set(out) == {0, 1}


def test_run_two_faults():
    pytest.importorskip("sklearn")
    a = plane(0, 85, n=600, noise=80)
    b = plane(0, 85, n=600, noise=80, shift=(0, 21000, -500), seed=1)
    c = plane(100, 40, n=600, noise=80, shift=(60000, 0, -500), seed=2)
    lab, fits = seis.run(np.r_[a, b, c], min_size=50, merge_kw={"keep_single": True},
                         fit_kw={"n_iter": 2}, seed=0)
    dips = sorted(round(f.dip) for f in fits.values())
    assert len(fits) == 2 and abs(dips[0] - 40) < 3 and abs(dips[1] - 85) < 3


def test_project_utm():
    xyz, crs = seis.project([-121.0, -121.1], [36.5, 36.6], [5.0, 10.0])
    assert crs == "EPSG:32610"
    assert np.allclose(xyz[:, 2], [-5000, -10000])


def test_planarity_sheet_vs_line():
    sheet = plane(0, 70, n=800, noise=50)
    rng = np.random.default_rng(4)
    line = np.c_[rng.uniform(0, 30000, 800), rng.normal(0, 1500, 800), rng.normal(-8000, 1500, 800)]
    assert seis.planarity(sheet) < 0.1
    assert seis.planarity(line) > 0.8


def test_vertical_if_on_line_like_cloud():
    rng = np.random.default_rng(5)
    a = np.radians(40)
    s = rng.uniform(0, 30000, 800)
    line = np.c_[s * np.sin(a), s * np.cos(a), np.zeros(800)] + np.c_[rng.normal(0, 1500, (800, 2)), rng.normal(-8000, 1500, 800)]
    st, dp = seis.strike_dip(seis.frame(line, vertical_if=0.6)[1][2])
    assert dp == pytest.approx(90, abs=1e-6)
    assert min(abs(st - 40), abs(st - 220)) < 3
    st, dp = seis.strike_dip(seis.frame(plane(0, 60, n=800, noise=50), vertical_if=0.6)[1][2])
    assert dp == pytest.approx(60, abs=1)


def test_split_long_cluster():
    p = plane(0, 85, n=2000, size=(55000, 12000), noise=50)
    lab = seis.split(p, np.zeros(len(p), int), 20000)
    assert set(lab) == {0, 1, 2}
    assert all(np.ptp(p[lab == i, 1]) <= 20000 for i in range(3))
    y = [p[lab == i, 1].mean() for i in range(3)]
    assert np.all(np.diff(y) > 0) or np.all(np.diff(y) < 0)


def test_run_with_split_and_min_fit():
    pytest.importorskip("sklearn")
    p = plane(0, 85, n=1500, size=(45000, 12000), noise=80)
    lab, fits = seis.run(p, min_size=50, seg=20000, min_fit=100, seed=0, merge_kw={"keep_single": True},
                         fit_kw={"n_iter": 2})
    assert len(fits) >= 2
    assert all(np.sum(lab == i) >= 100 and np.ptp(p[lab == i, 1]) <= 20000 + 1 for i in fits)
    assert all(abs(f.dip - 85) < 5 for f in fits.values())


def test_planes_finds_crossing_faults_in_noise():
    rng = np.random.default_rng(6)
    a = plane(0, 88, n=1500, size=(30000, 10000), noise=100, seed=1)
    b = plane(60, 85, n=1000, size=(20000, 10000), noise=100, shift=(-5000, 5000, -500), seed=2)
    cloud = np.c_[rng.uniform(-15000, 25000, 1500), rng.uniform(-5000, 35000, 1500), rng.uniform(-12000, -500, 1500)]
    xyz = np.r_[a, b, cloud]
    lab = seis.planes(xyz, tol=300, min_size=100, eps=2000, seed=0)
    got = {}
    for i in np.unique(lab[lab >= 0]):
        st, dp = seis.strike_dip(seis.frame(xyz[lab == i])[1][2])
        got[i] = (st % 180, dp, np.sum(lab == i))
    near = lambda s0: max((g for g in got.values() if min(abs(g[0] - s0), 180 - abs(g[0] - s0)) < 5), key=lambda g: g[2], default=None)
    assert near(0) and near(0)[1] > 80 and near(0)[2] > 700
    assert near(60) and near(60)[1] > 80 and near(60)[2] > 400
    assert np.mean(lab[3000:] >= 0) < 0.1


def test_planes_ignores_a_diffuse_cloud():
    rng = np.random.default_rng(7)
    cloud = np.c_[rng.uniform(0, 20000, 3000), rng.uniform(0, 20000, 3000), rng.uniform(-12000, -500, 3000)]
    assert (seis.planes(cloud, tol=300, min_size=100, eps=2000, seed=0) < 0).all()


def test_ransac_min_dip_and_local():
    p = np.r_[plane(0, 89, n=800, noise=50), plane(0, 5, n=1600, noise=50, seed=3)]
    n, _, inl = seis.ransac(p, tol=200, n_iter=500, seed=0, min_dip=60, k=20)
    assert seis.strike_dip(n)[1] > 80 and len(inl) >= 700


def test_join_merges_pieces_of_one_fault_only():
    a = plane(0, 88, n=400, size=(10000, 10000), noise=80, seed=1)
    b = plane(0, 88, n=400, size=(10000, 10000), noise=80, shift=(0, 11000, -500), seed=2)
    c = plane(60, 88, n=400, size=(10000, 10000), noise=80, shift=(4000, 3000, -500), seed=3)
    xyz = np.r_[a, b, c]
    lab = seis.join(xyz, np.repeat([0, 1, 2], 400), angle=15, off=500, gap=2000)
    assert lab[0] == lab[400] and lab[800] != lab[0] and lab.max() == 1


def test_join_keeps_parallel_strands_unless_absorbed():
    a = plane(0, 88, n=600, size=(20000, 10000), noise=60, seed=1)
    b = plane(0, 88, n=300, size=(15000, 10000), noise=60, shift=(1500, 2000, -500), seed=2)
    lab0 = np.repeat([0, 1], [600, 300])
    assert seis.join(np.r_[a, b], lab0, angle=15, off=500, gap=3000).max() == 1
    assert seis.join(np.r_[a, b], lab0, angle=15, off=500, gap=3000, absorb=2000).max() == 0


def test_surfaces_two_crossing_faults():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(8)
    a = plane(0, 88, n=1500, size=(40000, 12000), noise=300, seed=1)
    b = plane(60, 85, n=700, size=(20000, 12000), noise=300, shift=(-5000, 10000, -500), seed=2)
    cloud = np.c_[rng.uniform(-15000, 25000, 500), rng.uniform(-5000, 45000, 500), rng.uniform(-12000, -500, 500)]
    xyz = np.r_[a, b, cloud]
    lab, fits = seis.surfaces(xyz, 2, tol=1000, min_dip=70, n_iter=5, seed=0, fit_kw={"n_iter": 1})
    strikes = sorted(round(f.strike % 180) for f in fits.values())
    assert len(fits) == 2
    assert any(min(s, 180 - s) < 6 for s in strikes)
    assert any(abs(s - 60) < 8 for s in strikes)
    assert np.mean(lab[:1500] == np.bincount(lab[:1500][lab[:1500] >= 0]).argmax()) > 0.8
    assert np.mean(lab[2200:] >= 0) < 0.3


def test_surfaces_links_a_bent_fault():
    pytest.importorskip("sklearn")
    a = plane(0, 89, n=1000, size=(30000, 12000), noise=200, seed=1)
    b = plane(25, 89, n=1000, size=(30000, 12000), noise=200, shift=(0, 30000, -500), seed=2)
    xyz = np.r_[a, b]
    lab, fits = seis.surfaces(xyz, 2, tol=1000, min_dip=70, eps=3000, n_iter=5, link=30, k=30, seed=0,
                              fit_kw={"n_iter": 1})
    assert len(fits) == 1 and np.mean(lab >= 0) > 0.8


def test_fit_cut_at_levels():
    pytest.importorskip("sklearn")
    f = seis.fit(plane(30, 75, n=600, noise=80, shift=(0, 0, -2000)), n_iter=2, seed=0, zmin=-12000, zmax=0.0)
    cols = f.columns(500)
    assert all(c[0, 2] == 0 and c[-1, 2] == -12000 for c in cols)
    m = mesh_surface(FaultSystem(cl=500, faults=[f.fault("f")]), intersections="none")
    assert m.xyz[:, 2].max() <= 0 and np.sum(m.xyz[:, 2] == 0) > 10
    m = mesh_surface(FaultSystem(cl=500, faults=[f.fault("f", reach=False)]), intersections="none")
    assert m.xyz[:, 2].max() < -500
