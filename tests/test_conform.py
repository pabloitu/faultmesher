"""Conforming intersections between planar trace faults.

Every case is checked against exact geometry: each fault keeps its area,
no edge of one fault pierces a triangle of another, the edges shared by
two faults cover exactly their analytic intersection, nodes sit on it,
and no two nodes coincide.
"""
from itertools import combinations

import numpy as np
import pytest

import faultmesher
from faultmesher import Fault, FaultSystem, mesh_surface

CL = 500.0


@pytest.fixture(autouse=True)
def silence():
    prev = faultmesher.verbose
    faultmesher.verbose = False
    yield
    faultmesher.verbose = prev


def F(name, *trace, dip=90.0, top=0.0, bot=-8000.0):
    return Fault(name=name, trace=np.array(trace, float), top_depth=top, bottom_depth=bot, dip=dip,
                 curve_type="polyline")


def quads(f):
    o = np.r_[f.bottom_offset(), f.bottom_depth - f.top_depth]
    t = np.c_[f.trace, np.full(len(f.trace), f.top_depth)]
    return [np.array([t[i], t[i + 1], t[i + 1] + o, t[i] + o]) for i in range(len(t) - 1)]


def area(f):
    return sum(np.linalg.norm(np.cross(q[1] - q[0], q[3] - q[0])) for q in quads(f))


def span(poly, x0, d):
    """Interval of t with x0 + t d inside a convex planar polygon."""
    n = np.cross(poly[1] - poly[0], poly[3] - poly[0])
    c = poly.mean(axis=0)
    lo, hi = -np.inf, np.inf
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        m = np.cross(n, b - a)
        m = m if m @ (c - a) > 0 else -m
        m /= np.linalg.norm(m)
        g, h = m @ d, m @ (x0 - a)
        if abs(g) < 1e-12:
            if h < -1e-6:
                return None
            continue
        t = -h / g
        lo, hi = (max(lo, t), hi) if g > 0 else (lo, min(hi, t))
    return (lo, hi) if hi - lo > 1e-6 else None


def touch(p, q):
    """Overlaps of collinear edges of two coplanar polygons."""
    out = []
    for a0, a1 in zip(p, np.roll(p, -1, axis=0)):
        u = (a1 - a0) / np.linalg.norm(a1 - a0)
        for b0, b1 in zip(q, np.roll(q, -1, axis=0)):
            if np.linalg.norm(np.cross(b0 - a0, u)) > 1e-6 or np.linalg.norm(np.cross(b1 - a0, u)) > 1e-6:
                continue
            t = sorted([(b0 - a0) @ u, (b1 - a0) @ u])
            lo, hi = max(0.0, t[0]), min(np.linalg.norm(a1 - a0), t[1])
            if hi - lo > 1e-6:
                out.append((a0 + lo * u, a0 + hi * u))
    return out


def exact(fa, fb):
    """Segments where two polyline faults intersect."""
    out = []
    for p in quads(fa):
        for q in quads(fb):
            na = np.cross(p[1] - p[0], p[3] - p[0])
            nb = np.cross(q[1] - q[0], q[3] - q[0])
            d = np.cross(na, nb)
            if np.linalg.norm(d) < 1e-9 * np.linalg.norm(na) * np.linalg.norm(nb):
                if abs(na @ (q[0] - p[0])) < 1e-6 * np.linalg.norm(na):
                    out += touch(p, q)
                continue
            d /= np.linalg.norm(d)
            A = np.vstack([na, nb, d])
            x0 = np.linalg.solve(A, [na @ p[0], nb @ q[0], 0.0])
            sa, sb = span(p, x0, d), span(q, x0, d)
            if sa and sb and min(sa[1], sb[1]) - max(sa[0], sb[0]) > 1e-6:
                lo, hi = max(sa[0], sb[0]), min(sa[1], sb[1])
                out.append((x0 + lo * d, x0 + hi * d))
    key = {tuple(np.round(np.sort(np.r_[p, q].reshape(2, 3), axis=0).ravel(), 3)): (p, q) for p, q in out}
    return list(key.values())


def edges(ien):
    e = np.sort(np.r_[ien[:, [0, 1]], ien[:, [1, 2]], ien[:, [2, 0]]], axis=1)
    return np.unique(e, axis=0)


def pierce(xyz, e, tri, tol=1e-6):
    """Count edges crossing a triangle's interior away from the edge ends."""
    p0, p1 = xyz[e[:, 0]], xyz[e[:, 1]]
    v = xyz[tri]
    emin, emax = np.minimum(p0, p1) - 1e-3, np.maximum(p0, p1) + 1e-3
    tmin, tmax = v.min(axis=1), v.max(axis=1)
    n = 0
    for s in range(0, len(e), 500):
        i, j = np.nonzero(((emin[s:s + 500, None] <= tmax[None]) & (emax[s:s + 500, None] >= tmin[None])).all(axis=2))
        i += s
        d = p1[i] - p0[i]
        e1, e2 = v[j, 1] - v[j, 0], v[j, 2] - v[j, 0]
        h = np.cross(d, e2)
        a = np.einsum("ij,ij->i", e1, h)
        ok = np.abs(a) > 1e-9 * np.linalg.norm(d, axis=1) * np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1)
        f = np.where(ok, 1 / np.where(ok, a, 1), 0)
        sv = p0[i] - v[j, 0]
        u = f * np.einsum("ij,ij->i", sv, h)
        q = np.cross(sv, e1)
        w = f * np.einsum("ij,ij->i", d, q)
        t = f * np.einsum("ij,ij->i", e2, q)
        n += int((ok & (t > tol) & (t < 1 - tol) & (u > -tol) & (w > -tol) & (u + w < 1 + tol)).sum())
    return n


def min_angle(xyz, ien):
    p = xyz[ien]
    ang = []
    for k in range(3):
        a, b = p[:, (k + 1) % 3] - p[:, k], p[:, (k + 2) % 3] - p[:, k]
        c = np.einsum("ij,ij->i", a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        ang.append(np.degrees(np.arccos(np.clip(c, -1, 1))))
    return np.min(ang)


def check(faults, mode="conform", quality=10.0):
    """Mesh ``faults`` and check conformity; returns the mesh and a report."""
    m = mesh_surface(FaultSystem(cl=CL, faults=list(faults)), intersections=mode)
    by = {f.name: f for f in faults}
    ien = {n: m.ien[m.tag_mask(n)] for n in by}
    for n, f in by.items():
        assert m.areas()[m.tag_mask(n)].sum() == pytest.approx(area(f), rel=1e-6), n
    rep = {"pierce": 0, "shared": {}, "exact": {}}
    for a, b in combinations(by, 2):
        rep["pierce"] += pierce(m.xyz, edges(ien[a]), ien[b]) + pierce(m.xyz, edges(ien[b]), ien[a])
        eb = set(map(tuple, edges(ien[b])))
        sh = np.array([x for x in map(tuple, edges(ien[a])) if x in eb], dtype=int).reshape(-1, 2)
        rep["shared"][a, b] = np.linalg.norm(m.xyz[sh[:, 0]] - m.xyz[sh[:, 1]], axis=1).sum()
        seg = exact(by[a], by[b])
        rep["exact"][a, b] = sum(np.linalg.norm(q - p) for p, q in seg)
        if mode == "conform" and len(sh) and seg:
            x = m.xyz[np.unique(sh)]
            dist = np.min([np.linalg.norm(np.cross(x - p, q - p), axis=1) / np.linalg.norm(q - p) for p, q in seg], axis=0)
            assert dist.max() < 1e-6 * CL, (a, b)
    used = np.unique(m.ien)
    near = m.xyz[used]
    from scipy.spatial import cKDTree
    rep["duplicates"] = len(cKDTree(near).query_pairs(1e-6 * CL))
    rep["min_angle"] = min_angle(m.xyz, m.ien)
    if mode == "conform":
        assert rep["pierce"] == 0
        assert rep["duplicates"] == 0
        for k, v in rep["exact"].items():
            assert rep["shared"][k] == pytest.approx(v, rel=1e-6, abs=1e-6 * CL), k
        assert rep["min_angle"] > quality
    return m, rep


# the checker itself

def test_checker_flags_unconformed_crossing():
    fs = [F("A", (-5000, 0), (5000, 0)), F("B", (0, -5000), (0, 5000))]
    _, rep = check(fs, mode="none")
    assert rep["pierce"] > 0 and rep["shared"]["A", "B"] == 0
    assert rep["exact"]["A", "B"] == pytest.approx(8000)


def test_exact_intersection_of_dipping_pair():
    fs = [F("V", (0, -6000), (0, 6000)), F("D", (-3000, -6000), (-3000, 6000), dip=45)]
    (p, q), = exact(*fs)
    assert np.allclose([p[0], q[0], p[2], q[2]], [0, 0, -3000, -3000])
    assert np.linalg.norm(q - p) == pytest.approx(12000)


# crossings

@pytest.mark.parametrize("angle", [90, 60, 30, 15])
def test_vertical_x_crossing(angle):
    a = np.radians(angle)
    check([F("A", (-6000, 0), (6000, 0)),
           F("B", (-6000 * np.cos(a), -6000 * np.sin(a)), (6000 * np.cos(a), 6000 * np.sin(a)))])


@pytest.mark.parametrize("dip", [30, 45, 60, 80])
def test_dipping_meets_vertical_at_depth(dip):
    x0 = -4000 / np.tan(np.radians(dip))
    check([F("V", (0, -6000), (0, 6000)), F("D", (x0, -6000), (x0, 6000), dip=dip)])


def test_conjugate_pair():
    check([F("E", (-3000, -6000), (-3000, 6000), dip=60), F("W", (3000, 6000), (3000, -6000), dip=60)])


def test_same_direction_different_dips():
    check([F("S", (0, -6000), (0, 6000), dip=30), F("T", (-2000, -6000), (-2000, 6000), dip=70)])


def test_oblique_dipping_pair():
    check([F("A", (-6000, -1000), (6000, 1000), dip=50), F("B", (-1000, -6000), (1500, 6000), dip=70)])


def test_crossing_with_different_extents():
    check([F("deep", (-6000, 0), (6000, 0)),
           F("shallow", (0, -4000), (0, 4000), bot=-3000),
           F("buried", (2000, -4000), (2000, 4000), top=-2000, bot=-6000)])


def test_intersection_leaves_through_bottom():
    check([F("V", (0, -6000), (0, 6000), bot=-4000), F("D", (-6000, -6000), (-1000, 6000), dip=45)])


# junctions

def test_t_junction():
    fs = [F("A", (-6000, 0), (6000, 0)), F("B", (0, 0), (0, 6000))]
    _, rep = check(fs)
    assert rep["shared"]["A", "B"] == pytest.approx(8000)


@pytest.mark.parametrize("over", [50, 300, 1000])
def test_t_junction_overshoot(over):
    check([F("A", (-6000, 0), (6000, 0)), F("B", (0, -over), (0, 6000))], quality=5)


@pytest.mark.parametrize("gap", [50, 300])
def test_t_junction_near_miss(gap):
    _, rep = check([F("A", (-6000, 0), (6000, 0)), F("B", (0, gap), (0, 6000))], quality=5)
    assert rep["shared"]["A", "B"] == 0


@pytest.mark.parametrize("angle", [90, 45, 20])
def test_l_corner(angle):
    a = np.radians(angle)
    check([F("A", (-6000, 0), (0, 0)), F("B", (0, 0), (6000 * np.cos(a), 6000 * np.sin(a)))])


def test_y_junction():
    arms = [(6000 * np.cos(t), 6000 * np.sin(t)) for t in np.radians([90, 210, 330])]
    check([F(f"Y{i}", (0, 0), p) for i, p in enumerate(arms)])


def test_three_faults_through_one_line():
    fs = [F(f"S{i}", (-6000 * np.cos(t), -6000 * np.sin(t)), (6000 * np.cos(t), 6000 * np.sin(t)))
          for i, t in enumerate(np.radians([0, 60, 120]))]
    check(fs)


def test_collinear_segments_end_to_end():
    _, rep = check([F("A", (-6000, 0), (0, 0)), F("B", (0, 0), (6000, 0))])
    assert rep["shared"]["A", "B"] == pytest.approx(8000)


def test_grid_of_faults():
    fs = [F(f"N{i}", (x, -7000), (x, 7000)) for i, x in enumerate([-4000, 0, 4000])]
    fs += [F(f"E{i}", (-7000, y), (7000, y), bot=-6000) for i, y in enumerate([-4000, 0, 4000])]
    check(fs)


def test_bent_trace_crossing():
    check([F("bent", (-6000, -2000), (0, 1000), (6000, -2000)), F("B", (-1000, -6000), (-1000, 6000)),
           F("C", (0, -6000), (0, 6000))])


# contacts and degenerate geometry

def test_parallel_faults_untouched():
    _, rep = check([F("A", (-6000, 0), (6000, 0)), F("B", (-6000, 2000), (6000, 2000))])
    assert rep["shared"]["A", "B"] == 0


def test_bottom_edge_touches_vertical():
    check([F("V", (0, -6000), (0, 6000)), F("D", (-8000, -6000), (-8000, 6000), dip=45)])


@pytest.mark.parametrize("angle", [5, 2, 0.5])
def test_small_angle_crossing(angle):
    a = np.radians(angle)
    check([F("A", (-6000, 0), (6000, 0)),
           F("B", (-6000 * np.cos(a), -6000 * np.sin(a)), (6000 * np.cos(a), 6000 * np.sin(a)))])


@pytest.mark.parametrize("x0", [-50, -7950])
def test_crossing_near_top_or_bottom_is_refined(x0):
    m, _ = check([F("V", (0, -6000), (0, 6000)), F("D", (x0, -6000), (x0, 6000), dip=45)], quality=15)
    assert m.n_cells < 40000


def test_coplanar_overlap_raises():
    with pytest.raises(ValueError, match="overlap in the same plane"):
        check([F("A", (-6000, 0), (2000, 0)), F("B", (-2000, 0), (6000, 0))])
    with pytest.raises(ValueError, match="overlap in the same plane"):
        check([F("A", (-6000, 0), (6000, 0)), F("B", (-6000, 0), (6000, 0))])


# near-junctions and snap_tips

NEAR = {"overshoot 1 m": ((0, -1), (0, 6000)), "overshoot 10 m": ((0, -10), (0, 6000)),
        "gap 1 m": ((0, 1), (0, 6000)), "gap 10 m": ((0, 10), (0, 6000)),
        "oblique overshoot": ((-5, -10), (3000, 6000)), "oblique gap": ((5, 10), (3000, 6000)),
        "1 m from a corner": ((5999, 0), (5999, 6000))}


@pytest.mark.parametrize("case", ["overshoot 1 m", "overshoot 10 m", "1 m from a corner"])
def test_near_junction_slivers_warn(case):
    with pytest.warns(RuntimeWarning, match="slivers"):
        check([F("A", (-6000, 0), (6000, 0)), F("B", *NEAR[case])], quality=0)


@pytest.mark.parametrize("case", list(NEAR))
def test_snap_tips_makes_clean_junctions(case):
    s = FaultSystem(cl=CL, faults=[F("A", (-6000, 0), (6000, 0)), F("B", *NEAR[case])])
    assert s.snap_tips(25) == 1
    assert s.faults[1].trace[0][1] == pytest.approx(0, abs=1e-9)
    _, rep = check(s.faults, quality=30)
    assert rep["shared"]["A", "B"] == pytest.approx(8000)


def test_snap_tips_cuts_overshoot_at_crossing():
    s = FaultSystem(cl=CL, faults=[F("A", (-6000, 0), (6000, 0)), F("B", (-10, -20), (3000, 6000))])
    s.snap_tips(50)
    t = s.faults[1].trace[0]
    assert t[1] == pytest.approx(0, abs=1e-9) and t[0] == pytest.approx(0, abs=1e-9)


def test_snap_tips_leaves_far_tips():
    s = FaultSystem(cl=CL, faults=[F("A", (-6000, 0), (6000, 0)), F("B", (0, 100), (0, 6000))])
    assert s.snap_tips(25) == 0
    assert np.allclose(s.faults[1].trace[0], [0, 100])


# tip_tol: near T-junctions in 3D

def shared(m, a, b):
    eb = set(map(tuple, edges(m.ien[m.tag_mask(b)])))
    sh = np.array([x for x in map(tuple, edges(m.ien[m.tag_mask(a)])) if x in eb], dtype=int).reshape(-1, 2)
    return np.linalg.norm(m.xyz[sh[:, 0]] - m.xyz[sh[:, 1]], axis=1).sum()


def tipped(faults, tol=300.0):
    m = mesh_surface(FaultSystem(cl=CL, faults=list(faults)), intersections="conform", tip_tol=tol)
    by = {f.name: m.ien[m.tag_mask(f.name)] for f in faults}
    p = sum(pierce(m.xyz, edges(by[a]), by[b]) + pierce(m.xyz, edges(by[b]), by[a]) for a, b in combinations(by, 2))
    return m, p


@pytest.mark.parametrize("y", [-150, -50, -1, 1, 50, 150])
def test_tip_tol_vertical_t(y):
    m, p = tipped([F("A", (-6000, 0), (6000, 0)), F("B", (0, y), (0, 6000))])
    assert p == 0 and min_angle(m.xyz, m.ien) > 30
    assert shared(m, "A", "B") == pytest.approx(8000)
    assert m.areas()[m.tag_mask("B")].sum() == pytest.approx(6000 * 8000, rel=1e-9)


@pytest.mark.parametrize("dip,gap", [(60, 100), (60, -100), (89, 0), (89, 200)])
def test_tip_tol_dipping_t(dip, gap):
    m, p = tipped([F("A", (-6000, 0), (6000, 0), dip=89), F("B", (0, 6000 + gap), (0, gap), dip=dip)])
    width = 8000 / np.sin(np.radians(dip))
    assert p == 0 and min_angle(m.xyz, m.ien) > 25
    assert shared(m, "A", "B") == pytest.approx(width, rel=0.02)


def test_tip_tol_leaves_side_by_side_tips():
    fs = [F("A", (-6000, 0), (6000, 0)), F("B", (5800, 200), (16000, 200))]
    m, p = tipped(fs)
    assert shared(m, "A", "B") == 0
    for f in fs:
        assert m.areas()[m.tag_mask(f.name)].sum() == pytest.approx(area(f), rel=1e-9)


def test_tip_tol_trims_buried_overshoot():
    m, p = tipped([F("A", (-6000, 0), (6000, 0), dip=89),
                   F("B", (0, 6000), (0, 300), dip=89, top=-2000)], tol=400)
    assert p == 0 and min_angle(m.xyz, m.ien) > 25
    assert shared(m, "A", "B") > 0.9 * 6000


def test_tip_tol_keeps_small_faults():
    m, _ = tipped([F("A", (-6000, 0), (6000, 0)), F("B", (0, 50), (0, 250), bot=-300)])
    assert "B" in m.fault_names


# regressions from real networks (Chile crustal model, GEM/SARA)

REAL = {
    "AR-0236i": [[8149.0, 26253.1], [14879.1, 13797.9], [15865.7, 1295.6], [17655.4, -538.2]],
    "AR-0236j": [[-3344.5, -1324.8], [222.0, 3839.5], [8.4, 6210.8], [2318.5, 9340.7], [7794.3, 18000.1],
                 [8414.9, 23805.1]],
    "CL-006b": [[-65656.8, -157596.6], [-66316.6, -149395.1], [-69551.3, -141412.3], [-69661.5, -130084.8],
                [-71632.4, -106803.2], [-71291.4, -91653.2]],
    "CL-013": [[-46685.8, -105465.9], [-53354.3, -118801.7], [-65399.7, -132784.4], [-69068.2, -139787.6]],
}


@pytest.mark.filterwarnings("ignore:.*trace bends")
@pytest.mark.parametrize("a,b,da,db", [("AR-0236i", "AR-0236j", 72, 72), ("CL-006b", "CL-013", 87, 72)])
def test_real_polylines_crossing_at_depth(a, b, da, db):
    global CL
    prev, CL = CL, 2000.0
    try:
        check([F(a, *REAL[a], dip=da, bot=-20000), F(b, *REAL[b], dip=db, bot=-20000)], quality=1)
    finally:
        CL = prev


def test_micro_gap_t_junction_is_joined():
    m, p = tipped([F("A", (-6000, 0), (6000, 0)), F("B", (0, 2e-5), (0, 6000))], tol=None)
    assert p == 0 and shared(m, "A", "B") == pytest.approx(8000)


@pytest.mark.parametrize("case", ["gap at surface, crosses at depth", "overshoot at surface, gap at depth"])
def test_tip_tol_junction_only_at_depth(case):
    if case.startswith("gap"):
        b = F("B", (0, 150), (4243, 4393), dip=85)
    else:
        b = F("B", (4243, 4093), (0, -150), dip=85)
    a = F("A", (-8000, 0), (8000, 0))
    m0 = mesh_surface(FaultSystem(cl=CL, faults=[a, b]), intersections="conform")
    m, p = tipped([a, b], tol=500)
    assert p == 0 and min_angle(m.xyz, m.ien) > 25
    assert shared(m, "A", "B") == pytest.approx(8000 / np.sin(np.radians(85)), rel=0.02)
    assert shared(m0, "A", "B") < 0.8 * shared(m, "A", "B")


def test_tip_tol_drops_strip_above_crossing_of_buried_fault():
    a = F("A", (-8000, 0), (8000, 0))
    c = F("C", (-6000, 40), (6000, 40), dip=60, top=-2000, bot=-8000)
    m, p = tipped([a, c], tol=300)
    assert p == 0 and min_angle(m.xyz, m.ien) > 25
    assert shared(m, "A", "C") == pytest.approx(12000, rel=1e-6)
    assert m.xyz[np.unique(m.ien[m.tag_mask("C")]), 2].max() < -2000 - 40 * np.tan(np.radians(60)) + 1


def test_tip_tol_keeps_short_last_segment():
    f = F("B", (0, 2000), (0, 6000), (30, 6020))
    m, _ = tipped([F("A", (-6000, 0), (6000, 0)), f])
    assert m.areas()[m.tag_mask("B")].sum() == pytest.approx(area(f), rel=1e-9)
