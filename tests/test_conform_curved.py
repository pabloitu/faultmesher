"""Conforming intersections with curved (spline) faults.

The reference is the exact OCC geometry of each fault, built alone in a
separate gmsh model: mesh nodes are projected onto it, its area is
compared with the mesh area, and the length of the intersection curves
(OCC fragment of the reference pair) with the length of the edges two
faults share. Where a plane is involved, nodes on the intersection are
also checked against the plane analytically.
"""
from itertools import combinations

import gmsh
import numpy as np
import pytest

import faultmesher
from faultmesher import Fault, FaultSystem, mesh_surface
from faultmesher.gmsh_backend import _add_trace_fault
from test_conform import F, edges, min_angle, pierce

CL = 500.0


@pytest.fixture(autouse=True)
def silence():
    prev = faultmesher.verbose
    faultmesher.verbose = False
    yield
    faultmesher.verbose = prev


def S(name, *trace, dip=90.0, top=0.0, bot=-8000.0, **kw):
    return Fault(name=name, trace=np.array(trace, float), top_depth=top, bottom_depth=bot, dip=dip,
                 curve_type="spline", **kw)


def wave(name, x0=-6000, x1=6000, amp=1500, n=2, y0=0.0, k=13, **kw):
    x = np.linspace(x0, x1, k)
    return S(name, *np.c_[x, y0 + amp * np.sin(n * np.pi * (x - x0) / (x1 - x0))], **kw)


def reference(faults, xyz):
    """Exact areas, node distances to each surface and pairwise intersection lengths."""
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        occ = gmsh.model.occ
        tags = {f.name: _add_trace_fault(gmsh, f, CL, {}) for f in faults}
        occ.synchronize()
        area = {n: sum(occ.getMass(2, t) for t in ts) for n, ts in tags.items()}
        dist = {}
        for n, ts in tags.items():
            d = []
            for t in ts:
                c = np.asarray(gmsh.model.getClosestPoint(2, t, xyz.ravel())[0]).reshape(-1, 3)
                d.append(np.linalg.norm(c - xyz, axis=1))
            dist[n] = np.min(d, axis=0)
        names = list(tags)
        obj = [(2, t) for n in names for t in tags[n]]
        _, kids = occ.fragment(obj[:1], obj[1:])
        occ.synchronize()
        it = iter(kids)
        own = {n: {t for _ in tags[n] for d, t in next(it) if d == 2} for n in names}
        up = {c: set(gmsh.model.getAdjacencies(1, c)[0]) for _, c in gmsh.model.getEntities(1)}
        curves = {n: {c for c, u in up.items() if u & own[n]}
                  | {c for t in own[n] for d, c in gmsh.model.mesh.getEmbedded(2, t) if d == 1} for n in names}
        inter = {}
        for a, b in combinations(names, 2):
            inter[a, b] = sum(occ.getMass(1, c) for c in curves[a] & curves[b])
    finally:
        gmsh.finalize()
    return area, dist, inter


def check(faults, quality=15.0, sag=None):
    """Mesh ``faults`` conformingly and compare with the exact geometry."""
    m = mesh_surface(FaultSystem(cl=CL, faults=list(faults)), intersections="conform")
    by = {f.name: f for f in faults}
    ien = {n: m.ien[m.tag_mask(n)] for n in by}
    area, dist, inter = reference(faults, m.xyz)
    tol = sag if sag is not None else 0.02 * CL
    rep = {"pierce": 0, "shared": {}, "exact": inter}
    for n in by:
        nodes = np.unique(ien[n])
        assert dist[n][nodes].max() < 1e-6 * CL, n
        assert m.areas()[m.tag_mask(n)].sum() == pytest.approx(area[n], rel=1e-2), n
    for a, b in combinations(by, 2):
        rep["pierce"] += pierce(m.xyz, edges(ien[a]), ien[b]) + pierce(m.xyz, edges(ien[b]), ien[a])
        eb = set(map(tuple, edges(ien[b])))
        sh = np.array([x for x in map(tuple, edges(ien[a])) if x in eb], dtype=int).reshape(-1, 2)
        rep["shared"][a, b] = np.linalg.norm(m.xyz[sh[:, 0]] - m.xyz[sh[:, 1]], axis=1).sum()
        if len(sh):
            x = np.unique(sh)
            assert dist[a][x].max() < 1e-6 * CL and dist[b][x].max() < 1e-6 * CL, (a, b)
        assert rep["shared"][a, b] == pytest.approx(inter[a, b], rel=2e-3, abs=tol), (a, b)
    rep["min_angle"] = min_angle(m.xyz, m.ien)
    assert rep["min_angle"] > quality
    from scipy.spatial import cKDTree
    assert not cKDTree(m.xyz[np.unique(m.ien)]).query_pairs(1e-6 * CL)
    return m, rep


# spline against plane

def test_wave_crosses_straight_fault_three_times():
    m, rep = check([wave("W", n=2), F("P", (-7000, 0), (7000, 0))])
    assert rep["exact"]["W", "P"] == pytest.approx(3 * 8000, rel=1e-6)
    assert rep["pierce"] == 0


def test_wave_crosses_dipping_plane_at_depth():
    _, rep = check([wave("W", amp=800, n=1, y0=-4000), F("D", (7000, -7000), (-7000, -7000), dip=45)])
    assert rep["exact"]["W", "D"] > 12000
    assert rep["pierce"] == 0


def test_dipping_spline_crosses_vertical_plane():
    _, rep = check([wave("W", x0=6000, x1=-6000, amp=600, n=1, y0=-3000, dip=50), F("V", (-7000, 0), (7000, 0))])
    assert rep["exact"]["W", "V"] > 12000
    assert rep["pierce"] == 0


def test_plane_nodes_on_wave_intersection_are_on_the_plane():
    m, _ = check([wave("W", n=1), F("P", (-7000, 500), (7000, 500))])
    s = set(map(tuple, edges(m.ien[m.tag_mask("W")]))) & set(map(tuple, edges(m.ien[m.tag_mask("P")])))
    x = m.xyz[np.unique(np.array(sorted(s)))]
    assert np.allclose(x[:, 1], 500, atol=1e-6)


# spline against spline

def test_two_waves_cross():
    _, rep = check([wave("A", n=1), wave("B", n=1, amp=-1500, y0=500)])
    assert rep["exact"]["A", "B"] == pytest.approx(2 * 8000, rel=1e-6)
    assert rep["pierce"] == 0


def test_dipping_splines_conjugate():
    _, rep = check([wave("E", x0=6000, x1=-6000, amp=500, n=1, y0=-3000, dip=60),
                    wave("W", amp=500, n=1, y0=3000, dip=60)])
    assert rep["exact"]["E", "W"] > 12000
    assert rep["pierce"] == 0


def test_t_junction_on_curve():
    w = wave("W", n=1)
    tip = w.trace[4]
    _, rep = check([w, F("T", tuple(tip), (tip[0], tip[1] + 6000))])
    assert rep["exact"]["W", "T"] == pytest.approx(8000, rel=1e-6)


def test_tight_curve_against_plane():
    t = np.linspace(0, np.pi, 25)
    arc = S("arc", *np.c_[1500 * np.cos(t), 1500 * np.sin(t) - 500])
    _, rep = check([arc, F("P", (-4000, 0), (4000, 0))], quality=10)
    assert rep["exact"]["arc", "P"] == pytest.approx(2 * 8000, rel=1e-6)


def test_near_tangent_curves():
    _, rep = check([wave("A", n=1, amp=1500), wave("B", n=1, amp=1300, y0=150)], quality=5)
    assert rep["pierce"] == 0


def test_resampled_spline_and_bent_polyline():
    s = S("S", (-6000, -3000), (0, 2000), (6000, -3000), spline_resample=500)
    p = F("P", (-6000, 1000), (0, -2000), (6000, 1000))
    _, rep = check([s, p])
    assert rep["exact"]["S", "P"] > 2 * 8000 - 1


@pytest.mark.parametrize("gap", [20, 100])
def test_wave_grazing_a_plane(gap):
    _, rep = check([wave("A", n=1, amp=1500), F("P", (-7000, 1500 - gap), (7000, 1500 - gap))])
    assert rep["exact"]["A", "P"] == pytest.approx(2 * 8000, rel=1e-6)
    assert rep["pierce"] == 0


def test_tangent_contact_is_not_conformed():
    _, rep = check([wave("A", n=1, amp=1500), F("P", (-7000, 1500), (7000, 1500))])
    assert rep["exact"]["A", "P"] == 0 and rep["shared"]["A", "P"] == 0 and rep["pierce"] == 0


@pytest.mark.parametrize("r", [300, 600])
def test_curvature_radius_near_cl(r):
    t = np.linspace(0, np.pi, 25)
    _, rep = check([S("arc", *np.c_[r * np.cos(t), r * np.sin(t) - r / 3]), F("P", (-3000, 0), (3000, 0))])
    assert rep["exact"]["arc", "P"] == pytest.approx(2 * 8000, rel=1e-6)


def test_dipping_splines_small_angle():
    _, rep = check([wave("E", amp=500, n=1, dip=50), wave("W", amp=500, n=1, y0=-800, dip=60)])
    assert rep["exact"]["E", "W"] > 12000 and rep["pierce"] == 0


def test_two_waves_and_plane_through_one_line():
    _, rep = check([wave("A", n=1), wave("B", n=1, amp=-1500), F("C", (0, -6000), (0, 6000))])
    assert rep["shared"]["A", "C"] == pytest.approx(8000) and rep["shared"]["B", "C"] == pytest.approx(8000)
