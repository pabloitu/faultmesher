"""Gallery scenarios: one per input type, built from generated data files.

Each ``build_*`` writes its inputs to ``data/`` (as a user would have them:
NRML, GeoJSON, TSurf, CSV, YAML), loads them through faultmesher, and
returns ``(FaultSystem, mesh kwargs)``.
"""
import json
from pathlib import Path

import numpy as np

from faultmesher import Fault, FaultSystem, GriddedFault, PointCloudFault, io
from faultmesher.contour import ContourFault

HERE = Path(__file__).parent
DATA = HERE / "data"
UTM = "EPSG:32719"


def arc(x0, x1, amp, n=40, y0=0.0, phase=0.0):
    x = np.linspace(x0, x1, n)
    return np.c_[x, y0 + amp * np.sin(np.pi * (x - x0) / (x1 - x0) + phase)]


def build_listric(cl=1500):
    """Rift: three listric normal faults from dip profiles, an antithetic fault and a transfer fault."""
    s = FaultSystem(cl=cl)
    for k, (y0, amp, dips) in enumerate([(0, 2500, [70, 50, 25]), (14000, -1800, [65, 45, 20]),
                                         (28000, 2200, [72, 55, 30])]):
        s.add(ContourFault.from_trace(f"listric{k}", arc(0, 60000, amp, y0=y0), [0, -5000, -14000], dips,
                                      n_levels=10))
    s.add(Fault("antithetic", arc(5000, 55000, 1200, y0=9000)[::-1], 0, -9000, 60, curve_type="spline"))
    s.add(Fault("transfer", np.array([[30000, -6000], [31000, 36000]]), 0, -12000, 85, curve_type="polyline"))
    return s, {"intersections": "conform", "tip_tol": 400}


def build_strike_slip(cl=1200):
    """Strike-slip system: curved main fault, restraining bend, splays and a stepover."""
    s = FaultSystem(cl=cl)
    main = np.r_[arc(0, 40000, 1500, 30), arc(40000, 80000, -2500, 30)[1:] + [0, 0]]
    s.add(Fault("main", main, 0, -15000, 88, curve_type="spline"))
    for k, (x0, ang, L) in enumerate([(12000, 25, 22000), (26000, -20, 16000), (52000, -30, 18000),
                                      (65000, 20, 15000)]):
        y0 = np.interp(x0, main[:, 0], main[:, 1])
        a = np.radians(ang)
        r = np.linspace(-300, L, 12)
        tr = np.c_[x0 + r * np.cos(a), y0 + r * np.sin(a)]
        tr[:, 1] += 400 * np.sin(np.linspace(0, np.pi, 12))
        s.add(Fault(f"splay{k}", tr[::-1] if ang > 0 else tr, 0, -10000, 75 + 3 * k, curve_type="spline"))
    s.add(Fault("stepover", arc(70000, 110000, 1200, y0=-3500), 0, -15000, 85, curve_type="spline"))
    return s, {"intersections": "conform", "tip_tol": 500, "proximity": 0.6}


def write_subduction_inputs():
    """OpenQuake NRML interface (lon, lat, depth km) and a GeoJSON of crustal faults."""
    DATA.mkdir(exist_ok=True)
    lat = np.linspace(-35.0, -31.0, 25)
    edges = []
    for d, dlon in [(5, 0.0), (15, 0.35), (28, 0.65), (42, 0.9), (55, 1.1)]:
        lon = -72.6 + dlon + 0.12 * np.sin((lat + 35) / 4 * np.pi) + 0.004 * d * np.cos((lat + 35) * 1.3)
        edges.append(" ".join(f"{a:.4f} {b:.4f} {d:.2f}" for a, b in zip(lon, lat)))
    tags = ["faultTopEdge"] + ["intermediateEdge"] * 3 + ["faultBottomEdge"]
    body = "\n".join(f"<{t}><gml:LineString><gml:posList>{e}</gml:posList></gml:LineString></{t}>"
                     for t, e in zip(tags, edges))
    (DATA / "interface.xml").write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n<nrml xmlns="http://openquake.org/xmlns/nrml/0.5" '
        'xmlns:gml="http://www.opengis.net/gml"><sourceModel name="sz">'
        f'<complexFaultSource id="1" name="interface"><complexFaultGeometry>{body}</complexFaultGeometry>'
        "</complexFaultSource></sourceModel></nrml>")
    rng = np.random.default_rng(3)
    feats = []
    for k in range(9):
        la = -34.6 + 0.42 * k
        lo = -71.9 + 0.15 * rng.standard_normal()
        n = 8
        tr = np.c_[lo + np.linspace(0, 0.08, n) + 0.02 * np.sin(np.linspace(0, 3, n)), la + np.linspace(0, 0.3, n)]
        feats.append({"type": "Feature", "geometry": {"type": "LineString", "coordinates": tr.tolist()},
                      "properties": {"fault_name": f"crustal{k}", "average_dip": f"({55 + 4 * (k % 4)},45,75)",
                                     "dip_dir": "E" if k % 2 else "W", "upper_sd": 0, "lower_sd": 18 + k % 3}})
    (DATA / "crustal.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    (DATA / "subduction.yaml").write_text(
        "cl: 6000\ncrs: {in: EPSG:4326, out: EPSG:32719}\nimports:\n"
        "  - {file: interface.xml}\n  - {file: crustal.geojson, curve_type: spline}\n")
    return DATA / "subduction.yaml"


def build_subduction(cl=6000):
    """Megathrust from OpenQuake complex-fault edges plus crustal faults from a GeoJSON table, via YAML."""
    s = FaultSystem.from_yaml(write_subduction_inputs())
    s.cl = cl
    return s, {"intersections": "conform"}


def build_seismicity(cl=600):
    """Two faults defined only by hypocentres: a bent strike-slip fault and a listric thrust."""
    rng = np.random.default_rng(7)
    u, v = rng.uniform(0, 30000, 4000), rng.uniform(0, 14000, 4000)
    a = np.c_[u, 1500 * np.sin(u / 30000 * 2 * np.pi), -v] + rng.normal(scale=120, size=(4000, 3))
    u, v = rng.uniform(0, 25000, 3000), rng.uniform(0, 1, 3000)
    z = -12000 * v
    b = np.c_[u + 2500, 12000 + 9000 * v ** 0.7 + 600 * np.cos(u / 25000 * np.pi), z]
    b += rng.normal(scale=150, size=b.shape)
    DATA.mkdir(exist_ok=True)
    np.savetxt(DATA / "events.csv", np.r_[a, b], delimiter=",", header="x,y,z", comments="", fmt="%.1f")
    s = FaultSystem(cl=cl)
    for nm, ev in (("strike_slip", a), ("thrust", b)):
        s.add(smooth_cloud(nm, ev))
    return s, {"intersections": "none"}


def smooth_cloud(name, ev, n_ctrl=8, n=60):
    """Point-cloud fault from noisy hypocentres through a penalized spline fit: the fitted
    surface, sampled inside the events' outline, is the cloud that gets meshed."""
    from faultmesher import spline
    from faultmesher.seis import frame
    from faultmesher.spline import inside
    c, R = frame(ev)
    srf = spline.fit_points(ev, n_ctrl=n_ctrl, frame=(c, R))
    g = np.linspace(0, 1, n)
    uv = np.c_[np.repeat(g, n), np.tile(g, n)]
    uv = uv[inside(uv, srf.trim)]
    pts = srf.eval(uv[:, 0], uv[:, 1])
    q = (ev - c) @ R.T
    lo, hi = q[:, :2].min(0), q[:, :2].max(0)
    bnd = lo + np.minimum(np.maximum(srf.trim, 0), 1) * (hi - lo)
    return PointCloudFault(name, pts, boundary=bnd, frame=(c, R), boundary_smooth=2)


def write_tsurf():
    """A community-fault-model style TSurf: three warped, coarsely triangulated surfaces."""
    DATA.mkdir(exist_ok=True)
    surfs = []
    for k, (y0, dip, L) in enumerate([(0, 80, 40000), (9000, 60, 30000), (-7000, 70, 25000)]):
        uu, vv = np.meshgrid(np.linspace(0, L, 31), np.linspace(0, 15000, 13), indexing="ij")
        x = uu + 3000 * k
        y = y0 + 2000 * np.sin(uu / L * np.pi * (1 + k / 2)) + vv / np.tan(np.radians(dip))
        z = -vv * (1 + 0.1 * np.sin(uu / L * 2 * np.pi))
        kk = np.arange(uu.size).reshape(uu.shape)
        a, b, c, d = kk[:-1, :-1].ravel(), kk[1:, :-1].ravel(), kk[1:, 1:].ravel(), kk[:-1, 1:].ravel()
        surfs.append((f"cfm{k}", np.c_[x.ravel(), y.ravel(), z.ravel()], np.r_[np.c_[a, b, c], np.c_[a, c, d]]))
    return io.write_tsurf(DATA / "cfm.ts", surfs)


def build_tsurf(cl=1000):
    """Remeshed GOCAD TSurf surfaces, each in its own best-fit plane."""
    s = FaultSystem(cl=cl)
    for f in io.read_mesh(write_tsurf()):
        s.add(f)
    return s, {"intersections": "none"}


def build_slab(cl=15000):
    """Slab2-style depth raster (examples/depth.tif) under a set of crustal faults."""
    tif = HERE.parent / "data" / "depth.tif"
    s = FaultSystem(cl=cl)
    s.add(GriddedFault("slab", str(tif), "EPSG:4326", UTM, bbox=((-76, -68), (-40, -28)), max_depth=-60000,
                       depth_units="km", boundary_smooth=2, depth_smooth_km=10))
    return s, {"intersections": "none"}


SCENARIOS = {"listric": build_listric, "strike_slip": build_strike_slip, "subduction": build_subduction,
             "seismicity": build_seismicity, "tsurf": build_tsurf, "slab": build_slab}
