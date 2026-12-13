"""Smooth B-spline and NURBS surfaces approximating faults.

Every fault kind maps to one tensor-product patch on [0, 1]^2:

- trace ``Fault``: ruled surface, the trace curve swept by the dip offset,
  degree (p, 1). Interpolating the trace gives the exact surface gmsh
  meshes for ``curve_type="spline"``; fewer control points smooth it.
- ``GriddedFault`` and ``PointCloudFault`` (also ``seis.Fit.fault``):
  penalized least-squares bivariate spline of the off-frame offset over
  the in-plane coordinates of a frame (map view or the fault plane).
  Their outline is kept as a trimming polygon in parameter space.
  ``extend_to_surface`` strips of gridded faults are not included.

``kind="nurbs"`` writes the same surface in rational form (unit weights).
The fits are non-rational; weights matter only for exact conics.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.interpolate import BSpline, make_interp_spline, make_lsq_spline


def basis(t, k, x, d=0):
    """B-spline basis functions (or their d-th derivatives) at x, shape (m, n)."""
    n = len(t) - k - 1
    x = np.clip(np.asarray(x, float), t[k], t[n])
    return BSpline(t, np.eye(n), k, extrapolate=True)(x, nu=d)


def clamped(n, k):
    """Uniform clamped knot vector on [0, 1] for n control points of degree k."""
    return np.r_[np.zeros(k), np.linspace(0, 1, n - k + 1), np.ones(k)]


def greville(t, k):
    return np.array([t[i + 1:i + k + 1].mean() for i in range(len(t) - k - 1)])


def inside(uv, poly):
    """Even-odd point-in-polygon test."""
    x, y = uv[:, 0:1], uv[:, 1:2]
    a, b = poly, np.roll(poly, -1, axis=0)
    c = ((a[:, 1] > y) != (b[:, 1] > y)) & (
        x < (b[:, 0] - a[:, 0]) * (y - a[:, 1]) / (b[:, 1] - a[:, 1] + 1e-300) + a[:, 0])
    return c.sum(1) % 2 == 1


@dataclass
class Surf:
    """Tensor-product B-spline or NURBS surface on [0, 1]^2.

    Parameters
    ----------
    tu, tv : array
        Clamped knot vectors on [0, 1].
    p, q : int
        Degrees in u and v.
    P : (nu, nv, 3) array
        Control net.
    w : (nu, nv) array, optional
        Weights; None for a non-rational B-spline.
    trim : (m, 2) array, optional
        Outline of the fault in (u, v); the surface outside is unused.
    name : str
    err : dict
        Fit error against the input data, in meters: rms, p95, max, n.
    """

    tu: np.ndarray
    tv: np.ndarray
    p: int
    q: int
    P: np.ndarray
    w: Optional[np.ndarray] = None
    trim: Optional[np.ndarray] = None
    name: str = ""
    err: dict = field(default_factory=dict)

    def __post_init__(self):
        self.tu, self.tv = np.asarray(self.tu, float), np.asarray(self.tv, float)
        self.P = np.asarray(self.P, float)
        if self.w is not None:
            self.w = np.asarray(self.w, float)
        if self.trim is not None:
            self.trim = np.asarray(self.trim, float)
        n = (len(self.tu) - self.p - 1, len(self.tv) - self.q - 1)
        if self.P.shape != n + (3,):
            raise ValueError(f"Surf {self.name!r}: control net {self.P.shape} does not match knots {n}")

    @property
    def rational(self):
        return self.w is not None

    @property
    def shape(self):
        return self.P.shape[:2]

    def eval(self, u, v, d=0):
        """Points, and with d=1 also the first derivatives, at paired (u, v).

        Returns
        -------
        S : (m, 3) array, or (S, Su, Sv) when d=1
        """
        u, v = np.atleast_1d(u), np.atleast_1d(v)
        Nu = [basis(self.tu, self.p, u, k) for k in range(d + 1)]
        Nv = [basis(self.tv, self.q, v, k) for k in range(d + 1)]
        w = np.ones(self.shape) if self.w is None else self.w
        Pw = self.P * w[..., None]

        def comb(a, b):
            return np.einsum('mi,ijc,mj->mc', a, Pw, b), np.einsum('mi,ij,mj->m', a, w, b)

        A, W = comb(Nu[0], Nv[0])
        S = A / W[:, None]
        if d == 0:
            return S
        Au, Wu = comb(Nu[1], Nv[0])
        Av, Wv = comb(Nu[0], Nv[1])
        return S, (Au - Wu[:, None] * S) / W[:, None], (Av - Wv[:, None] * S) / W[:, None]

    def normals(self, u, v):
        _, Su, Sv = self.eval(u, v, d=1)
        n = np.cross(Su, Sv)
        return n / np.linalg.norm(n, axis=1, keepdims=True)

    def closest(self, x, n0=40, it=25):
        """Parameters (u, v) of the closest surface point to each x (Gauss-Newton)."""
        x = np.atleast_2d(np.asarray(x, float))
        g = np.linspace(0, 1, n0)
        gu, gv = [a.ravel() for a in np.meshgrid(g, g, indexing='ij')]
        G = self.eval(gu, gv)
        from scipy.spatial import cKDTree
        i = cKDTree(G).query(x)[1]
        u, v = gu[i], gv[i]
        for _ in range(it):
            S, Su, Sv = self.eval(u, v, d=1)
            J = np.stack([Su, Sv], -1)
            JJ = np.einsum('mci,mcj->mij', J, J) + 1e-12 * np.eye(2)
            du = np.linalg.solve(JJ, -np.einsum('mci,mc->mi', J, S - x)[..., None])[..., 0]
            u, v = np.clip(u + du[:, 0], 0, 1), np.clip(v + du[:, 1], 0, 1)
        return u, v

    def distance(self, x):
        """Distance from each x to the (untrimmed) surface."""
        u, v = self.closest(x)
        return np.linalg.norm(self.eval(u, v) - np.atleast_2d(x), axis=1)

    def tessellate(self, n=50):
        """Triangle mesh of the trimmed surface for viewing.

        Returns
        -------
        xyz : (k, 3) array
        ien : (m, 3) int array
        uv : (k, 2) array
        """
        nu, nv = (n, n) if np.isscalar(n) else n
        uu, vv = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1), indexing='ij')
        uv = np.c_[uu.ravel(), vv.ravel()]
        k = np.arange(len(uv)).reshape(nu + 1, nv + 1)
        a, b, c, e = k[:-1, :-1].ravel(), k[1:, :-1].ravel(), k[1:, 1:].ravel(), k[:-1, 1:].ravel()
        ien = np.r_[np.c_[a, b, c], np.c_[a, c, e]]
        if self.trim is not None:
            ien = ien[inside(uv[ien].mean(1), self.trim)]
        used = np.unique(ien)
        new = np.full(len(uv), -1)
        new[used] = np.arange(len(used))
        uv = uv[used]
        return self.eval(uv[:, 0], uv[:, 1]), new[ien], uv

    def to_pyvista(self, n=50):
        import pyvista as pv
        xyz, ien, uv = self.tessellate(n)
        m = pv.PolyData(xyz, np.c_[np.full(len(ien), 3), ien].ravel())
        m.point_data['uv'] = uv
        return m

    def control_net(self):
        """Control polygon as a pyvista structured grid."""
        import pyvista as pv
        P = self.P
        return pv.StructuredGrid(*(np.ascontiguousarray(P[..., i]) for i in range(3)))

    def as_nurbs(self):
        w = np.ones(self.shape) if self.w is None else self.w
        return Surf(self.tu, self.tv, self.p, self.q, self.P, w, self.trim, self.name, dict(self.err))

    def to_dict(self):
        d = {'name': self.name, 'kind': 'nurbs' if self.rational else 'bspline',
             'degree': [self.p, self.q], 'knots_u': self.tu.tolist(), 'knots_v': self.tv.tolist(),
             'shape': list(self.shape), 'control_points': self.P.reshape(-1, 3).tolist(),
             'err': self.err}
        if self.rational:
            d['weights'] = self.w.ravel().tolist()
        if self.trim is not None:
            d['trim'] = self.trim.tolist()
        return d

    @classmethod
    def from_dict(cls, d):
        sh = tuple(d['shape'])
        w = None if 'weights' not in d else np.reshape(d['weights'], sh)
        return cls(d['knots_u'], d['knots_v'], d['degree'][0], d['degree'][1],
                   np.reshape(d['control_points'], sh + (3,)), w, d.get('trim'), d.get('name', ''),
                   d.get('err', {}))


# fitting
def fit(fault, kind="bspline", degree=None, n_ctrl=None, frame=None, smooth=1e-4):
    # fault: Fault, ContourFault, GriddedFault or PointCloudFault
    """Smooth spline surface approximating any faultmesher fault.

    Parameters
    ----------
    fault : Fault, GriddedFault or PointCloudFault
    kind : {"bspline", "nurbs"}
    degree : int, optional
        Polynomial degree along strike (trace faults) or in both
        directions (gridded and point-cloud faults). Default 3, except 1
        for polyline traces, which is then exact; give 3 to smooth their
        corners. Trace faults are degree 1 down dip, since they are ruled.
    n_ctrl : int or (int, int), optional
        Control points per direction. Fewer smooth more. Trace faults:
        default interpolates the trace points (exact for spline traces).
        Surfaces: default 8 per direction.
    frame : {"xy", "plane"} or (c, R), optional
        Fitting frame for gridded and point-cloud faults; the fault's own
        frame by default ("xy" for gridded).
    smooth : float
        Curvature penalty for gridded and point-cloud fits, relative to
        the data term (see ``fit_points``).

    Returns
    -------
    Surf
        With ``err`` the distances from the input data to the surface.
    """
    from faultmesher.fault import Fault
    from faultmesher.gridded import GriddedFault
    if kind not in ("bspline", "nurbs"):
        raise ValueError(f"kind must be 'bspline' or 'nurbs', got {kind!r}")
    from faultmesher.contour import ContourFault
    if isinstance(fault, Fault):
        s = fit_trace(fault, degree, n_ctrl)
    elif isinstance(fault, ContourFault):
        s = fit_contours(fault, degree or 3, n_ctrl)
    elif isinstance(fault, GriddedFault):
        pts, poly = gridded_points(fault)
        s = fit_points(pts, degree or 3, n_ctrl or 8, frame or "xy", boundary=poly,
                       smooth=smooth, name=fault.name)
    elif hasattr(fault, "points"):
        fr = frame if frame is not None else fault.frame
        s = fit_points(fault.points, degree or 3, n_ctrl or 8, fr, boundary=fault.boundary,
                       smooth=smooth, name=fault.name)
    else:
        raise TypeError(f"cannot fit a spline to {type(fault).__name__}")
    return s.as_nurbs() if kind == "nurbs" else s


def fit_trace(f, degree=None, n_ctrl=None):
    """Ruled B-spline of a trace fault: trace curve x linear down dip.

    The fit error is measured on the fault as faultmesher meshes it
    (straight segments for polylines, the cubic interpolant for splines).
    """
    tr = f.resampled_trace()
    poly = f.curve_type == "polyline"
    if degree is None:
        degree = 1 if poly else 3
    k = min(degree, len(tr) - 1)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(tr, axis=0), axis=1))]
    s /= s[-1]
    ds = np.linspace(0, 1, max(50 * len(tr), 400))
    if poly:
        ref = np.c_[np.interp(ds, s, tr[:, 0]), np.interp(ds, s, tr[:, 1])]
    else:
        ref = make_interp_spline(s, tr, k=min(3, len(tr) - 1))(ds)
    if n_ctrl is None:
        c = make_interp_spline(s, tr, k=k)
        t, C = c.t, c.c
    else:
        n = int(n_ctrl if np.isscalar(n_ctrl) else n_ctrl[0])
        if n <= k:
            raise ValueError(f"Fault {f.name!r}: n_ctrl must exceed degree {k}")
        t = clamped(n, k)
        C = make_lsq_spline(ds, ref, t, k=k).c
    off = f.bottom_offset()
    P = np.stack([np.c_[C, np.full(len(C), f.top_depth)],
                  np.c_[C + off, np.full(len(C), f.bottom_depth)]], 1)
    srf = Surf(t, [0, 0, 1, 1], k, 1, P, name=f.name)
    d = np.linspace(0, 1, 5)
    top = np.c_[ref, np.full(len(ref), f.top_depth)]
    data = np.concatenate([top + [*(off * a), (f.bottom_depth - f.top_depth) * a] for a in d])
    srf.err = _err(srf.distance(data))
    return srf


def fit_contours(f, degree=3, n_ctrl=None, n=80):
    """B-spline through a ContourFault: u along the curves, v across them.

    Each curve is resampled by arc length, the stack is interpolated
    across curves (cubic, or lower with fewer curves), and the tensor grid
    is fitted by least squares. The error is measured on the curves.
    """
    G = f.points(n)
    nc = len(G)
    d = np.linalg.norm(np.diff(G.mean(1), axis=0), axis=1)
    v = np.r_[0, np.cumsum(d)] / d.sum()
    kv = min(3, nc - 1)
    vs = np.linspace(0, 1, max(4 * nc, 30))
    dense = make_interp_spline(v, G, k=kv, axis=0)(vs)
    us = np.linspace(0, 1, n)
    nu, nv = (n_ctrl, n_ctrl) if np.isscalar(n_ctrl) else (n_ctrl or (None, None))
    nu = nu or min(max(degree + 1, n // 4), 40)
    nv = nv or min(max(kv + 1, 2 * nc), 30)
    p, q = degree, min(degree, nv - 1)
    tu, tv = clamped(nu, p), clamped(nv, q)
    Bu, Bv = basis(tu, p, us), basis(tv, q, vs)
    C = np.einsum('iu,vuc->ivc', np.linalg.pinv(Bu), dense)
    C = np.einsum('jv,ivc->ijc', np.linalg.pinv(Bv), C)
    srf = Surf(tu, tv, p, q, C, name=f.name)
    srf.err = _err(srf.distance(np.concatenate(f.contours)))
    return srf


def fit_points(points, degree=3, n_ctrl=8, frame="plane", boundary=None, smooth=1e-4, name=""):
    """Penalized least-squares B-spline through a 3D point set, as an offset over a frame.

    The off-frame offset is fitted with a second-difference penalty on the
    control net (P-spline), which also fills knot cells without data
    smoothly, as happens outside non-rectangular outlines.

    Parameters
    ----------
    points : (n, 3) array
    degree : int
    n_ctrl : int or (int, int)
    frame : {"xy", "plane"} or (c, R)
        Map view, best-fit plane, or a centroid and rotation with rows
        (strike, down-dip, normal).
    boundary : (m, 2) or (m, 3) array, optional
        Outline, in the frame's in-plane coordinates (2 columns) or as
        global points (3 columns). Default the hull of the points.
    smooth : float
        Penalty weight relative to the data term.
    name : str

    Returns
    -------
    Surf
    """
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    from faultmesher.pointcloud import hull_boundary
    pts = np.asarray(points, float)
    if isinstance(frame, str):
        if frame == "xy":
            c, R = np.zeros(3), np.eye(3)
        elif frame == "plane":
            from faultmesher.seis import frame as pframe
            c, R = pframe(pts)
        else:
            raise ValueError(f"frame must be 'xy', 'plane' or (c, R), got {frame!r}")
    else:
        c, R = (np.asarray(x, float) for x in frame)
    q = (pts - c) @ R.T
    if boundary is None:
        poly = hull_boundary(q[:, :2])
    else:
        poly = np.asarray(boundary, float)
        poly = ((poly - c) @ R.T)[:, :2] if poly.shape[1] == 3 else poly[:, :2]
    lo = np.minimum(q[:, :2].min(0), poly.min(0))
    hi = np.maximum(q[:, :2].max(0), poly.max(0))
    nu, nv = (n_ctrl, n_ctrl) if np.isscalar(n_ctrl) else n_ctrl
    k = degree
    if min(nu, nv) <= k:
        raise ValueError(f"{name!r}: n_ctrl must exceed degree {k}")
    a = np.clip((q[:, :2] - lo) / (hi - lo), 0, 1)
    tu, tv = clamped(nu, k), clamped(nv, k)
    Bu = BSpline.design_matrix(a[:, 0], tu, k).tocsr()
    Bv = BSpline.design_matrix(a[:, 1], tv, k).tocsr()
    B = sparse.kron(Bu, np.ones((1, nv))).multiply(sparse.kron(np.ones((1, nu)), Bv)).tocsr()

    def d2(n):
        return sparse.diags([1., -2., 1.], [0, 1, 2], shape=(n - 2, n))

    D = sparse.vstack([sparse.kron(d2(nu), sparse.eye(nv)), sparse.kron(sparse.eye(nu), d2(nv))])
    BB, DD = B.T @ B, D.T @ D
    lam = smooth * BB.diagonal().sum() / DD.diagonal().sum()
    C = spsolve((BB + lam * DD).tocsc(), B.T @ q[:, 2]).reshape(nu, nv)
    gu, gv = greville(tu, k), greville(tv, k)
    L = np.stack(np.broadcast_arrays(lo[0] + gu[:, None] * (hi - lo)[0],
                                     lo[1] + gv[None] * (hi - lo)[1], C), -1)
    srf = Surf(tu, tv, k, k, c + L @ R, trim=(poly - lo) / (hi - lo), name=name)
    srf.err = _err(srf.distance(pts))
    return srf


def gridded_points(f):
    """Valid raster nodes of a GriddedFault in out_crs meters, and its 3D outline."""
    from scipy.spatial import cKDTree
    from faultmesher.gridded import (read_raster, smooth_depth_field, extract_boundary,
                                     clip_polygon_to_bbox, project)
    lons, lats, Z = read_raster(f)
    Z = smooth_depth_field(Z, lons, lats, f.depth_smooth_km)
    LO, LA = np.meshgrid(lons, lats)
    ok = np.isfinite(Z)
    if f.bbox is not None:
        (lo0, lo1), (la0, la1) = f.bbox
        ok &= (LO >= lo0) & (LO <= lo1) & (LA >= la0) & (LA <= la1)
    x, y = project(LO[ok], LA[ok], f.in_crs, f.out_crs)
    pts = np.c_[x, y, Z[ok]]
    poly = extract_boundary(np.isfinite(Z), lons, lats)
    if f.bbox is not None:
        poly = clip_polygon_to_bbox(poly, *f.bbox)
    px, py = project(poly[:, 0], poly[:, 1], f.in_crs, f.out_crs)
    z = pts[cKDTree(pts[:, :2]).query(np.c_[px, py])[1], 2]
    return pts, np.c_[px, py, z]


def _err(d):
    return {'rms': float(np.sqrt(np.mean(d ** 2))), 'p95': float(np.percentile(d, 95)),
            'max': float(d.max()), 'n': int(len(d))}


# io
def write(surfs, path):
    """Write surfaces to .json (portable) or .npz.

    Parameters
    ----------
    surfs : dict of name -> Surf, or list of Surf
    path : str or Path
    """
    path = Path(path)
    surfs = list(surfs.values()) if isinstance(surfs, dict) else list(surfs)
    if path.suffix == '.json':
        path.write_text(json.dumps({'surfaces': [s.to_dict() for s in surfs]}, indent=1))
    elif path.suffix == '.npz':
        arr = {}
        for i, s in enumerate(surfs):
            d = s.to_dict()
            arr[f'{i}/meta'] = json.dumps({k: d[k] for k in ('name', 'kind', 'degree', 'shape', 'err')})
            arr[f'{i}/knots_u'], arr[f'{i}/knots_v'], arr[f'{i}/control_points'] = s.tu, s.tv, s.P
            if s.rational:
                arr[f'{i}/weights'] = s.w
            if s.trim is not None:
                arr[f'{i}/trim'] = s.trim
        np.savez(path, **arr)
    else:
        raise ValueError(f"unknown spline format {path.suffix!r}; use .json or .npz")
    return path


def read(path):
    """Read surfaces written by ``write``; returns dict name -> Surf."""
    path = Path(path)
    if path.suffix == '.json':
        out = [Surf.from_dict(d) for d in json.loads(path.read_text())['surfaces']]
    else:
        z = np.load(path)
        out = []
        for i in sorted({int(k.split('/')[0]) for k in z.files}):
            m = json.loads(str(z[f'{i}/meta']))
            g = lambda k: z[f'{i}/{k}'] if f'{i}/{k}' in z.files else None
            out.append(Surf(g('knots_u'), g('knots_v'), *m['degree'], g('control_points'), g('weights'),
                            g('trim'), m['name'], m['err']))
    return {s.name: s for s in out}
