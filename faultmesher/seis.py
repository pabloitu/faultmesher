"""Fault surfaces from hypocentres: clustering, coplanar merging and SVR fitting.

Ported from SURF (Alongi et al., 2025, SRL, https://doi.org/10.1785/0220250126;
https://code.usgs.gov/esc/surf, public domain). The RANSAC plane fit follows
pyRANSAC-3D (https://github.com/leomariga/pyRANSAC-3D, Apache-2.0).

Coordinates are projected metres with z positive up (depths negative).
Needs scikit-learn: ``pip install "faultmesher[seis]"``.
"""
from dataclasses import dataclass, field

import numpy as np


def _sk():
    try:
        import sklearn
    except ImportError as e:
        raise ImportError('scikit-learn is needed: pip install "faultmesher[seis]"') from e
    return sklearn


def project(lon, lat, depth_km, crs=None):
    """Lon/lat/depth to projected (n, 3) metres, z up.

    Parameters
    ----------
    lon, lat, depth_km : array-like
    crs : str, optional
        Target CRS. Defaults to the UTM zone of the catalogue centre.

    Returns
    -------
    xyz : (n, 3) ndarray
    crs : str
    """
    from pyproj.aoi import AreaOfInterest
    from pyproj.database import query_utm_crs_info
    from faultmesher.gridded import project as proj
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    if crs is None:
        lo, la = float(np.mean(lon)), float(np.mean(lat))
        info = query_utm_crs_info(datum_name="WGS 84", area_of_interest=AreaOfInterest(lo, la, lo, la))
        crs = f"EPSG:{info[0].code}"
    x, y = proj(lon, lat, "EPSG:4326", crs)
    return np.c_[x, y, -1e3 * np.asarray(depth_km, float)], crs


def strike_dip(n):
    """Strike and dip (degrees, right-hand rule) of a plane normal."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    if n[2] > 0:
        n = -n
    return (np.degrees(np.arctan2(n[0], n[1])) + 90) % 360, np.degrees(np.arccos(np.clip(-n[2], -1, 1)))


def planarity(xyz):
    """Ratio of the two smallest principal spreads of a cloud.

    Near 0 for a thin sheet, whose normal is well defined; near 1 for a
    line-like cloud (a long, narrow band of aftershocks), whose dip the
    points do not constrain.
    """
    ev = np.linalg.svd(np.cov((np.asarray(xyz, float) - np.mean(xyz, axis=0)).T))[1]
    return float(np.sqrt(ev[2] / ev[1]))


def frame(xyz, vertical_if=None, min_dip=None):
    """Fault-plane frame of a point cloud.

    Parameters
    ----------
    xyz : (n, 3) array
    vertical_if : float, optional
        If ``planarity(xyz)`` exceeds this, the dip is taken as
        unconstrained and the plane is the vertical one through the
        cloud's long axis.
    min_dip : float, optional
        Likewise if the fitted plane dips less than this (degrees).

    Returns
    -------
    c : (3,) ndarray
        Centroid.
    R : (3, 3) ndarray
        Rows are the strike, down-dip and (downward) normal unit vectors, so
        ``(xyz - c) @ R.T`` gives along-strike, down-dip and off-plane
        coordinates.
    """
    xyz = np.asarray(xyz, float)
    c = xyz.mean(axis=0)
    v = np.linalg.svd(np.cov((xyz - c).T))[2]
    n = v[-1]
    if ((vertical_if is not None and planarity(xyz) > vertical_if)
            or (min_dip is not None and strike_dip(n)[1] < min_dip)):
        n = np.cross(v[0], [0.0, 0.0, 1.0])
        n /= np.linalg.norm(n)
    st, dp = np.radians(strike_dip(n))
    s = np.array([np.sin(st), np.cos(st), 0.0])
    d = np.cos(dp) * np.array([np.cos(st), -np.sin(st), 0.0]) + np.array([0, 0, -np.sin(dp)])
    return c, np.vstack([s, d, np.cross(s, d)])


def ransac(xyz, tol=500.0, n_iter=500, seed=None, chunk=100, min_dip=0.0, k=None):
    """Plane with the most points within ``tol`` of it, from random triplets.

    Parameters
    ----------
    xyz : (n, 3) array
    tol : float
        Inlier distance.
    n_iter : int
        Trial planes.
    seed : int or Generator, optional
    chunk : int
        Trial planes scored at once (memory).
    min_dip : float
        Only consider planes dipping at least this much (degrees).
    k : int, optional
        Draw each triplet from a point and two of its ``k`` nearest
        neighbours, so trials follow local structure instead of joining
        distant events.

    Returns
    -------
    normal : (3,) ndarray
    d : float
        Offset in ``normal . x + d = 0``.
    inliers : ndarray of int
    """
    xyz = np.asarray(xyz, float)
    rng = np.random.default_rng(seed)
    if k:
        from scipy.spatial import cKDTree
        a = rng.integers(len(xyz), size=n_iter)
        nb = cKDTree(xyz).query(xyz[a], k=min(k, len(xyz)))[1]
        j = np.argsort(rng.random((n_iter, nb.shape[1] - 1)), axis=1)[:, :2] + 1
        idx = np.c_[a, np.take_along_axis(nb, j, axis=1)]
    else:
        idx = np.array([rng.choice(len(xyz), 3, replace=False) for _ in range(n_iter)])
    tri = xyz[idx]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(nrm, axis=1)
    ok = ln > 1e-8
    nrm, tri = nrm[ok] / ln[ok, None], tri[ok]
    ok = np.abs(nrm[:, 2]) <= np.cos(np.radians(min_dip)) + 1e-12
    nrm, tri = nrm[ok], tri[ok]
    if not len(nrm):
        return np.array([1.0, 0, 0]), 0.0, np.array([], int)
    off = -np.einsum("ij,ij->i", nrm, tri[:, 0])
    cnt = np.concatenate([(np.abs(nrm[i:i + chunk] @ xyz.T + off[i:i + chunk, None]) <= tol).sum(axis=1)
                          for i in range(0, len(nrm), chunk)])
    b = int(np.argmax(cnt))
    return nrm[b], float(off[b]), np.flatnonzero(np.abs(xyz @ nrm[b] + off[b]) <= tol)


def planes(xyz, tol=300.0, min_size=100, eps=1500.0, min_dip=30.0, flat=0.35, contrast=2.0, n_iter=3000, k=30,
           max_planes=100, seed=None):
    """Label hypocentres by the fault planes they line up on (sequential RANSAC).

    Repeatedly finds the plane holding the most remaining events within
    ``tol``, splits its inliers into patches connected within ``eps``,
    and keeps the patches that have ``min_size`` events, are sheets
    (``planarity`` below ``flat``) and stand out of their surroundings:
    over the patch, the events within ``tol`` of the plane must be
    ``contrast`` times denser than those between ``tol`` and ``3 * tol``
    (a slice through a diffuse cloud has no contrast). Their events are
    removed and the search goes on. Unlike density clustering, events are grouped by the
    plane they sit on, so a fault network is split at its junctions and
    a diffuse cloud is left out.

    Parameters
    ----------
    xyz : (n, 3) array
    tol : float
        Inlier distance, about the location error, metres.
    min_size : int
        Smallest patch kept.
    eps : float
        Linking distance between events of one patch, metres.
    min_dip : float
        Shallowest plane searched, degrees. Hypocentres in a
        depth band line up on horizontal planes; raise this to skip them.
    flat : float
        Largest ``planarity`` of a kept patch.
    contrast : float
        Smallest density contrast of a kept patch.
    n_iter, k : int
        RANSAC trials and neighbours (see ``ransac``).
    max_planes : int
    seed : int, optional

    Returns
    -------
    (n,) int ndarray
        Labels 0..m-1, -1 for events on no plane.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    xyz = np.asarray(xyz, float)
    rng = np.random.default_rng(seed)
    left, out, m = np.arange(len(xyz)), np.full(len(xyz), -1), 0
    for _ in range(3 * max_planes):
        if len(left) < min_size or m >= max_planes:
            break
        nrm, off, inl = ransac(xyz[left], tol, n_iter, seed=rng, min_dip=min_dip, k=k)
        if len(inl) < min_size:
            break
        idx = left[inl]
        pr = cKDTree(xyz[idx]).query_pairs(eps, output_type="ndarray").reshape(-1, 2)
        comp = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])),
                                               shape=(len(idx), len(idx))), directed=False)[1]
        taken = np.zeros(len(idx), bool)
        dist = xyz[left] @ nrm + off
        e1 = np.cross(nrm, [0.0, 0.0, 1.0]) if abs(nrm[2]) < 0.99 else np.array([1.0, 0, 0])
        e1 /= np.linalg.norm(e1)
        uv = xyz[left] @ np.c_[e1, np.cross(nrm, e1)]
        for c in np.unique(comp):
            j = comp == c
            if j.sum() < min_size or planarity(xyz[idx[j]]) >= flat:
                continue
            lo, hi = uv[inl[j]].min(axis=0), uv[inl[j]].max(axis=0)
            box = np.all((uv >= lo) & (uv <= hi), axis=1)
            core = np.sum(box & (np.abs(dist) <= tol))
            shell = np.sum(box & (np.abs(dist) > tol) & (np.abs(dist) <= 3 * tol))
            if core >= contrast * shell / 2:
                out[idx[j]] = m
                m += 1
                taken |= j
        drop = idx[taken] if taken.any() else idx[comp == np.bincount(comp).argmax()]
        left = np.setdiff1d(left, drop)
    return out


def cluster(xyz, min_size=50, **kw):
    """HDBSCAN labels of hypocentres; -1 is noise. ``kw`` goes to sklearn's HDBSCAN."""
    _sk()
    from sklearn.cluster import HDBSCAN
    kw.setdefault("n_jobs", -1)
    return HDBSCAN(min_cluster_size=min_size, **kw).fit(np.asarray(xyz, float)).labels_


def merge(xyz, labels, tol=500.0, n_iter=500, k=11, angle=40.0, keep_single=False, seed=None):
    """Merge neighbouring clusters that are close to coplanar.

    Each cluster gets a RANSAC plane and its centroid. A cluster links to
    each of its ``k`` nearest clusters whose score ``(1 - |e . n|) |n' . n|``
    exceeds ``cos(angle)``, where ``e`` is the unit vector between
    centroids and ``n``, ``n'`` the normals. Linked clusters are merged by
    connected components.

    Parameters
    ----------
    xyz : (n, 3) array
    labels : (n,) int array
        From ``cluster``; -1 is noise.
    tol : float
        RANSAC inlier distance in metres.
    n_iter : int
        RANSAC trials per cluster.
    k : int
        Neighbours searched per cluster, itself included.
    angle : float
        Coplanarity threshold in degrees.
    keep_single : bool
        Keep clusters that link to none. SURF drops them (they are not fitted).
    seed : int, optional

    Returns
    -------
    (n,) int ndarray
        New labels, 0..m-1, -1 for noise and dropped clusters.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import KDTree
    xyz, labels = np.asarray(xyz, float), np.asarray(labels)
    ids = np.unique(labels[labels >= 0])
    m = len(ids)
    if m == 0:
        return np.full(len(labels), -1)
    rng = np.random.default_rng(seed)
    nrm = np.array([ransac(xyz[labels == i], tol, n_iter, seed=rng)[0] for i in ids])
    org = np.array([xyz[labels == i].mean(axis=0) for i in ids])
    kk = min(k, m)
    nb = KDTree(org).query(org, k=kk)[1].reshape(m, kk)
    thr = np.cos(np.radians(angle))
    a, b = [], []
    for i in range(m):
        e = org[i] - org[nb[i]]
        e /= np.linalg.norm(e, axis=1)[:, None] + 1e-3
        sc = (1 - np.abs(e @ nrm[i])) * np.abs(nrm[nb[i]] @ nrm[i])
        if kk > 1 and sc[1:].max() > thr:
            j = nb[i][sc > thr]
            a += [i] * len(j)
            b += list(j)
    linked = np.zeros(m, bool)
    linked[a] = linked[b] = True
    g = coo_matrix((np.ones(len(a) + m), (np.r_[a, np.arange(m)], np.r_[b, np.arange(m)])), shape=(m, m))
    comp = connected_components(g, directed=False)[1]
    if not keep_single:
        comp = np.where(linked, comp, -1)
    keep = np.unique(comp[comp >= 0])
    comp = np.where(comp >= 0, np.searchsorted(keep, comp), -1)
    out = np.full(len(labels), -1)
    for i, c in zip(ids, comp):
        out[labels == i] = c
    return out


@dataclass
class Fit:
    """An SVR surface in a fault-plane frame (see ``fit``)."""

    c: np.ndarray
    R: np.ndarray
    svr: object
    box: tuple
    zlim: tuple
    params: dict
    misfit: np.ndarray = field(repr=False)

    @property
    def strike(self):
        return strike_dip(self.R[2])[0]

    @property
    def dip(self):
        return strike_dip(self.R[2])[1]

    def surface(self, uv):
        """Points of the surface at in-plane (along-strike, down-dip) coordinates."""
        uv = np.asarray(uv, float)
        return self.c + np.c_[uv, self.svr.predict(uv)] @ self.R

    def columns(self, spacing=500.0, reach=True):
        """Down-dip columns of the surface cut exactly at ``zlim``.

        Parameters
        ----------
        spacing : float
            Grid step, metres.
        reach : bool
            Extend each column down-dip until it reaches both levels of
            ``zlim`` (the fault then spans, e.g., the surface to 15 km, as
            for a half-space); otherwise only the fitted box is used.

        Returns
        -------
        list of (k, 3) arrays
            Points of each column from top to bottom; the first and last
            lie on the cut levels where the column crosses them.
        """
        u0, u1, v0, v1 = self.box
        if reach:
            sd = max(-self.R[1, 2], 0.05)
            v0 = min(v0, (self.c[2] - self.zlim[1]) / sd - 2 * spacing)
            v1 = max(v1, (self.c[2] - self.zlim[0]) / sd + 2 * spacing)
        vs = np.arange(v0, v1 + spacing, spacing)
        out = []
        for u in np.arange(u0, u1 + spacing, spacing):
            p = self.surface(np.c_[np.full(len(vs), u), vs])
            z = p[:, 2]
            k = np.flatnonzero((z <= self.zlim[1]) & (z >= self.zlim[0]))
            if len(k) < 2:
                continue
            col = p[k]
            for i, lev, j in ((k[0], self.zlim[1], k[0] - 1), (k[-1], self.zlim[0], k[-1] + 1)):
                if 0 <= j < len(z) and (z[j] - lev) * (z[i] - lev) <= 0 and z[j] != z[i]:
                    t = (lev - z[i]) / (z[j] - z[i])
                    q = p[i] + t * (p[j] - p[i])
                    q[2] = lev
                    col = np.r_[[q], col] if lev == self.zlim[1] else np.r_[col, [q]]
            out.append(col)
        return out

    def grid(self, spacing=500.0, reach=True):
        """Gridded surface points within ``zlim``, with the cut edges (see ``columns``)."""
        return np.concatenate(self.columns(spacing, reach))

    def outline(self, spacing=500.0, reach=True):
        """Outline of the cut surface in this fit's in-plane coordinates."""
        cols = [(c - self.c) @ self.R[:2].T for c in self.columns(spacing, reach)]
        return np.r_[[c[0] for c in cols], [c[-1] for c in cols[::-1]]]

    def fault(self, name, spacing=500.0, reach=True, **kw):
        """A ``PointCloudFault`` from the grid, meshed in this fit's plane.

        Its outline follows the cut at ``zlim`` (top edge on the upper
        level, e.g. 0 for a half-space) and no node is lifted above it.
        """
        from faultmesher.pointcloud import PointCloudFault
        kw.setdefault("boundary", self.outline(spacing, reach))
        kw.setdefault("zmax", self.zlim[1])
        return PointCloudFault(name=name, points=self.grid(spacing, reach), frame=(self.c, self.R), **kw)


def fit(xyz, n_iter=5, xtrap=0.1, zmin=-15000.0, zmax=0.0, dist=None, seed=None, vertical_if=None, min_dip=None,
        **kw):
    """Fit a smooth surface to one cluster of hypocentres.

    The points are rotated into their best-fit plane (PCA), the off-plane
    offset is regressed on the in-plane coordinates with an RBF SVR whose
    ``C`` and ``epsilon`` come from a randomized cross-validated search, and
    the fit is extended ``xtrap`` of the cluster size beyond its extent.

    Parameters
    ----------
    xyz : (n, 3) array
    n_iter : int
        Parameter draws in the randomized search.
    xtrap : float
        Extension beyond the data, as a fraction of its along-strike and
        down-dip size.
    zmin, zmax : float
        Depth window kept by ``Fit.grid``, metres, z up.
    dist : dict, optional
        Search distributions; defaults to SURF's ``C ~ U(1, 101)``,
        ``epsilon ~ U(50, 650)``.
    seed : int, optional
    vertical_if : float, optional
        See ``frame``: above this planarity the surface is fitted about
        the vertical plane through the cluster's long axis.
    min_dip : float, optional
        See ``frame``: the same if the fitted plane dips less than this.
    **kw
        Passed to ``RandomizedSearchCV``.

    Returns
    -------
    Fit
    """
    _sk()
    from scipy.stats import uniform
    from sklearn.model_selection import RandomizedSearchCV
    from sklearn.svm import SVR
    xyz = np.asarray(xyz, float)
    c, R = frame(xyz, vertical_if, min_dip)
    uvw = (xyz - c) @ R.T
    dist = dist or {"C": uniform(1, 100), "epsilon": uniform(50, 600)}
    cv = RandomizedSearchCV(SVR(kernel="rbf", gamma="scale"), dist, n_iter=n_iter, random_state=seed, **kw)
    cv.fit(uvw[:, :2], uvw[:, 2])
    lo, hi = uvw[:, :2].min(axis=0), uvw[:, :2].max(axis=0)
    ext = xtrap * (hi - lo)
    box = (lo[0] - ext[0], hi[0] + ext[0], lo[1] - ext[1], hi[1] + ext[1])
    mis = np.abs(uvw[:, 2] - cv.best_estimator_.predict(uvw[:, :2]))
    return Fit(c, R, cv.best_estimator_, box, (zmin, zmax), dict(cv.best_params_), mis)


def join(xyz, labels, angle=15.0, off=500.0, gap=2000.0, flat=0.2, absorb=None):
    """Merge patches that belong to one fault.

    Two patches are candidates when their planes are within ``angle``
    degrees, each centroid is within ``off`` of the other's plane, and
    their closest events are within ``gap``. Candidates are merged one
    pair at a time, closest planes first, and only if the merged patch is
    still a sheet (``planarity`` below ``flat``); planes are refitted
    after each merge. A fault cut into many small patches (by gaps in the
    seismicity or by RANSAC's tolerance) comes back as one, while parallel
    strands that together would make a slab stay apart.

    With ``absorb``, a last pass then folds each smaller patch into a
    larger one when they are within ``angle``, the small patch's events
    lie within ``absorb`` of the larger plane (median) and over its
    extent: parallel strands of one damage zone become one fault.

    Returns
    -------
    (n,) int ndarray
        New labels, 0..m-1, -1 kept.
    """
    from scipy.spatial import cKDTree
    xyz, lab = np.asarray(xyz, float), np.asarray(labels).copy()
    cos = np.cos(np.radians(angle))
    ids = [int(i) for i in np.unique(lab[lab >= 0])]
    pts = {i: xyz[lab == i] for i in ids}

    def geo(p):
        c = p.mean(axis=0)
        return c, np.linalg.svd(np.cov((p - c).T))[2][-1]

    g = {i: geo(pts[i]) for i in ids}
    tried = set()
    while True:
        best = None
        for x in ids:
            for y in ids:
                if y <= x or (x, y) in tried:
                    continue
                (cx, nx), (cy, ny) = g[x], g[y]
                d = max(abs((cy - cx) @ nx), abs((cx - cy) @ ny))
                if abs(nx @ ny) >= cos and d <= off and (best is None or d < best[0]):
                    best = (d, x, y)
        if best is None:
            break
        _, x, y = best
        tried.add((x, y))
        if cKDTree(pts[x]).query(pts[y], distance_upper_bound=gap)[0].min() > gap:
            continue
        p = np.r_[pts[x], pts[y]]
        if planarity(p) >= flat:
            continue
        pts[x], g[x] = p, geo(p)
        lab[lab == y] = x
        ids.remove(y)
        del pts[y], g[y]
        tried = {t for t in tried if x not in t}
    if absorb:
        for x in sorted(ids, key=lambda i: -len(pts[i])):
            if x not in pts:
                continue
            c, n = g[x]
            e = np.linalg.svd(np.cov((pts[x] - c).T))[2][:2]
            uv = (pts[x] - c) @ e.T
            lo, hi = uv.min(axis=0) - gap, uv.max(axis=0) + gap
            for y in sorted(pts, key=lambda i: -len(pts[i])):
                if y == x or len(pts[y]) > len(pts[x]) or abs(n @ g[y][1]) < cos:
                    continue
                q = (pts[y] - c) @ e.T
                if (np.median(np.abs((pts[y] - c) @ n)) <= absorb
                        and np.mean(np.all((q >= lo) & (q <= hi), axis=1)) > 0.8):
                    lab[lab == y] = x
                    del pts[y]
    keep = np.unique(lab[lab >= 0])
    return np.where(lab >= 0, np.searchsorted(keep, lab), -1)


def surfaces(xyz, n, tol=2000.0, min_dip=60.0, eps=3000.0, n_iter=10, grow=0.3, link=None, k=None, sub=2000,
             fit_kw=None, seed=None):
    """A fixed number of large, possibly curved faults explaining a catalogue.

    Starts from the ``n`` planes that each hold the most events within
    ``tol`` (sequential RANSAC, planes steeper than ``min_dip``; events
    within ``3 * tol`` of a found plane are left out of the next search, so
    the next plane is another fault, not a parallel slice), then
    alternates: fit a smooth surface to each fault's events (``fit``, in
    its own plane frame, so the fault may bend), and give every event to
    the nearest surface within ``tol`` over that surface's extent, keeping
    only the largest group of a fault's events linked within ``eps`` (so a
    far cluster that happens to sit on the extended plane is not taken). A bent
    fault is followed as one surface instead of being cut into straight
    pieces.

    Parameters
    ----------
    xyz : (n, 3) array
    n : int
        Number of faults, e.g. 2 main ruptures and 1 secondary.
    tol : float
        Width of a fault's event band (half), metres: about the damage
        zone plus the location error.
    min_dip : float
        Shallowest plane, degrees: starting planes, and each fault's frame
        (a band of events wider than it is deep would otherwise fit flat).
    eps : float
        Linking distance between events of one fault, metres.
    n_iter : int
        Assign and refit rounds.
    grow : float
        Extension of each surface beyond its events while iterating, as a
        fraction of its size, so a fault can follow its band of events
        round a bend.
    link : float, optional
        Then join faults that continue each other: strikes within ``link``
        degrees and the closest events of the two, within ``eps``, near
        an end of each (a bent fault found as two pieces).
    k : int, optional
        Neighbours for the starting RANSAC triplets (see ``ransac``); local
        triplets find long, thin bands of events, global ones find large
        planes through a compact sequence.
    sub : int
        Events used per surface fit while iterating (SVR cost grows with
        the square of the events).
    fit_kw : dict, optional
        Passed to the final ``fit`` of each fault.
    seed : int, optional

    Returns
    -------
    labels : (n,) int ndarray
        0..n-1, -1 for events on no fault.
    fits : dict of int to Fit
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    xyz = np.asarray(xyz, float)
    rng = np.random.default_rng(seed)
    lab, left = np.full(len(xyz), -1), np.arange(len(xyz))
    for j in range(n):
        nrm, off, inl = ransac(xyz[left], tol, 3000, seed=rng, min_dip=min_dip, k=k)
        lab[left[inl]] = j
        left = left[np.abs(xyz[left] @ nrm + off) > 3 * tol]

    def quick(p, final=False):
        if len(p) > sub and not final:
            p = p[rng.choice(len(p), sub, replace=False)]
        if final:
            return fit(p, seed=seed, **{"min_dip": min_dip, **(fit_kw or {})})
        return fit(p, n_iter=1, xtrap=grow, dist={"C": [50.0], "epsilon": [tol / 4]}, seed=seed, min_dip=min_dip)

    for it in range(n_iter + 1):
        last = it == n_iter
        fits = {j: quick(xyz[lab == j], last) for j in range(n) if np.sum(lab == j) >= 10}
        if last:
            break
        d = np.full((len(xyz), n), np.inf)
        for j, f in fits.items():
            uvw = (xyz - f.c) @ f.R.T
            u0, u1, v0, v1 = f.box
            k = (uvw[:, 0] >= u0) & (uvw[:, 0] <= u1) & (uvw[:, 1] >= v0) & (uvw[:, 1] <= v1)
            d[k, j] = np.abs(uvw[k, 2] - f.svr.predict(uvw[k, :2]))
        new = np.where(d.min(axis=1) <= tol, d.argmin(axis=1), -1)
        for j in range(n):
            k = np.flatnonzero(new == j)
            if len(k) > 1:
                pr = cKDTree(xyz[k]).query_pairs(eps, output_type="ndarray").reshape(-1, 2)
                comp = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])),
                                                       shape=(len(k), len(k))), directed=False)[1]
                new[k[comp != np.bincount(comp).argmax()]] = -1
        if np.array_equal(new, lab):
            fits = {j: quick(xyz[lab == j], True) for j in range(n) if np.sum(lab == j) >= 10}
            break
        lab = new
    if link:
        ids = sorted(fits)
        root = {j: j for j in ids}

        def top(j):
            while root[j] != j:
                j = root[j]
            return j

        for x in ids:
            for y in ids:
                if y <= x:
                    continue
                fx, fy = fits[x], fits[y]
                if abs((fx.strike - fy.strike + 90) % 180 - 90) > link:
                    continue
                px, py = xyz[lab == x], xyz[lab == y]
                dd, iy = cKDTree(py).query(px)
                ix = int(np.argmin(dd))
                if dd[ix] > eps:
                    continue
                ux, uy = (px - fx.c) @ fx.R[0], (py - fy.c) @ fy.R[0]
                end = lambda u, i: min(u[i] - u.min(), u.max() - u[i]) < 0.15 * np.ptp(u)
                if end(ux, ix) and end(uy, iy[ix]):
                    root[top(y)] = top(x)
        groups = sorted({top(j) for j in ids})
        new = np.full(len(lab), -1)
        for k, g in enumerate(groups):
            new[np.isin(lab, [j for j in ids if top(j) == g])] = k
        if len(groups) < len(ids):
            lab = new
            fits = {k: quick(xyz[lab == k], True) for k in range(len(groups))}
    return lab, fits


def split(xyz, labels, seg):
    """Cut clusters longer than ``seg`` (map view) into pieces along their long axis.

    A long, straight-ish rupture often holds several strands or bends; one
    surface fitted to all of it can lie flat. Pieces of at most ``seg``
    metres along the cluster's horizontal principal axis are fitted
    separately.

    Returns
    -------
    (n,) int ndarray
        New labels, 0..m-1, -1 kept.
    """
    xyz, labels = np.asarray(xyz, float), np.asarray(labels)
    out, m = np.full(len(labels), -1), 0
    for i in np.unique(labels[labels >= 0]):
        k = np.flatnonzero(labels == i)
        xy = xyz[k, :2] - xyz[k, :2].mean(axis=0)
        s = xy @ np.linalg.svd(np.cov(xy.T))[0][:, 0]
        n = max(1, int(np.ceil(np.ptp(s) / seg)))
        b = np.minimum(((s - s.min()) / (np.ptp(s) + 1e-9) * n).astype(int), n - 1)
        out[k] = m + b
        m += n
    return out


def run(xyz, min_size=50, merge_kw=None, fit_kw=None, seed=None, seg=None, min_fit=None, planes_kw=None,
        join_kw=None, **kw):
    """Cluster, merge and fit a catalogue.

    Parameters
    ----------
    xyz : (n, 3) array
    min_size : int
        HDBSCAN minimum cluster size.
    merge_kw, fit_kw : dict, optional
        Passed to ``merge`` and ``fit``.
    seed : int, optional
    seg : float, optional
        Split merged clusters longer than this (metres) before fitting.
    min_fit : int, optional
        Fit only clusters with at least this many events; defaults to
        ``min_size``.
    planes_kw : dict, optional
        Group events with ``planes`` (sequential RANSAC) instead of SURF's
        HDBSCAN clustering and coplanar merging; better for dense
        aftershock sequences, where density clusters are blobs.
    join_kw : dict, optional
        Then merge patches of one fault with ``join``.
    **kw
        Passed to ``cluster`` (e.g. ``cluster_selection_method="leaf"``,
        which separates the faults of a dense aftershock sequence that
        the default lumps together).

    Returns
    -------
    labels : (n,) int ndarray
        Labels of the fitted clusters, -1 for events in no fault.
    fits : dict of int to Fit
    """
    xyz = np.asarray(xyz, float)
    if planes_kw is not None:
        lab = planes(xyz, min_size=min_size, seed=seed, **planes_kw)
    else:
        lab = merge(xyz, cluster(xyz, min_size, **kw), seed=seed, **(merge_kw or {}))
    if join_kw is not None:
        lab = join(xyz, lab, **join_kw)
    if seg:
        lab = split(xyz, lab, seg)
    ids = [i for i in np.unique(lab[lab >= 0]) if np.sum(lab == i) >= (min_fit or min_size)]
    lab = np.where(np.isin(lab, ids), lab, -1)
    return lab, {int(i): fit(xyz[lab == i], seed=seed, **(fit_kw or {})) for i in ids}
