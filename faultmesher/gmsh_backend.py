import warnings

import numpy as np

import faultmesher
from faultmesher.mesh import SurfaceMesh


# gmsh 2D algorithm codes (see Mesh.Algorithm in gmsh docs)
ALGORITHMS = {
    "mesh_adapt": 1,
    "automatic": 2,
    "delaunay": 5,
    "frontal_delaunay": 6,
    "bamg": 7,
}
DEFAULT_ALGORITHM = "delaunay"
INTERSECTIONS = ("weld", "conform", "none")
DEFAULT_INTERSECTIONS = "weld"
TRIANGLE_TYPE = 2


def mesh_surface(sys, algorithm=DEFAULT_ALGORITHM, optimize=True,
                 verbose=False, intersections=DEFAULT_INTERSECTIONS,
                 merge_tolerance=None, write_msh=None, tip_tol=None,
                 proximity=None, min_size=None, check=True):
    """Mesh a FaultSystem with gmsh's OCC kernel.

    Each fault is meshed as an independent ruled surface (top edge from
    the trace, bottom edge a rigid down-dip copy). Faults sharing a
    trace endpoint produce near-duplicate vertices along their shared
    edge.

    Parameters
    ----------
    sys : FaultSystem
    algorithm : str or int
        Gmsh 2D meshing algorithm. Accepts a name from
        ``ALGORITHMS`` or any raw gmsh integer code.
    optimize : bool
        Run the Netgen optimizer after generation.
    verbose : bool
        Let gmsh print to stdout.
    intersections : {"weld", "conform", "none"}
        "weld" calls merge_meshes after generation to fuse near-duplicate
        vertices within `merge_tolerance` of each other. "conform"
        fragments the faults against each other before meshing, so
        faults that cross or meet, at the surface or at depth, share
        nodes and edges along the intersection line; gridded and point-cloud
        faults enter as fitted B-spline surfaces (``_solidify``). "none"
        leaves the meshes independent.
    merge_tolerance : float, optional
        Distance threshold for "weld". Defaults to 0.1 * sys.cl.
    write_msh : str, optional
        Path to also save the raw .msh file (for inspection in gmsh GUI).
    tip_tol : float, optional
        Only with "conform". A trace fault whose tip runs into another
        trace fault within a few ``tip_tol`` at every shared depth, even
        if it only reaches it at depth, is made to end exactly on it: the
        tip is extended just past the farthest crossing, cut there, and the
        overshoot dropped. Pieces narrower than ``tip_tol`` that a crossing
        cuts off along a tip, top or bottom edge are dropped as well. This
        turns near junctions (tips or buried tops a few tens of metres
        off, worse at depth for non-vertical faults) into clean ones
        instead of slivers.
    proximity : float, optional
        Size elements by distance: on each trace fault the element size is
        at most ``proximity`` times the distance to the nearest other trace
        fault, and for buried tops to the free surface z = 0. This keeps
        nearby faults at a few elements apart, which near-singular
        quadrature and expansion (QBX) schemes need, and grades the size
        smoothly toward junctions. Gridded and point-cloud faults are
        lifted after meshing, so they are left out.
    min_size : float, optional
        Floor of the proximity size. Defaults to cl / 10.
    check : bool
        Run ``SurfaceMesh.check`` and warn about degenerate triangles,
        self-intersections, non-manifold or flipped edges, and (with
        "conform") faults crossing without shared nodes.

    Returns
    -------
    SurfaceMesh
        Combined mesh with per-cell tags set to each triangle's fault name.
    """
    import gmsh

    if intersections not in INTERSECTIONS:
        raise ValueError(
            f"intersections must be one of {INTERSECTIONS}, "
            f"got {intersections!r}"
        )
    algo_code = _algorithm_code(algorithm)

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
        gmsh.option.setNumber("Mesh.Algorithm", algo_code)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 1)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 1)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        if intersections == "conform":
            gmsh.option.setNumber("Geometry.ToleranceBoolean", 1e-6 * sys.cl)
        gmsh.model.add("fault_system")

        faults = list(sys.faults)
        tips = {}
        if intersections == "conform" and tip_tol:
            faults, tips = _extend_tips(faults, tip_tol)

        point_size = {}
        surf_tags_by_name = []
        z_lifters = {}
        solid = {}
        for fault in faults:
            tags, lifter = _add_any_fault(gmsh, fault, sys.cl, point_size)
            surf_tags_by_name.append((fault.name, tags))
            if lifter is not None:
                z_lifters[fault.name] = lifter

        if intersections == "conform":
            for i, (name, tags) in enumerate(surf_tags_by_name):
                if name in z_lifters:
                    solid[name] = z_lifters.pop(name)
                    f = next(f for f in faults if f.name == name)
                    surf_tags_by_name[i] = (name, _solidify(gmsh, tags, solid[name], sys.cl, f))
            surf_tags_by_name = _fragment(gmsh, surf_tags_by_name, z_lifters)
            if tips:
                surf_tags_by_name = _drop_overshoot(gmsh, surf_tags_by_name, tips, sys.cl, tip_tol)
        gmsh.model.occ.synchronize()
        if intersections == "conform":
            gmsh.model.mesh.setSize(gmsh.model.getEntities(0), sys.cl)
            owner = {t: n for n, ts in surf_tags_by_name for t in ts}
            thin = set()
            for _, t in gmsh.model.getEntities(2):
                b = gmsh.model.getBoundary([(2, t)], oriented=False)
                h = 2 * gmsh.model.occ.getMass(2, t) / sum(gmsh.model.occ.getMass(1, abs(c)) for _, c in b)
                if h < sys.cl / 20:
                    thin.add(owner.get(t, "?"))
                elif h < sys.cl:
                    pts = gmsh.model.getBoundary([(2, t)], oriented=False, recursive=True)
                    gmsh.model.mesh.setSize(pts, h)
            if thin:
                warnings.warn(
                    f"slivers of width < cl/20 on {sorted(thin)}: a trace tip or a crossing "
                    f"sits very close to another fault or edge; FaultSystem.snap_tips may fix it",
                    RuntimeWarning, stacklevel=3)
        else:
            for pt, cl in point_size.items():
                gmsh.model.mesh.setSize([(0, pt)], cl)
        if proximity:
            _proximity_field(gmsh, surf_tags_by_name, faults, z_lifters, sys.cl, proximity,
                             min_size if min_size is not None else sys.cl / 10)
        for i, (name, tags) in enumerate(surf_tags_by_name):
            phys = gmsh.model.addPhysicalGroup(2, tags, tag=i + 1)
            gmsh.model.setPhysicalName(2, phys, name)

        gmsh.model.mesh.generate(2)
        if optimize:
            gmsh.model.mesh.optimize("Netgen")
        if write_msh:
            gmsh.write(write_msh)

        surf = _extract(gmsh)
    finally:
        gmsh.finalize()

    for name in solid:
        zmax = getattr(next(f for f in faults if f.name == name), "zmax", None)
        if zmax is not None:
            m = surf.tag_mask(name)
            ids = np.setdiff1d(surf.ien[m].ravel(), surf.ien[~m].ravel())
            surf.xyz[ids, 2] = np.minimum(surf.xyz[ids, 2], zmax)

    for name, lifter in z_lifters.items():
        mask = surf.tag_mask(name)
        node_ids = np.unique(surf.ien[mask].ravel())
        v = lifter(surf.xyz[node_ids])
        if v.ndim == 2:
            surf.xyz[node_ids] = v
        else:
            surf.xyz[node_ids, 2] = v

    for fault in sys.faults:
        if getattr(fault, "extend_to_surface", False):
            _extend_to_surface(surf, fault)

    if intersections == "weld" or (intersections == "conform" and z_lifters):
        tol = merge_tolerance if merge_tolerance is not None else min(
            0.1 * sys.cl, 0.25 * float(np.percentile(surf.edge_lengths(), 1)))
        surf.merge_meshes(tolerance=tol)
    elif intersections == "conform" and solid:
        surf.merge_meshes(tolerance=1e-4 * sys.cl)

    if check:
        bad = {k: v for k, v in surf.check(conformed=intersections == "conform").items() if v}
        if bad:
            warnings.warn(f"mesh defects: {bad}; see SurfaceMesh.check", RuntimeWarning, stacklevel=3)

    faultmesher.log(
        f"mesh_surface: {surf.n_cells} tris, {surf.n_points} pts, "
        f"{len(sys.faults)} fault(s), algorithm={algorithm}, "
        f"intersections={intersections}"
    )
    return surf


def _extend_tips(faults, tol, levels=7, reach=3):
    """Extend trace tips that run into another trace fault.

    A tip qualifies for another trace fault sharing at least half its
    depth range when its strike line, from ``tol`` (at most a quarter of
    the trace) behind the tip, meets that fault within ``reach * tol`` ahead
    at every depth (``reach`` = 3) and lies ahead of the tip at some. This covers
    head-on T-junctions as well as tips that stop short at the surface
    but cross the other fault at depth (or the reverse). The tip is moved
    past the farthest of those crossings by ``tol``, so the extended tip
    edge goes through the other fault from top to bottom. Returns the
    faults (extended copies where needed) and, per trace fault, its tip
    edges as ``(top, bottom, extension)``.
    """
    from dataclasses import replace
    from shapely.geometry import LineString
    from faultmesher.fault import Fault
    trace = [f for f in faults if isinstance(f, Fault)]
    lines = {f.name: (f.resampled_trace(), f.bottom_offset(), f.top_depth, f.bottom_depth) for f in trace}
    out, tips = [], {}
    for f in faults:
        if not isinstance(f, Fault):
            out.append(f)
            continue
        tr = f.resampled_trace().copy()
        off = np.r_[f.bottom_offset(), f.bottom_depth - f.top_depth]
        h = f.top_depth - f.bottom_depth
        new = []
        back = min(tol, 0.25 * np.linalg.norm(np.diff(tr, axis=0), axis=1).sum())
        for k, j in ((0, 1), (-1, -2)):
            u = tr[k] - tr[j]
            u /= np.linalg.norm(u)
            ext = 0.0
            for g, (gt, go, g0, g1) in lines.items():
                lo, hi = max(f.bottom_depth, g1), min(f.top_depth, g0)
                if g == f.name or hi - lo < 0.5 * h:
                    continue
                d = []
                for z in np.linspace(lo, hi, levels):
                    a = tr[k] + off[:2] * (f.top_depth - z) / h
                    x = LineString([a - back * u, a + reach * tol * u]).intersection(
                        LineString(gt + go * (g0 - z) / (g0 - g1)))
                    pts = [q for q in getattr(x, "geoms", [x]) if not q.is_empty and q.geom_type == "Point"]
                    if not pts:
                        break
                    d.append(min((np.asarray(q.coords[0]) - a) @ u for q in pts))
                if len(d) == levels and max(d) > 0:
                    e = max(d) + tol
                    ext = e if not ext else min(ext, e)
            tr[k] = tr[k] + ext * u
            new.append((k, ext))
        if any(e for _, e in new):
            f = replace(f, trace=tr, spline_resample=None)
            off = np.r_[f.bottom_offset(), f.bottom_depth - f.top_depth]
        tips[f.name] = [(np.r_[tr[k], f.top_depth], np.r_[tr[k], f.top_depth] + off, e) for k, e in new]
        out.append(f)
    return out, tips


def _drop_overshoot(gmsh, tags_by_name, tips, cl, tol):
    """Remove edge pieces left by crossings: overshoots and slivers.

    An edge piece is a fragment cut off by another fault (one of its
    curves is shared with or embedded in another fault) with two corners
    on a tip edge, or on the top or bottom edge, of its own fault. It is
    dropped if it lies in the extension of an extended tip, or if it is
    narrower than ``tol`` (twice area over perimeter) and holds less than
    half of the fault.
    """
    occ = gmsh.model.occ
    occ.synchronize()
    owner = {t: n for n, ts in tags_by_name for t in ts}
    by_curve = {}
    for _, c in gmsh.model.getEntities(1):
        by_curve[c] = {owner.get(f) for f in gmsh.model.getAdjacencies(1, c)[0]}
    for t, n in owner.items():
        for d, c in gmsh.model.mesh.getEmbedded(2, t):
            if d == 1:
                by_curve.setdefault(c, set()).add(n)
    out, miss = [], []
    for n, ts in tags_by_name:
        if n not in tips:
            out.append((n, ts))
            continue
        area = {t: occ.getMass(2, t) for t in ts}
        orig = sum(area.values()) - sum(e * np.linalg.norm(b - a) for a, b, e in tips[n])
        z0, z1 = tips[n][0][0][2], tips[n][0][1][2]
        keep, hit = [], set()
        for t in ts:
            curves = [abs(c) for _, c in gmsh.model.getBoundary([(2, t)], oriented=False)]
            curves += [c for d, c in gmsh.model.mesh.getEmbedded(2, t) if d == 1]
            cut = any(by_curve.get(c, set()) - {n, None} for c in curves)
            pts = [np.array(gmsh.model.getValue(0, p, []))
                   for _, p in gmsh.model.getBoundary([(2, t)], oriented=False, recursive=True)]
            thin = 2 * area[t] / sum(occ.getMass(1, abs(c)) for _, c in gmsh.model.getBoundary(
                [(2, t)], oriented=False)) < tol and area[t] < 0.5 * orig
            drop = False
            for i, (top, bot, ext) in enumerate(tips[n]):
                u = (bot - top) / np.linalg.norm(bot - top)
                if sum(np.linalg.norm(np.cross(p - top, u)) < 1e-6 * cl for p in pts) < 2:
                    continue
                if cut and ((ext and area[t] < 1.5 * (ext + tol) * np.linalg.norm(bot - top)) or thin):
                    drop = True
                    hit.add(i)
            for z in (z0, z1):
                if cut and thin and sum(abs(p[2] - z) < 1e-6 * cl for p in pts) >= 2:
                    drop = True
            if drop:
                occ.remove([(2, t)], recursive=True)
            else:
                keep.append(t)
        miss += [n for i, (_, _, e) in enumerate(tips[n]) if e and i not in hit]
        out.append((n, keep))
    if miss:
        warnings.warn(f"tip_tol: tips of {sorted(set(miss))} were extended but not cut back; "
                      f"they are longer than drawn", RuntimeWarning, stacklevel=4)
    return out


def _solidify(gmsh, tags, lifter, cl, fault):
    """Replace flat placeholder faces by smooth 3D surfaces that OCC can cut.

    Gridded and point-cloud faults are built flat and lifted after meshing,
    which keeps them out of OCC's boolean operations. For "conform" each
    flat face is rebuilt as a B-spline surface (``spline.fit_points``)
    trimmed by the face's outline in parameter space: fitted to the cloud
    itself for point-cloud faults, and to the lifted face sampled ``cl / 2``
    apart for gridded ones. About one control point per ``3 cl``: denser
    nets make OCC miss parts of the intersection curves. The surface is cut
    at the highest and lowest data level; in a plane frame the outline
    points that sit at those levels are first pushed ``cl`` past them down
    dip, so a flat top or bottom (z = 0, or a fit's ``zmin``) comes out
    exactly flat and level with trace faults that start there. Mesh nodes stay on this surface, so
    crossing faults share them exactly; it differs from the lifted surface
    by the fit error.
    """
    from shapely import Polygon, contains_xy
    from faultmesher.spline import fit_points
    occ = gmsh.model.occ
    occ.synchronize()
    fr = getattr(fault, "frame", "xy")
    frame = "xy" if isinstance(fr, str) else fr
    out = []
    for t in tags:
        loop = []
        for _, c in gmsh.model.getBoundary([(2, t)], oriented=True):
            a, b = [p for _, p in gmsh.model.getBoundary([(1, abs(c))], oriented=False)]
            loop.append(b if c < 0 else a)
        xy = np.array([gmsh.model.getValue(0, p, []) for p in loop])[:, :2]
        lo, hi = xy.min(axis=0), xy.max(axis=0)
        if hasattr(fault, "points"):
            pts = fault.points
        else:
            h = max(cl / 2, np.sqrt(np.prod(hi - lo) / 20000))
            gx, gy = np.meshgrid(np.arange(lo[0], hi[0] + h, h), np.arange(lo[1], hi[1] + h, h))
            g = np.c_[gx.ravel(), gy.ravel()]
            g = np.r_[xy, g[contains_xy(Polygon(xy), g[:, 0], g[:, 1])]]
            v = lifter(np.c_[g, np.zeros(len(g))])
            pts = v if v.ndim == 2 else np.c_[g, v]
        zt, zb = pts[:, 2].max(), pts[:, 2].min()
        bnd = xy
        if not isinstance(fr, str):
            from scipy.spatial import cKDTree
            q = (pts - fr[0]) @ fr[1].T
            z = pts[cKDTree(q[:, :2]).query(xy)[1], 2]
            tol = 1e-3 * cl
            up = np.sign(fr[1][1, 2]) * cl
            bnd = xy + np.c_[np.zeros(len(xy)), up * (z >= zt - tol) - up * (z <= zb + tol)]
        lo, hi = bnd.min(axis=0), bnd.max(axis=0)
        n = np.clip(np.round((hi - lo) / (3 * cl)).astype(int) + 3, 6, 30)
        srf = fit_points(pts, n_ctrl=tuple(n), frame=frame, boundary=bnd, smooth=1e-5, name=fault.name)
        occ.remove([(2, t)], recursive=True)
        tag = _add_bspline(occ, srf)
        e = srf.P.reshape(-1, 3)
        lo3, hi3 = e.min(0) - cl, e.max(0) + cl
        box = [(3, occ.addBox(lo3[0], lo3[1], z0, *(hi3[:2] - lo3[:2]), dz))
               for z0, dz in ((zt, max(hi3[2] - zt, cl)), (min(lo3[2], zb - cl), zb - min(lo3[2], zb - cl)))]
        cut, _ = occ.cut([(2, tag)], box)
        out += [t for d, t in cut if d == 2]
    return out


def _add_bspline(occ, s):
    """A trimmed B-spline surface in OCC from a ``spline.Surf``."""
    nu, nv = s.shape
    pts = [occ.addPoint(*s.P[i, j]) for j in range(nv) for i in range(nu)]
    ku, mu = np.unique(s.tu, return_counts=True)
    kv, mv = np.unique(s.tv, return_counts=True)
    tr = np.clip(s.trim, 0, 1)
    tr = tr[np.r_[True, np.linalg.norm(np.diff(tr, axis=0), axis=1) > 1e-9]]
    if np.linalg.norm(tr[-1] - tr[0]) < 1e-9:
        tr = tr[:-1]
    tp = [occ.addPoint(u, v, 0) for u, v in tr]
    wire = occ.addWire([occ.addLine(tp[k], tp[(k + 1) % len(tp)]) for k in range(len(tp))])
    tag = occ.addBSplineSurface(pts, nu, degreeU=s.p, degreeV=s.q, knotsU=list(ku), knotsV=list(kv),
                                multiplicitiesU=list(mu), multiplicitiesV=list(mv), wireTags=[wire],
                                wire3D=False)
    occ.remove([(0, p) for p in pts + tp])
    return tag


def _fragment(gmsh, tags_by_name, lifted):
    """Cut the 3D (trace) fault surfaces at their mutual intersections.

    Returns ``tags_by_name`` with each fault's surfaces replaced by its
    fragments. Lifted faults still sit flat at z=0 and are left out.
    """
    solid = [(n, t) for n, t in tags_by_name if n not in lifted]
    obj = [(2, t) for _, ts in solid for t in ts]
    if len(solid) < 2:
        return tags_by_name
    _, kids = gmsh.model.occ.fragment(obj[:1], obj[1:])
    it = iter(kids)
    new = {n: sorted({t for _ in ts for d, t in next(it) if d == 2}) for n, ts in solid}
    seen = {}
    for n, ts in new.items():
        for t in ts:
            if t in seen:
                raise ValueError(f"faults {seen[t]!r} and {n!r} overlap in the same plane; "
                                 f"conforming meshes need them disjoint or only touching")
            seen[t] = n
    return [(n, new.get(n, ts)) for n, ts in tags_by_name]


def _proximity_field(gmsh, tags_by_name, faults, lifted, cl, c, hmin):
    """Background size field: c * distance to other faults (and z = 0 for buried tops)."""
    fld = gmsh.model.mesh.field
    by = {f.name: f for f in faults}
    rigid = [(n, t) for n, t in tags_by_name if n not in lifted]
    per = []
    for name, tags in rigid:
        other = [t for n, ts in rigid if n != name for t in ts]
        terms = []
        if other:
            d = fld.add("Distance")
            fld.setNumbers(d, "SurfacesList", other)
            fld.setNumber(d, "Sampling", 100)
            terms.append(f"F{d}")
        f = by.get(name)
        if f is not None and getattr(f, "top_depth", 0.0) < 0:
            terms.append("Abs(z)")
        if not terms:
            continue
        dist = terms[0] if len(terms) == 1 else f"Min({terms[0]}, {terms[1]})"
        m = fld.add("MathEval")
        fld.setString(m, "F", f"Max({hmin}, Min({cl}, {c} * {dist}))")
        r = fld.add("Restrict")
        fld.setNumber(r, "InField", m)
        fld.setNumbers(r, "SurfacesList", tags)
        fld.setNumber(r, "IncludeBoundary", 1)
        per.append(r)
    if per:
        mn = fld.add("Min")
        fld.setNumbers(mn, "FieldsList", per)
        fld.setAsBackgroundMesh(mn)


def _add_any_fault(gmsh, fault, cl, point_size):
    """Dispatch to the appropriate per-fault builder.

    Returns a list of OCC surface tags plus an optional ``lifter``
    callable. The lifter, if not None, is invoked after meshing with
    the per-fault node coordinates and returns the corrected z values.
    """
    from faultmesher.fault import Fault
    from faultmesher.gridded import GriddedFault
    from faultmesher.pointcloud import PointCloudFault
    from faultmesher.contour import ContourFault
    if isinstance(fault, Fault):
        return _add_trace_fault(gmsh, fault, cl, point_size), None
    if isinstance(fault, ContourFault):
        return _add_contour_fault(gmsh, fault, cl, point_size), None
    if isinstance(fault, GriddedFault):
        return _add_gridded_fault(gmsh, fault, cl, point_size)
    if isinstance(fault, PointCloudFault):
        return _add_point_cloud_fault(gmsh, fault, cl, point_size)
    raise TypeError(f"unknown fault type: {type(fault).__name__}")


def _add_contour_fault(gmsh, fault, cl, point_size):
    """Loft a ContourFault through its curves (OCC ThruSections)."""
    occ = gmsh.model.occ
    wires = []
    for c in fault.contours:
        pts = [occ.addPoint(*map(float, p)) for p in c]
        for p in pts:
            point_size[p] = cl
        if fault.curve_type == "spline" and len(pts) > 2:
            cur = [occ.addSpline(pts)]
        else:
            cur = [occ.addLine(pts[k], pts[k + 1]) for k in range(len(pts) - 1)]
        wires.append(occ.addWire(cur))
    out = occ.addThruSections(wires, makeSolid=False, makeRuled=fault.ruled)
    return [t for d, t in out if d == 2]


def _add_trace_fault(gmsh, fault, cl, point_size):
    """Build a trace-based fault in OCC.

    A polyline fault is one planar quad per trace segment (the bottom edge
    is a rigid copy of the top, so each strip is flat); planar faces keep
    OCC's intersections exact, where ruled faces through polylines lost
    parts of some crossings at depth. A spline fault is a ruled surface.
    """
    occ = gmsh.model.occ
    trace = fault.resampled_trace()
    off = fault.bottom_offset()
    tz, bz = float(fault.top_depth), float(fault.bottom_depth)

    L = float(np.linalg.norm(np.diff(trace, axis=0), axis=1).sum())
    W = float(np.hypot(np.linalg.norm(fault.bottom_offset()), tz - bz))
    cl = min(cl, max(min(L, W) / 2, cl / 10))
    top_pts, bot_pts = [], []
    for x, y in trace:
        tp = occ.addPoint(float(x), float(y), tz)
        bp = occ.addPoint(float(x + off[0]), float(y + off[1]), bz)
        top_pts.append(tp)
        bot_pts.append(bp)
        point_size[tp] = cl
        point_size[bp] = cl

    if fault.curve_type != "spline":
        side = [occ.addLine(t, b) for t, b in zip(top_pts, bot_pts)]
        return [occ.addPlaneSurface([occ.addCurveLoop([
            occ.addLine(top_pts[k], top_pts[k + 1]), side[k + 1],
            occ.addLine(bot_pts[k + 1], bot_pts[k]), side[k]])])
            for k in range(len(top_pts) - 1)]

    top_curves = [occ.addSpline(top_pts)]
    bot_curves = [occ.addSpline(bot_pts)]
    top_wire = occ.addWire(top_curves)
    bot_wire = occ.addWire(bot_curves)
    result = occ.addThruSections([top_wire, bot_wire],
                                 makeSolid=False, makeRuled=True)
    return [tag for _, tag in result]


def _add_gridded_fault(gmsh, fault, system_cl, point_size):
    """Build a gridded fault: planar polygon now, lift z after meshing.

    Returns (surface_tags, lifter). The lifter samples the depth field
    at each meshed-vertex's (x, y) and returns the corrected z values.
    """
    from faultmesher.gridded import (
        read_raster, extract_boundary, resample_polygon, smooth_polygon,
        clip_polygon_to_bbox, project, unproject, smooth_depth_field,
        sample_depth,
    )

    lons, lats, Z = read_raster(fault)
    poly_ll = extract_boundary(np.isfinite(Z), lons, lats)
    if fault.bbox is not None:
        poly_ll = clip_polygon_to_bbox(poly_ll, *fault.bbox)
    px, py = project(poly_ll[:, 0], poly_ll[:, 1], fault.in_crs, fault.out_crs)
    poly_m = np.column_stack([px, py])
    step = fault.boundary_step if fault.boundary_step is not None else system_cl
    poly_m = resample_polygon(poly_m, step)
    poly_m = smooth_polygon(poly_m, fault.boundary_smooth)

    occ = gmsh.model.occ
    pts = [occ.addPoint(float(x), float(y), 0.0) for x, y in poly_m]
    for p in pts:
        point_size[p] = system_cl
    lines = [occ.addLine(pts[k], pts[(k + 1) % len(pts)])
             for k in range(len(pts))]
    loop = occ.addCurveLoop(lines)
    surf = occ.addPlaneSurface([loop])

    Z_smooth = smooth_depth_field(Z, lons, lats, fault.depth_smooth_km)

    def lifter(node_xyz):
        sample_lons, sample_lats = unproject(
            node_xyz[:, 0], node_xyz[:, 1], fault.in_crs, fault.out_crs,
        )
        return sample_depth(lons, lats, Z_smooth, sample_lons, sample_lats)

    return [surf], lifter


def _add_point_cloud_fault(gmsh, fault, system_cl, point_size):
    """Build a point-cloud fault: hull boundary, lift after meshing.

    Returns (surface_tags, lifter). The lifter interpolates z at each
    mesh vertex from the scattered cloud, or in a plane frame the
    off-plane offset, and then returns full xyz.
    """
    from faultmesher.gridded import resample_polygon, smooth_polygon
    from faultmesher.pointcloud import hull_boundary, sample_z

    plane = not isinstance(fault.frame, str)
    cloud = (fault.points - fault.frame[0]) @ fault.frame[1].T if plane else fault.points
    poly = hull_boundary(cloud[:, :2]) if fault.boundary is None else fault.boundary
    step = fault.boundary_step if fault.boundary_step is not None else system_cl
    poly = resample_polygon(poly, step)
    poly = smooth_polygon(poly, fault.boundary_smooth)

    occ = gmsh.model.occ
    pts = [occ.addPoint(float(x), float(y), 0.0) for x, y in poly]
    for p in pts:
        point_size[p] = system_cl
    lines = [occ.addLine(pts[k], pts[(k + 1) % len(pts)])
             for k in range(len(pts))]
    loop = occ.addCurveLoop(lines)
    surf = occ.addPlaneSurface([loop])

    def lifter(node_xyz):
        w = sample_z(cloud, node_xyz[:, :2])
        if not plane:
            return w if fault.zmax is None else np.minimum(w, fault.zmax)
        p = fault.frame[0] + np.c_[node_xyz[:, :2], w] @ fault.frame[1]
        if fault.zmax is not None:
            p[:, 2] = np.minimum(p[:, 2], fault.zmax)
        return p

    return [surf], lifter


def _extract(gmsh):
    """Pull the 2D mesh from gmsh, tagged by physical group."""
    node_tags, coords, _ = gmsh.model.mesh.getNodes()
    xyz = np.asarray(coords, dtype=float).reshape(-1, 3)
    tag_to_idx = {int(t): i for i, t in enumerate(node_tags)}

    ien_parts, name_parts = [], []
    for dim, ptag in gmsh.model.getPhysicalGroups(dim=2):
        name = gmsh.model.getPhysicalName(dim, ptag)
        for surf in gmsh.model.getEntitiesForPhysicalGroup(dim, ptag):
            elem_types, _, node_lists = gmsh.model.mesh.getElements(dim, int(surf))
            for et, ntags in zip(elem_types, node_lists):
                if et != TRIANGLE_TYPE:
                    continue
                tri = np.asarray(ntags, dtype=np.int64).reshape(-1, 3)
                ien_parts.append(np.vectorize(tag_to_idx.__getitem__)(tri))
                name_parts.append(np.full(len(tri), name, dtype=object))

    if not ien_parts:
        raise RuntimeError(
            "gmsh produced no triangles. Check fault geometry and cl."
        )

    ien = np.vstack(ien_parts)
    used = np.unique(ien)
    new = np.full(len(xyz), -1)
    new[used] = np.arange(len(used))
    return SurfaceMesh(xyz=xyz[used], ien=new[ien], tags=np.concatenate(name_parts))


def _algorithm_code(algorithm):
    if isinstance(algorithm, str):
        if algorithm not in ALGORITHMS:
            raise ValueError(
                f"unknown algorithm '{algorithm}'; "
                f"choose from {sorted(ALGORITHMS)} or pass an integer code"
            )
        return ALGORITHMS[algorithm]
    if isinstance(algorithm, (int, np.integer)):
        return int(algorithm)
    raise TypeError(
        f"algorithm must be a name or integer, got {type(algorithm).__name__}"
    )

def _extend_to_surface(surf, fault):
    """Add a near-vertical strip from a fault's trench edge up to z=0.

    Runs after z-lifting, so the mesh is already in its true 3D shape.
    Boundary edges are found by topology and classified with
    ``detect_trench_edges``; each trench edge gets two triangles rising
    to the free surface. New triangles carry the fault's own tag.
    """
    from collections import Counter
    from faultmesher.gridded import detect_trench_edges
    import faultmesher

    mask = surf.tag_mask(fault.name)
    counts, directed = Counter(), {}
    for tri in surf.ien[mask]:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            counts[(min(a, b), max(a, b))] += 1
            directed[(min(a, b), max(a, b))] = (a, b)
    boundary = np.array([directed[e] for e, c in counts.items() if c == 1])
    if len(boundary) == 0:
        faultmesher.log(
            f"extend_to_surface: fault {fault.name!r} has no boundary edges"
        )
        return

    is_trench = detect_trench_edges(
        surf.xyz, boundary,
        strike=fault.trench_strike,
        strike_tol=fault.trench_strike_tol,
    )
    trench = boundary[is_trench]
    faultmesher.log(
        f"extend_to_surface: fault {fault.name!r}, {len(trench)} of "
        f"{len(boundary)} boundary edges on the trench"
    )
    if len(trench) == 0:
        return

    new_xyz, new_tris, top_of = [], [], {}
    next_idx = len(surf.xyz)
    for a, b in trench:
        for v in (a, b):
            if v not in top_of:
                p = surf.xyz[v].copy()
                p[2] = 0.0
                new_xyz.append(p)
                top_of[v] = next_idx
                next_idx += 1
        ta, tb = top_of[a], top_of[b]
        new_tris.append([b, a, ta])
        new_tris.append([b, ta, tb])

    surf.xyz = np.vstack([surf.xyz, np.asarray(new_xyz, dtype=float)])
    surf.ien = np.vstack([surf.ien, np.asarray(new_tris, dtype=surf.ien.dtype)])
    surf.tags = np.concatenate([
        surf.tags, np.full(len(new_tris), fault.name, dtype=object),
    ])
    faultmesher.log(
        f"extend_to_surface: added {len(new_tris)} triangles, "
        f"{len(new_xyz)} vertices to fault {fault.name!r}"
    )