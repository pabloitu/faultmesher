from dataclasses import dataclass, field
from typing import Optional, Literal, List
import warnings

import numpy as np


# Warn when the fault's trace bends more than this many degrees away from
# the straight start-to-end direction. Past this point a single rigid dip
# vector is a poor model for the patch.
MAX_TRACE_BEND = 20.0


def clean_polyline(xy, label, tol=1e-6):
    """Reject non-finite vertices and drop repeated consecutive ones.

    Parameters
    ----------
    xy : (n, d) array
    label : str
        Prefix for error messages.
    tol : float
        Vertices closer than ``tol`` times the polyline extent are repeats.

    Returns
    -------
    (m, d) array with m >= 2.
    """
    xy = np.asarray(xy, dtype=float)
    if not np.isfinite(xy).all():
        raise ValueError(f"{label}: coordinates contain NaN or inf")
    ext = max(float(np.ptp(xy, axis=0).max()) if len(xy) else 0.0, 1e-300)
    keep = np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > tol * ext]
    if not keep.all():
        warnings.warn(f"{label}: dropped {int((~keep).sum())} repeated vertices",
                      RuntimeWarning, stacklevel=4)
        xy = xy[keep]
    if len(xy) < 2:
        raise ValueError(f"{label}: need at least 2 distinct points")
    return np.ascontiguousarray(xy)


def looks_lonlat(xy, depth_span):
    """True when x, y fit in degrees and span far less than the depth range."""
    xy = np.asarray(xy, dtype=float)[:, :2]
    return bool((np.abs(xy[:, 0]) <= 180).all() and (np.abs(xy[:, 1]) <= 90).all()
                and np.ptp(xy, axis=0).max() < 20 and depth_span > 100)


@dataclass
class Fault:
    """A single fault: along-strike control polyline, depth extent, dip.

    The fault dips to the right of the trace walked in the order given
    (right-hand rule on strike). Reverse the trace to flip the dip side.

    Parameters
    ----------
    name : str
        Identifier. Used as the tag on every triangle generated from
        this fault. Must be unique within a FaultSystem.
    trace : (n, 2) array_like
        Control points in the horizontal plane, ordered along-strike.
    top_depth, bottom_depth : float
        z of the top and bottom edges. bottom_depth must be strictly
        less than top_depth.
    dip : float
        Dip angle in degrees from horizontal. 90 = vertical.
    curve_type : {"spline", "polyline"}
        How to interpret the control points.
    spline_resample : float, optional
        Only with curve_type="spline". Linearly resamples the trace at
        this spacing before feeding it to the spline. Smaller values
        keep the curve closer to the original polyline.
    """

    name: str
    trace: np.ndarray
    top_depth: float = 0.0
    bottom_depth: float = -15000.0
    dip: float = 90.0
    curve_type: Literal["spline", "polyline"] = "spline"
    spline_resample: Optional[float] = None

    def __post_init__(self):
        self.trace = np.ascontiguousarray(self.trace, dtype=float)
        if self.trace.ndim != 2 or self.trace.shape[1] != 2:
            raise ValueError(
                f"Fault {self.name!r}: trace must be shape (n, 2), "
                f"got {self.trace.shape}"
            )
        self.trace = clean_polyline(self.trace, f"Fault {self.name!r}")
        if looks_lonlat(self.trace, self.top_depth - self.bottom_depth):
            warnings.warn(
                f"Fault {self.name!r}: trace coordinates look like lon/lat degrees; "
                f"faultmesher works in projected metres (set crs in the YAML or use faultmesher.io)",
                RuntimeWarning, stacklevel=3)
        from shapely.geometry import LineString
        if not LineString(self.trace).is_simple:
            raise ValueError(f"Fault {self.name!r}: trace crosses itself")

        if self.bottom_depth >= self.top_depth:
            raise ValueError(
                f"Fault {self.name!r}: bottom_depth ({self.bottom_depth}) "
                f"must be less than top_depth ({self.top_depth})"
            )
        if not 0 < self.dip <= 90:
            raise ValueError(
                f"Fault {self.name!r}: dip must be in (0, 90], got {self.dip}"
            )

        if self.curve_type not in ("spline", "polyline"):
            raise ValueError(
                f"Fault {self.name!r}: curve_type must be 'spline' or 'polyline'"
            )
        if self.spline_resample is not None:
            if self.curve_type != "spline":
                raise ValueError(
                    f"Fault {self.name!r}: spline_resample only applies "
                    f"when curve_type='spline'"
                )
            if self.spline_resample <= 0:
                raise ValueError(
                    f"Fault {self.name!r}: spline_resample must be positive, "
                    f"got {self.spline_resample}"
                )

        if self.dip != 90.0 and len(self.trace) > 2:
            self._warn_if_too_bent()

    def _warn_if_too_bent(self):
        seg = np.diff(self.trace, axis=0)
        seg_unit = seg / np.linalg.norm(seg, axis=1, keepdims=True)
        walk = self.trace[-1] - self.trace[0]
        walk_unit = walk / np.linalg.norm(walk)
        cos = np.clip(seg_unit @ walk_unit, -1, 1)
        max_bend = np.rad2deg(np.arccos(cos)).max()
        if max_bend > MAX_TRACE_BEND:
            warnings.warn(
                f"Fault {self.name!r}: trace bends up to {max_bend:.1f} deg "
                f"away from the straight start-to-end direction. A single "
                f"rigid dip vector may give a poor fit; consider splitting "
                f"the trace into multiple faults.",
                RuntimeWarning, stacklevel=3,
            )

    def dip_direction(self):
        """Horizontal unit vector in the down-dip direction.

        Perpendicular to the straight start-to-end direction of the trace,
        on its right side (RHR on strike). None for vertical faults.
        """
        if self.dip == 90.0:
            return None
        walk = self.trace[-1] - self.trace[0]
        walk /= np.linalg.norm(walk)
        return np.array([walk[1], -walk[0]])

    def bottom_offset(self):
        """Horizontal (dx, dy) shift from top-edge to bottom-edge."""
        if self.dip == 90.0:
            return np.zeros(2)
        depth = self.top_depth - self.bottom_depth
        return depth / np.tan(np.deg2rad(self.dip)) * self.dip_direction()

    def resampled_trace(self):
        """Trace as the mesher should consume it.

        When spline_resample is set, the polyline is linearly interpolated
        so consecutive points sit no further apart than spline_resample.
        Endpoints are always preserved. Otherwise the original trace is
        returned unchanged.
        """
        if self.spline_resample is None:
            return self.trace
        seg_len = np.linalg.norm(np.diff(self.trace, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg_len)])
        n_new = int(np.ceil(cum[-1] / self.spline_resample)) + 1
        s = np.linspace(0.0, cum[-1], n_new)
        return np.column_stack([
            np.interp(s, cum, self.trace[:, 0]),
            np.interp(s, cum, self.trace[:, 1]),
        ])


@dataclass
class FaultSystem:
    """A collection of faults sharing a target edge length.

    Faults are meshed independently. If two faults share a trace endpoint,
    the resulting meshes will have near-duplicate vertices along the shared
    edge; call SurfaceMesh.merge_meshes (or pass intersections="weld" to
    mesh_surface) to weld them.

    Parameters
    ----------
    cl : float
        System-wide target edge length.
    """

    cl: float = 2000.0
    faults: List[Fault] = field(default_factory=list)

    def __post_init__(self):
        if self.cl <= 0:
            raise ValueError(f"cl must be positive, got {self.cl}")

    def add(self, fault):
        if any(f.name == fault.name for f in self.faults):
            raise ValueError(f"duplicate fault name: {fault.name!r}")
        self.faults.append(fault)
        return fault

    def build_surface_mesh(self, **kwargs):
        if not self.faults:
            raise ValueError("FaultSystem has no faults to mesh")
        from faultmesher.gmsh_backend import mesh_surface
        return mesh_surface(self, **kwargs)

    def to_splines(self, **kwargs):
        """One smooth B-spline/NURBS surface per fault (see ``spline.fit``).

        Returns
        -------
        dict of name -> spline.Surf
        """
        from faultmesher.spline import fit
        return {f.name: fit(f, **kwargs) for f in self.faults}

    def trim_intersections(self, gap=1500.0, endpoint_frac=0.15):
        """Pull abutting trace tips back so fault surfaces stay disjoint.

        Where a fault trace ends on another trace (a T-junction, or a
        tip overshooting past a neighbour), the two extruded surfaces
        interpenetrate: they occupy the same rock, and triangle
        centroids from each can end up arbitrarily close, which shows
        up as a poorly conditioned influence matrix. This trims the
        abutting tip back by ``gap`` so the surfaces are separated.

        Only intersections that fall near a tip of one of the two
        traces are trimmed. A true X crossing, where both traces are
        cut mid-segment, is a modelling question rather than a
        geometric defect, so it is reported and left alone.

        Modifies the traces in place. Call before ``build_surface_mesh``.

        Parameters
        ----------
        gap : float
            Distance in trace units to pull the tip back from the
            intersection. Around one target edge length is reasonable.
        endpoint_frac : float
            An intersection counts as "near a tip" when it lies within
            this fraction of the trace length from either end.

        Returns
        -------
        dict
            ``n_trimmed`` and ``skipped``, a list of
            ``(name_a, name_b, reason)`` for intersections left alone.
        """
        from itertools import combinations
        from shapely.geometry import LineString
        from shapely.ops import substring
        import faultmesher

        by_name = {f.name: f for f in self.faults if isinstance(f, Fault)}
        lines = {n: LineString(f.trace) for n, f in by_name.items()}

        n_trimmed = 0
        skipped = []
        for a, b in combinations(lines, 2):
            la, lb = lines[a], lines[b]
            if not la.intersects(lb):
                continue
            ip = la.intersection(lb)
            if ip.geom_type != "Point":
                skipped.append((a, b, ip.geom_type))
                continue

            fa = la.project(ip) / la.length
            fb = lb.project(ip) / lb.length
            da, db = min(fa, 1 - fa), min(fb, 1 - fb)
            if min(da, db) > endpoint_frac:
                skipped.append((a, b, "mid-segment crossing"))
                continue

            victim, frac, line = (a, fa, la) if da <= db else (b, fb, lb)
            s = line.project(ip)
            trimmed = (substring(line, s + gap, line.length) if frac < 0.5
                       else substring(line, 0.0, max(s - gap, 0.0)))
            if trimmed.length < gap:
                skipped.append((victim, "-", "would be shorter than gap"))
                continue
            lines[victim] = trimmed
            n_trimmed += 1

        for name, line in lines.items():
            by_name[name].trace = np.asarray(line.coords, dtype=float)

        faultmesher.log(
            f"trim_intersections: trimmed {n_trimmed} trace(s), "
            f"{len(skipped)} left alone"
        )
        for entry in skipped:
            faultmesher.log(f"  left alone: {entry[0]} / {entry[1]} ({entry[2]})")
        return {"n_trimmed": n_trimmed, "skipped": skipped}

    def snap_tips(self, tol):
        """Move trace tips that nearly touch another trace onto it.

        A tip that stops short of another trace (by up to ``tol``) is moved
        to the closest point of that trace; a tip that overshoots it (by
        up to ``tol``) is cut back to the crossing. With
        ``intersections="conform"`` this turns near-junctions into exact
        T or L junctions instead of slivers. Modifies traces in place.

        Parameters
        ----------
        tol : float
            Largest gap or overshoot to snap, in trace units.

        Returns
        -------
        int
            Number of tips moved.
        """
        from shapely.geometry import LineString, Point
        from shapely.ops import nearest_points
        import faultmesher

        n = 0
        tr = [f for f in self.faults if isinstance(f, Fault)]
        for f in tr:
            for k in (0, -1):
                tip = Point(f.trace[k])
                line = LineString(f.trace)
                cross, near = [], []
                for g in tr:
                    if g is f:
                        continue
                    other = LineString(g.trace)
                    ip = line.intersection(other)
                    for q in getattr(ip, "geoms", [ip]):
                        if q.geom_type == "Point" and 0 < tip.distance(q) <= tol:
                            cross.append((tip.distance(q), q.coords[0]))
                    d = tip.distance(other)
                    if 0 < d <= tol:
                        near.append((d, nearest_points(tip, other)[1].coords[0]))
                if cross or near:
                    f.trace[k] = min(cross or near)[1]
                    n += 1
        faultmesher.log(f"snap_tips: moved {n} tip(s)")
        return n

    @classmethod
    def from_yaml(cls, path):
        """Load a FaultSystem from a YAML file.

        Layout (only ``cl`` and at least one fault, inline or imported, are
        required)::

            version: 1
            cl: 2000
            crs: {in: EPSG:4326, out: EPSG:32719}   # inline x, y given in `in`
            faults:
              - name: main                  # kind: trace (default)
                trace: [[0, 0], [1000, 500], [2000, 0]]
                top_depth: 0
                bottom_depth: -8000
                dip: 70
                curve_type: spline
              - kind: contours              # isocurves, edges or profiles
                name: slab
                contours: slab_contours.csv # or inline [[[x, y, z], ...], ...]
              - kind: listric
                name: detachment
                trace: [[0, 0], [20000, 0]]
                depths: [0, -4000, -12000]
                dips: [70, 45, 20]
              - kind: pointcloud
                name: cloud
                points: events.csv          # or inline [[x, y, z], ...]
                frame: plane
              - kind: gridded
                name: slab2
                source: slab2.tif
                in_crs: EPSG:4326
                out_crs: EPSG:32719
            imports:                        # whole files through faultmesher.io
              - file: faults.shp            # .shp .geojson .gpkg: read_table
                columns: {dip: average_dip}
              - file: model.xml             # OpenQuake NRML: read_nrml
              - file: cfm.ts                # TSurf, STL, VTK: read_mesh
            trim_intersections: true        # or {gap: 2500, endpoint_frac: 0.15}

        Relative paths are taken from the YAML file's folder.
        """
        import yaml
        from pathlib import Path
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls._from_dict(data, source=str(path), base=Path(path).parent)

    def to_yaml(self, path, trim_intersections=None):
        """Write the system to a YAML file readable by from_yaml.

        Every fault kind is written with its geometry inline (point clouds
        and contours included), except gridded faults, which keep their
        raster path. ``trim_intersections`` is written through verbatim.
        """
        import yaml
        data = {"version": 1, "cl": float(self.cl), "faults": [_entry(f) for f in self.faults]}
        if trim_intersections:
            data["trim_intersections"] = (
                True if trim_intersections is True else dict(trim_intersections)
            )
        with open(path, "w") as fh:
            yaml.safe_dump(data, fh, sort_keys=False)

    @classmethod
    def _from_dict(cls, data, source="<dict>", base=None):
        from pathlib import Path
        if not isinstance(data, dict):
            raise ValueError(f"{source}: top level must be a mapping")
        if "cl" not in data:
            raise ValueError(f"{source}: missing required key 'cl'")
        known = {"version", "cl", "crs", "faults", "imports", "trim_intersections"}
        unknown = [k for k in data if k not in known]
        if unknown:
            raise ValueError(f"{source}: unknown top-level key(s): {unknown}")
        if data.get("version", 1) != 1:
            raise ValueError(f"{source}: unsupported version {data['version']!r}")
        entries = data.get("faults") or []
        imports = data.get("imports") or []
        if not isinstance(entries, list) or not isinstance(imports, list):
            raise ValueError(f"{source}: 'faults' and 'imports' must be lists")
        if not entries and not imports:
            raise ValueError(f"{source}: 'faults' must be a non-empty list (or give 'imports')")
        crs = data.get("crs") or {}
        if crs and (not isinstance(crs, dict) or set(crs) - {"in", "out"} or len(crs) != 2):
            raise ValueError(f"{source}: crs must be {{in: ..., out: ...}}")
        base = Path(base) if base is not None else Path(".")

        sys_ = cls(cl=float(data["cl"]))
        for i, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise ValueError(f"{source}: faults[{i}] must be a mapping")
            kind = entry.get("kind", "trace")
            try:
                if kind not in PARSERS:
                    raise ValueError(f"unknown kind {kind!r}; expected one of {sorted(PARSERS)}")
                fault = PARSERS[kind](entry, crs, base)
            except ValueError as e:
                raise ValueError(f"{source}: faults[{i}]: {e}") from None
            sys_.add(fault)
        for i, imp in enumerate(imports):
            try:
                for fault in _import(imp, crs, base):
                    sys_.add(fault)
            except (ValueError, OSError, KeyError) as e:
                raise ValueError(f"{source}: imports[{i}]: {e}") from None

        trim = data.get("trim_intersections")
        if trim:
            kw = {} if trim is True else dict(trim)
            bad = [k for k in kw if k not in ("gap", "endpoint_frac")]
            if bad:
                raise ValueError(
                    f"{source}: trim_intersections: unknown key(s): {bad}"
                )
            if "gap" not in kw:
                kw["gap"] = sys_.cl
            sys_.trim_intersections(**kw)

        return sys_


def _check_keys(entry, required, allowed):
    missing = [k for k in required if k not in entry]
    if missing:
        raise ValueError(f"missing key(s): {missing}")
    unknown = [k for k in entry if k not in allowed]
    if unknown:
        raise ValueError(f"unknown key(s): {unknown}")


def _xy(a, crs):
    a = np.asarray(a, dtype=float)
    if not crs:
        return a
    from faultmesher.io import project
    return project(a, crs["in"], crs["out"])


def _path(v, base):
    from pathlib import Path
    return str(base / v) if isinstance(v, str) and not Path(v).is_absolute() else v


def _parse_trace_entry(entry, crs=None, base=None):
    required = ("name", "trace", "top_depth", "bottom_depth")
    allowed = required + ("kind", "dip", "curve_type", "spline_resample")
    _check_keys(entry, required, allowed)
    return Fault(
        name=entry["name"],
        trace=_xy(entry["trace"], crs),
        top_depth=float(entry["top_depth"]),
        bottom_depth=float(entry["bottom_depth"]),
        dip=float(entry.get("dip", 90.0)),
        curve_type=entry.get("curve_type", "spline"),
        spline_resample=(float(entry["spline_resample"])
                         if "spline_resample" in entry else None),
    )


def _parse_gridded_entry(entry, crs=None, base=None):
    from faultmesher.gridded import GriddedFault
    required = ("name", "source", "in_crs", "out_crs")
    allowed = required + ("kind", "bbox", "max_depth", "depth_units",
                          "boundary_step", "boundary_smooth",
                          "depth_smooth_km", "extend_to_surface",
                          "trench_strike", "trench_strike_tol")
    _check_keys(entry, required, allowed)
    kw = {k: entry[k] for k in allowed[4:] if k in entry and k != "kind"}
    if kw.get("bbox") is not None:
        kw["bbox"] = (tuple(kw["bbox"][0]), tuple(kw["bbox"][1]))
    return GriddedFault(name=entry["name"], source=_path(entry["source"], base or __import__("pathlib").Path(".")),
                        in_crs=entry["in_crs"], out_crs=entry["out_crs"], **kw)


def _parse_pointcloud_entry(entry, crs=None, base=None):
    from pathlib import Path
    from faultmesher.pointcloud import PointCloudFault
    required = ("name", "points")
    allowed = required + ("kind", "frame", "boundary", "boundary_smooth", "boundary_step", "zmax")
    _check_keys(entry, required, allowed)
    pts = entry["points"]
    if isinstance(pts, str):
        from faultmesher.pointcloud import _load_points
        pts = _load_points(_path(pts, base or Path(".")))
    pts = _xy(pts, crs)
    fr = entry.get("frame", "xy")
    if isinstance(fr, dict):
        fr = (fr["c"], fr["R"])
    kw = {k: entry[k] for k in ("boundary", "boundary_smooth", "boundary_step", "zmax") if k in entry}
    return PointCloudFault(name=entry["name"], points=pts, frame=fr, **kw)


def _parse_contours_entry(entry, crs=None, base=None):
    from pathlib import Path
    from faultmesher.contour import ContourFault, read_contours
    required = ("name", "contours")
    allowed = required + ("kind", "curve_type", "ruled")
    _check_keys(entry, required, allowed)
    cs = entry["contours"]
    if isinstance(cs, str):
        cs = read_contours(_path(cs, base or Path(".")))
    cs = [_xy(c, crs) for c in cs]
    return ContourFault(entry["name"], cs, curve_type=entry.get("curve_type", "spline"),
                        ruled=bool(entry.get("ruled", False)))


def _parse_listric_entry(entry, crs=None, base=None):
    from faultmesher.contour import ContourFault
    required = ("name", "trace", "depths", "dips")
    allowed = required + ("kind", "top_depth", "n_levels", "curve_type")
    _check_keys(entry, required, allowed)
    return ContourFault.from_trace(entry["name"], _xy(entry["trace"], crs), entry["depths"], entry["dips"],
                                   top_depth=entry.get("top_depth"), n_levels=int(entry.get("n_levels", 12)),
                                   curve_type=entry.get("curve_type", "spline"))


PARSERS = {"trace": _parse_trace_entry, "gridded": _parse_gridded_entry, "pointcloud": _parse_pointcloud_entry,
           "contours": _parse_contours_entry, "listric": _parse_listric_entry}


def _import(imp, crs, base):
    from pathlib import Path
    from faultmesher import io
    if not isinstance(imp, dict) or "file" not in imp:
        raise ValueError("each import needs a 'file'")
    kw = {k: v for k, v in imp.items() if k != "file"}
    f = Path(_path(imp["file"], base))
    ext = f.suffix.lower()
    out_crs = kw.pop("out_crs", crs.get("out") if crs else None)
    if ext in (".shp", ".geojson", ".json", ".gpkg"):
        kw.setdefault("in_crs", crs.get("in", "EPSG:4326") if crs else "EPSG:4326")
        return io.read_table(f, out_crs=out_crs, **kw)
    if ext in (".xml", ".nrml"):
        if out_crs is None:
            raise ValueError("NRML imports need crs.out (or out_crs)")
        return io.read_nrml(f, out_crs, **kw)
    if crs and "in_crs" not in kw:
        kw["in_crs"] = crs["in"]
    return io.read_mesh(f, out_crs=out_crs, **kw)


def _entry(f):
    """YAML mapping of any fault kind."""
    from dataclasses import fields
    from faultmesher.contour import ContourFault
    from faultmesher.gridded import GriddedFault
    from faultmesher.pointcloud import PointCloudFault
    if isinstance(f, Fault):
        return {"name": f.name, "trace": f.trace.tolist(), "top_depth": float(f.top_depth),
                "bottom_depth": float(f.bottom_depth), "dip": float(f.dip), "curve_type": f.curve_type,
                **({"spline_resample": float(f.spline_resample)} if f.spline_resample is not None else {})}
    if isinstance(f, ContourFault):
        return {"kind": "contours", "name": f.name, "contours": [c.tolist() for c in f.contours],
                "curve_type": f.curve_type, "ruled": bool(f.ruled)}
    if isinstance(f, PointCloudFault):
        d = {"kind": "pointcloud", "name": f.name, "points": f.points.tolist()}
        d["frame"] = f.frame if isinstance(f.frame, str) else {"c": np.asarray(f.frame[0]).tolist(),
                                                               "R": np.asarray(f.frame[1]).tolist()}
        if f.boundary is not None:
            d["boundary"] = np.asarray(f.boundary).tolist()
        for k in ("boundary_smooth", "boundary_step", "zmax"):
            if getattr(f, k, None) is not None:
                d[k] = float(getattr(f, k))
        return d
    if isinstance(f, GriddedFault):
        d = {"kind": "gridded"}
        for fl in fields(f):
            v = getattr(f, fl.name)
            if v is not None:
                d[fl.name] = [list(map(float, b)) for b in v] if fl.name == "bbox" else v
        return d
    raise TypeError(f"cannot write {type(f).__name__} to YAML")
