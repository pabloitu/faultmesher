from dataclasses import dataclass, field
from typing import Optional, Literal, List
import warnings

import numpy as np


# Warn when the fault's trace bends more than this many degrees away from
# the straight start-to-end direction. Past this point a single rigid dip
# vector is a poor model for the patch.
MAX_TRACE_BEND = 20.0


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
        if len(self.trace) < 2:
            raise ValueError(
                f"Fault {self.name!r}: need at least 2 control points"
            )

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

        by_name = {f.name: f for f in self.faults}
        lines = {f.name: LineString(f.trace) for f in self.faults}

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
        for f in self.faults:
            for k in (0, -1):
                tip = Point(f.trace[k])
                line = LineString(f.trace)
                cross, near = [], []
                for g in self.faults:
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

        Expected layout::

            cl: 300
            faults:
              - name: main
                trace: [[0, 0], [1000, 500], [2000, 0]]
                top_depth: 0
                bottom_depth: -8000
                dip: 70
                curve_type: spline       # optional
                spline_resample: 200     # optional

        ``cl`` and ``faults`` are required; each fault must give at least
        ``name``, ``trace``, ``top_depth`` and ``bottom_depth``. Other
        fields fall back to their Fault dataclass defaults.

        An optional top-level ``trim_intersections`` key runs
        ``FaultSystem.trim_intersections`` once every fault is loaded::

            trim_intersections: true          # gap defaults to cl

            trim_intersections:               # or set it explicitly
              gap: 2500
              endpoint_frac: 0.15
        """
        import yaml
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls._from_dict(data, source=str(path))

    def to_yaml(self, path, trim_intersections=None):
        """Write the system to a YAML file readable by from_yaml.

        ``trim_intersections`` is written through verbatim; the
        traces themselves are not re-derived from it.
        """
        import yaml
        data = {
            "cl": float(self.cl),
            "faults": [{
                "name": f.name,
                "trace": f.trace.tolist(),
                "top_depth": float(f.top_depth),
                "bottom_depth": float(f.bottom_depth),
                "dip": float(f.dip),
                "curve_type": f.curve_type,
                **({"spline_resample": float(f.spline_resample)}
                   if f.spline_resample is not None else {}),
            } for f in self.faults],
        }
        if trim_intersections:
            data["trim_intersections"] = (
                True if trim_intersections is True else dict(trim_intersections)
            )
        with open(path, "w") as fh:
            yaml.safe_dump(data, fh, sort_keys=False)

    @classmethod
    def _from_dict(cls, data, source="<dict>"):
        if not isinstance(data, dict):
            raise ValueError(f"{source}: top level must be a mapping")
        if "cl" not in data:
            raise ValueError(f"{source}: missing required key 'cl'")
        if "faults" not in data:
            raise ValueError(f"{source}: missing required key 'faults'")
        if not isinstance(data["faults"], list) or not data["faults"]:
            raise ValueError(f"{source}: 'faults' must be a non-empty list")

        known = {"cl", "faults", "trim_intersections"}
        unknown = [k for k in data if k not in known]
        if unknown:
            raise ValueError(f"{source}: unknown top-level key(s): {unknown}")

        sys_ = cls(cl=float(data["cl"]))
        for i, entry in enumerate(data["faults"]):
            if not isinstance(entry, dict):
                raise ValueError(f"{source}: faults[{i}] must be a mapping")
            kind = entry.get("kind", "trace")
            try:
                if kind == "trace":
                    fault = _parse_trace_entry(entry)
                elif kind == "gridded":
                    fault = _parse_gridded_entry(entry)
                else:
                    raise ValueError(
                        f"unknown kind {kind!r}; "
                        f"expected 'trace' or 'gridded'"
                    )
            except ValueError as e:
                raise ValueError(f"{source}: faults[{i}]: {e}") from None
            sys_.add(fault)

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


def _parse_trace_entry(entry):
    required = ("name", "trace", "top_depth", "bottom_depth")
    allowed = required + ("kind", "dip", "curve_type", "spline_resample")
    _check_keys(entry, required, allowed)
    return Fault(
        name=entry["name"],
        trace=np.asarray(entry["trace"], dtype=float),
        top_depth=float(entry["top_depth"]),
        bottom_depth=float(entry["bottom_depth"]),
        dip=float(entry.get("dip", 90.0)),
        curve_type=entry.get("curve_type", "spline"),
        spline_resample=(float(entry["spline_resample"])
                         if "spline_resample" in entry else None),
    )


def _parse_gridded_entry(entry):
    from faultmesher.gridded import GriddedFault
    required = ("name", "source", "in_crs", "out_crs")
    allowed = required + ("kind", "bbox", "max_depth", "depth_units",
                          "boundary_step", "boundary_smooth",
                          "depth_smooth_km", "extend_to_surface",
                          "trench_strike", "trench_strike_tol")
    _check_keys(entry, required, allowed)
    bbox = entry.get("bbox")
    if bbox is not None:
        bbox = (tuple(bbox[0]), tuple(bbox[1]))
    return GriddedFault(
        name=entry["name"],
        source=entry["source"],
        in_crs=entry["in_crs"],
        out_crs=entry["out_crs"],
        bbox=bbox,
        max_depth=(float(entry["max_depth"])
                   if "max_depth" in entry else None),
        depth_units=entry.get("depth_units", "m"),
        boundary_step=(float(entry["boundary_step"])
                       if "boundary_step" in entry else None),
        boundary_smooth=float(entry.get("boundary_smooth", 0.0)),
        depth_smooth_km=float(entry.get("depth_smooth_km", 0.0)),
        extend_to_surface=bool(entry.get("extend_to_surface", False)),
        trench_strike=float(entry.get("trench_strike", 10.0)),
        trench_strike_tol=float(entry.get("trench_strike_tol", 30.0)),
    )