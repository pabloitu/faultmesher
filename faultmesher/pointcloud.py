from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class PointCloudFault:
    """A fault built from a scattered 3D point cloud.

    The convex hull of the points' (x, y) projection defines the planar
    boundary; the interior is triangulated by gmsh; each mesh vertex's z
    is interpolated from the input cloud. Coordinates are taken at face
    value -- no CRS, no projection. Use units of meters consistent with
    the rest of the FaultSystem.

    Parameters
    ----------
    name : str
        Identifier; used as the per-triangle tag.
    points : (n, 3) array or path-like
        Either an in-memory (x, y, z) array or a path to a CSV / xyz
        text file readable by numpy.loadtxt with the same columns.
        For .csv files a one-line header is skipped if present.
    boundary_smooth : float
        Gaussian sigma in vertex indices for smoothing the hull
        polygon. 0 disables.
    boundary_step : float, optional
        Arc-length step for boundary resampling in mesh units.
        Defaults to the system cl at meshing time.
    boundary : (m, 2) array, optional
        Outline in place of the convex hull, for clouds whose outline is
        not convex (a slab between a curved trench and a depth contour).
        In the meshing frame's in-plane coordinates.
    frame : {"xy", "plane"} or (c, R)
        Where the outline is meshed. "xy" meshes in map view and lifts z,
        fine for gentle dips. "plane" meshes in the cloud's best-fit plane
        and lifts along its normal, for steep and vertical faults. A
        centroid and rotation (rows: strike, down-dip, normal), as from
        ``seis.frame``, fixes the plane.
    zmax : float, optional
        Level no node is lifted above (e.g. 0 for a half-space): nodes
        that interpolation puts higher are moved down onto it.
    """

    name: str
    points: object
    boundary_smooth: float = 0.0
    boundary_step: Optional[float] = None
    boundary: Optional[object] = None
    frame: object = "xy"
    zmax: Optional[float] = None

    def __post_init__(self):
        self.points = _load_points(self.points)
        if self.points.ndim != 2 or self.points.shape[1] != 3:
            raise ValueError(
                f"PointCloudFault {self.name!r}: points must be (n, 3), "
                f"got {self.points.shape}"
            )
        if len(self.points) < 4:
            raise ValueError(
                f"PointCloudFault {self.name!r}: need at least 4 points"
            )
        if not np.isfinite(self.points).all():
            raise ValueError(f"PointCloudFault {self.name!r}: points contain NaN or inf")
        sv = np.linalg.svd(self.points - self.points.mean(0), compute_uv=False)
        if sv[1] <= 1e-6 * sv[0]:
            raise ValueError(f"PointCloudFault {self.name!r}: points are collinear, no surface to fit")
        if self.boundary_smooth < 0:
            raise ValueError(
                f"PointCloudFault {self.name!r}: boundary_smooth must be >= 0"
            )
        if self.boundary is not None:
            self.boundary = np.asarray(self.boundary, dtype=float)[:, :2]
            if len(self.boundary) < 3:
                raise ValueError(
                    f"PointCloudFault {self.name!r}: boundary needs at least 3 vertices"
                )
        if isinstance(self.frame, str):
            if self.frame not in ("xy", "plane"):
                raise ValueError(
                    f"PointCloudFault {self.name!r}: frame must be 'xy', 'plane' or (c, R)"
                )
            if self.frame == "xy":
                s2 = np.linalg.svd(self.points[:, :2] - self.points[:, :2].mean(0), compute_uv=False)
                if s2[1] <= 1e-3 * s2[0]:
                    raise ValueError(f"PointCloudFault {self.name!r}: the cloud is near-vertical, "
                                     f"so it has no map-view area; use frame='plane'")
            if self.frame == "plane":
                from faultmesher.seis import frame
                self.frame = frame(self.points)
        else:
            c, R = self.frame
            self.frame = (np.asarray(c, dtype=float), np.asarray(R, dtype=float))


def _load_points(arg):
    if isinstance(arg, np.ndarray):
        return np.ascontiguousarray(arg, dtype=float)
    if isinstance(arg, (list, tuple)):
        return np.asarray(arg, dtype=float)
    if isinstance(arg, str):
        # auto-detect comma vs whitespace; skip a possible header
        with open(arg) as fh:
            first = fh.readline()
        delim = "," if "," in first else None
        try:
            return np.loadtxt(arg, delimiter=delim, skiprows=0, dtype=float)
        except ValueError:
            return np.loadtxt(arg, delimiter=delim, skiprows=1, dtype=float)
    raise TypeError(
        f"points must be an array, list, or filename, got {type(arg).__name__}"
    )


def hull_boundary(xy):
    """Convex hull of 2D points, returned as an ordered (m, 2) polygon."""
    from scipy.spatial import ConvexHull
    hull = ConvexHull(xy)
    return xy[hull.vertices]


def sample_z(points, sample_xy, k=12):
    """Interpolate z at (x, y) query locations from a scattered cloud.

    Linear inside the cloud's hull; outside it (boundary nodes off the hull
    by round-off or smoothing), a least-squares plane through the ``k``
    nearest points.
    """
    from scipy.interpolate import griddata
    from scipy.spatial import KDTree
    sample_xy = np.asarray(sample_xy, dtype=float)
    z = griddata(points[:, :2], points[:, 2], sample_xy, method="linear")
    out = np.isnan(z)
    if out.any():
        k = min(k, len(points))
        nb = KDTree(points[:, :2]).query(sample_xy[out], k=k)[1].reshape(-1, k)
        p = points[nb]
        A = np.concatenate([np.ones(p.shape[:2] + (1,)), p[..., :2] - sample_xy[out][:, None]], axis=2)
        z[out] = (np.linalg.pinv(A) @ p[..., 2:])[:, 0, 0]
    return z