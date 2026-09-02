from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np


@dataclass
class GriddedFault:
    """A fault whose 3D shape is read from a gridded depth raster.

    Workflow: the raster's valid-pixel region is extracted as a polygon,
    optionally clipped by a user bounding box, resampled and smoothed,
    triangulated in the projected plane, and finally lifted to 3D by
    sampling the depth field at each mesh vertex.

    The raster must be readable by rasterio. The trace-based ``Fault``
    class is unaware of CRS; this class is not.

    Parameters
    ----------
    name : str
        Identifier; used as the per-triangle tag.
    source : str
        Path to the depth raster (any rasterio-supported format).
    in_crs : str
        CRS of the raster (e.g. "EPSG:4326").
    out_crs : str
        CRS the mesh is built in. Must be a projected CRS in meters
        (e.g. "EPSG:32719" UTM 19S).
    bbox : ((lon_min, lon_max), (lat_min, lat_max)), optional
        Clip the region to this axis-aligned box in in_crs coordinates
        before triangulating.
    max_depth : float, optional
        Mask cells deeper than this. Same units and sign convention as
        the raster (e.g. -70000 for "shallower than 70 km below sea
        level" when the raster is meters).
    depth_units : {"m", "km"}
        Units of the raster values. Output mesh z is always in meters.
    boundary_step : float, optional
        Arc-length step for boundary resampling, in out_crs meters.
        Default: equal to the system cl at meshing time.
    boundary_smooth : float
        Gaussian sigma in vertex indices for smoothing the boundary
        polygon. 0 disables.
    depth_smooth_km : float
        Gaussian sigma in km for smoothing the depth field before
        sampling vertex z values. 0 disables.
    extend_to_surface : bool
        Add a near-vertical strip of triangles from the trench edge up
        to z=0. In a halfspace BEM an internal mesh boundary behaves as
        locked (slip decays to zero); connecting the shallow edge to the
        free surface removes that artifact. The strip carries the same
        tag as the parent fault. Because the strip is near-vertical
        while the slab near the trench is near-horizontal, downstream
        code can separate them by triangle dip.
    trench_depth_window : float
        Meters. When auto-detecting the trench, only boundary vertices
        within this depth of the shallowest one are candidates.
    trench_gradient_ratio : float
        Growth of the trench region stops where the along-boundary depth
        gradient exceeds this multiple of the median gradient over the
        shallow candidates -- i.e. at the corner where the boundary
        turns down-dip along a data cutoff.
    """

    name: str
    source: str
    in_crs: str
    out_crs: str
    bbox: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None
    max_depth: Optional[float] = None
    depth_units: str = "m"
    boundary_step: Optional[float] = None
    boundary_smooth: float = 0.0
    depth_smooth_km: float = 0.0
    extend_to_surface: bool = False
    trench_depth_window: float = 5000.0
    trench_gradient_ratio: float = 3.0

    def __post_init__(self):
        if self.depth_units not in ("m", "km"):
            raise ValueError(
                f"GriddedFault {self.name!r}: depth_units must be 'm' or 'km'"
            )
        if self.boundary_smooth < 0:
            raise ValueError(
                f"GriddedFault {self.name!r}: boundary_smooth must be >= 0"
            )
        if self.depth_smooth_km < 0:
            raise ValueError(
                f"GriddedFault {self.name!r}: depth_smooth_km must be >= 0"
            )
        if self.trench_depth_window <= 0:
            raise ValueError(
                f"GriddedFault {self.name!r}: trench_depth_window must be > 0"
            )
        if self.trench_gradient_ratio <= 0:
            raise ValueError(
                f"GriddedFault {self.name!r}: trench_gradient_ratio must be > 0"
            )
        if self.bbox is not None:
            ((lo0, lo1), (la0, la1)) = self.bbox
            if lo0 >= lo1 or la0 >= la1:
                raise ValueError(
                    f"GriddedFault {self.name!r}: bbox bounds must be increasing"
                )


def read_raster(fault):
    """Return (lons, lats, Z) at full resolution, with z in meters.

    lons and lats are 1-D coordinate axes in in_crs units. Z is a 2-D
    array indexed by (lat_index, lon_index), with NaNs where the
    raster is masked or the depth exceeds max_depth.
    """
    import rasterio
    src = rasterio.open(fault.source)
    Z = src.read(1, masked=True).filled(np.nan).astype(float)
    if Z.shape != src.shape:
        raise RuntimeError(f"unexpected raster shape from rasterio: {Z.shape}")

    # build coordinate axes from the affine transform. Assumes axis-aligned
    # north-up rasters (the common case); skewed transforms would need a
    # different approach.
    t = src.transform
    if t.b != 0 or t.d != 0:
        raise ValueError(
            f"{fault.source}: only axis-aligned rasters are supported"
        )
    nrows, ncols = src.shape
    lons = t.c + t.a * (np.arange(ncols) + 0.5)
    lats = t.f + t.e * (np.arange(nrows) + 0.5)

    # rasterio gives rows top-to-bottom; flip to ascending lats for clarity
    if lats[0] > lats[-1]:
        lats = lats[::-1]
        Z = Z[::-1, :]

    if fault.depth_units == "km":
        Z = Z * 1000.0
    if fault.max_depth is not None:
        Z = np.where(Z < fault.max_depth, np.nan, Z)
    return lons, lats, Z


def extract_boundary(mask, lons, lats):
    """Walk the outer boundary of a valid-pixel mask; return (N, 2) lon/lat."""
    from skimage.measure import find_contours
    padded = np.pad(mask, 1, constant_values=False)
    contours = find_contours(padded.astype(float), level=0.5)
    if not contours:
        raise ValueError("no valid region in mask")
    c = max(contours, key=len) - 1.0
    lon0, dlon = float(lons[0]), float(lons[1] - lons[0])
    lat0, dlat = float(lats[0]), float(lats[1] - lats[0])
    poly = np.column_stack([
        lon0 + c[:, 1] * dlon,
        lat0 + c[:, 0] * dlat,
    ])
    if len(poly) > 2 and np.allclose(poly[0], poly[-1]):
        poly = poly[:-1]
    return poly


def resample_polygon(xy, step):
    """Resample a closed polyline at uniform arc-length step."""
    closed = np.vstack([xy, xy[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    n = max(int(round(total / step)), 3)
    s = np.linspace(0.0, total, n + 1)[:-1]
    return np.column_stack([
        np.interp(s, cum, closed[:, 0]),
        np.interp(s, cum, closed[:, 1]),
    ])


def smooth_polygon(xy, sigma):
    """Periodic Gaussian smoothing of a closed polyline."""
    if sigma <= 0:
        return xy
    from scipy.ndimage import gaussian_filter1d
    return np.column_stack([
        gaussian_filter1d(xy[:, 0], sigma, mode="wrap"),
        gaussian_filter1d(xy[:, 1], sigma, mode="wrap"),
    ])


def clip_polygon_to_bbox(xy, lon_range, lat_range):
    """Intersect a lon/lat polygon with a lon/lat bbox; return exterior."""
    from shapely.geometry import Polygon, box
    poly = Polygon(xy).intersection(
        box(lon_range[0], lat_range[0], lon_range[1], lat_range[1])
    )
    if poly.is_empty:
        raise ValueError("polygon does not intersect the bbox")
    if poly.geom_type == "MultiPolygon":
        poly = max(poly.geoms, key=lambda g: g.area)
    coords = np.asarray(poly.exterior.coords)
    if len(coords) > 1 and np.allclose(coords[0], coords[-1]):
        coords = coords[:-1]
    return coords


def project(lons, lats, in_crs, out_crs):
    """Forward-project lon/lat arrays into out_crs coordinates."""
    from pyproj import CRS, Transformer
    t = Transformer.from_crs(
        CRS.from_user_input(in_crs),
        CRS.from_user_input(out_crs),
        always_xy=True,
    )
    x, y = t.transform(np.asarray(lons, float), np.asarray(lats, float))
    return np.asarray(x, float), np.asarray(y, float)


def unproject(xs, ys, in_crs, out_crs):
    """Reverse-project out_crs xy into in_crs lon/lat."""
    from pyproj import CRS, Transformer
    t = Transformer.from_crs(
        CRS.from_user_input(out_crs),
        CRS.from_user_input(in_crs),
        always_xy=True,
    )
    lons, lats = t.transform(np.asarray(xs, float), np.asarray(ys, float))
    return np.asarray(lons, float), np.asarray(lats, float)


def smooth_depth_field(Z, lons, lats, smooth_km):
    """Smooth a depth field with a Gaussian, in km units."""
    if smooth_km <= 0:
        return Z
    from scipy.ndimage import gaussian_filter
    pix_km = _pixel_size_km(lons, lats)
    sigma = max(smooth_km / pix_km, 0.5)
    valid = np.isfinite(Z).astype(float)
    filled = np.where(np.isfinite(Z), Z, 0.0)
    num = gaussian_filter(filled, sigma=sigma, mode="nearest")
    den = gaussian_filter(valid, sigma=sigma, mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(den > 1e-6, num / den, np.nan)
    out[~np.isfinite(Z) & (den < 0.5)] = np.nan
    return out


def _pixel_size_km(lons, lats):
    lat0 = float(np.mean(lats))
    km_per_deg = 111.32
    return 0.5 * (abs(float(np.median(np.diff(lons)))) * km_per_deg
                  * abs(np.cos(np.deg2rad(lat0)))
                  + abs(float(np.median(np.diff(lats)))) * km_per_deg)


def sample_depth(lons, lats, Z, sample_lons, sample_lats):
    """Bilinear sample at scattered lon/lat points, with NaN-fill."""
    from scipy.ndimage import distance_transform_edt, map_coordinates
    lo0, lo1 = float(lons.min()), float(lons.max())
    la0, la1 = float(lats.min()), float(lats.max())
    fx = (sample_lons - lo0) / (lo1 - lo0) * (len(lons) - 1)
    fy = (sample_lats - la0) / (la1 - la0) * (len(lats) - 1)
    if np.all(np.isfinite(Z)):
        Z_filled = Z
    else:
        _, (ii, jj) = distance_transform_edt(~np.isfinite(Z), return_indices=True)
        Z_filled = Z[ii, jj]
    return map_coordinates(Z_filled, [fy, fx], order=1, mode="nearest")

def detect_trench_vertices(poly_z, depth_window, gradient_ratio):
    """Identify the trench segment of a closed boundary polygon.

    Seeds at the shallowest vertex and grows in both directions around
    the loop, stopping when the depth drops more than ``depth_window``
    below the seed, or when the along-boundary depth gradient exceeds
    ``gradient_ratio`` times the median gradient over the shallow
    candidates (a corner turning down-dip).

    Parameters
    ----------
    poly_z : (N,) array
        Depth at each polygon vertex in traversal order. Negative
        underground, so "shallow" means less negative.
    depth_window : float
        Meters, positive.
    gradient_ratio : float
        Multiple of the reference gradient at which growth stops.

    Returns
    -------
    (N,) bool array
        True at vertices belonging to the trench segment.
    """
    z = np.asarray(poly_z, dtype=float)
    n = len(z)
    if n < 3:
        return np.zeros(n, dtype=bool)

    seed = int(np.nanargmax(z))
    candidates = z >= z[seed] - depth_window

    grad = 0.5 * np.abs(np.roll(z, -1) - np.roll(z, 1))
    ref = (float(np.median(grad[candidates])) if candidates.sum() >= 3
           else float(np.median(grad)))
    if not np.isfinite(ref) or ref == 0:
        ref = 1.0
    limit = gradient_ratio * ref

    in_trench = np.zeros(n, dtype=bool)
    in_trench[seed] = True
    for step in (1, -1):
        i = seed
        while True:
            j = (i + step) % n
            if j == seed or not candidates[j] or grad[j] > limit:
                break
            in_trench[j] = True
            i = j
    return in_trench