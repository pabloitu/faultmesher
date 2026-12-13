"""Readers for fault models as they are distributed.

- ``read_table``: line features with attribute columns (shapefile,
  GeoJSON, GeoPackage) -> trace ``Fault`` objects.
- ``read_nrml``: OpenQuake NRML simple faults -> ``Fault``; complex fault
  edges and kite-surface profiles -> ``ContourFault``.
- ``read_mesh``: triangulated surfaces (GOCAD TSurf, or anything meshio
  reads: STL, VTK, VTU, OBJ, PLY) -> ``PointCloudFault`` in the surface's
  own plane, with its outline.

Depths in the source are converted to faultmesher's convention: metres,
negative down.
"""
import json
import re
import sqlite3
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

COLUMNS = {
    "name": ("name", "fault_name", "faultname", "source_name", "id", "fid", "src_id", "ogc_fid"),
    "dip": ("dip", "average_dip", "avg_dip", "dip_deg", "dip_angle"),
    "dip_dir": ("dip_dir", "dipdir", "dip_direction", "dipdirection", "dip_azimuth"),
    "top": ("top_depth", "upper_sd", "usd", "z_top", "upper_seismo_depth", "upperseismodepth", "ztop"),
    "bottom": ("bottom_depth", "lower_sd", "lsd", "z_bot", "lower_seismo_depth", "lowerseismodepth", "zbot"),
}
COMPASS = {k: 22.5 * i for i, k in enumerate(
    "N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW".split())}


def project(xy, in_crs, out_crs):
    """Transform (n, 2+) coordinates between CRSs; extra columns pass through."""
    xy = np.asarray(xy, dtype=float)
    if in_crs is None or out_crs is None or in_crs == out_crs:
        return xy
    from pyproj import Transformer
    t = Transformer.from_crs(in_crs, out_crs, always_xy=True)
    x, y = t.transform(xy[:, 0], xy[:, 1])
    return np.c_[x, y, xy[:, 2:]]


def number(v, default=None):
    """First number in a value: handles '(60,45,75)' tuples, '35 km', None, ''."""
    if v is None:
        return default
    if isinstance(v, (int, float)) and np.isfinite(v):
        return float(v)
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(v))
    return float(m.group()) if m else default


def azimuth(v):
    """Dip direction as azimuth in degrees, from a number or a compass point."""
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    s = str(v).strip().upper()
    return COMPASS[s] if s in COMPASS else number(v)


# vector tables
def read_features(path, layer=None):
    """Line features and their attributes from .shp, .geojson/.json or .gpkg.

    Returns
    -------
    list of (list of (n, 2) arrays, dict)
        Parts of each feature with its attributes.
    """
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".shp":
        try:
            import shapefile
        except ImportError:
            raise ImportError("reading shapefiles needs pyshp: pip install 'faultmesher[io]'") from None
        r = shapefile.Reader(str(path))
        out = []
        for sh, rec in zip(r.shapes(), r.records()):
            p, b = np.asarray(sh.points, float), list(sh.parts) + [len(sh.points)]
            out.append(([p[b[i]:b[i + 1]] for i in range(len(b) - 1)], rec.as_dict()))
        return out
    if ext in (".geojson", ".json"):
        fc = json.loads(path.read_text())
        out = []
        for ft in fc.get("features", []):
            g = ft.get("geometry") or {}
            cs = g.get("coordinates", [])
            parts = [cs] if g.get("type") == "LineString" else cs if g.get("type") == "MultiLineString" else []
            out.append(([np.asarray(c, float)[:, :2] for c in parts], ft.get("properties") or {}))
        return out
    if ext == ".gpkg":
        return _read_gpkg(path, layer)
    raise ValueError(f"unsupported vector format {ext!r}: use .shp, .geojson or .gpkg")


def _read_gpkg(path, layer):
    from shapely import wkb
    con = sqlite3.connect(str(path))
    try:
        rows = con.execute("SELECT table_name, column_name FROM gpkg_geometry_columns").fetchall()
        if not rows:
            raise ValueError(f"{path}: no geometry tables")
        tab, col = next(((t, c) for t, c in rows if t == layer), rows[0]) if layer else rows[0]
        cur = con.execute(f'SELECT * FROM "{tab}"')
        names = [d[0] for d in cur.description]
        out = []
        for r in cur.fetchall():
            rec = dict(zip(names, r))
            blob = rec.pop(col)
            if blob is None:
                continue
            flags = blob[3]
            env = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(flags >> 1) & 7]
            g = wkb.loads(bytes(blob[8 + env:]))
            parts = getattr(g, "geoms", [g])
            out.append(([np.asarray(p.coords, float)[:, :2] for p in parts if p.geom_type == "LineString"], rec))
        return out
    finally:
        con.close()


def _col(rec, key, columns):
    names = columns.get(key) if columns and key in columns else COLUMNS[key]
    names = (names,) if isinstance(names, str) else names
    low = {k.lower(): k for k in rec}
    for n in names:
        if n.lower() in low:
            return rec[low[n.lower()]]
    return None


def read_table(path, in_crs="EPSG:4326", out_crs=None, columns=None, depth_units="km",
               defaults=None, curve_type="polyline", layer=None):
    """Trace faults from a vector table of fault lines.

    Parameters
    ----------
    path : str or Path
        .shp, .geojson/.json or .gpkg with line features.
    in_crs, out_crs : str
        CRS of the file and of the model (projected, metres). With
        ``out_crs=None`` the coordinates are used as they are.
    columns : dict, optional
        Attribute names for ``name``, ``dip``, ``dip_dir``, ``top`` and
        ``bottom``; a name or a list of candidates each. Defaults cover
        common spellings (GEM, OpenQuake-like, national databases).
    depth_units : {"km", "m"}
        Units of the depth columns, positive down.
    defaults : dict, optional
        ``dip``, ``top`` and ``bottom`` (in ``depth_units``) for features
        without values. Default dip 90, top 0, bottom 15 km.
    curve_type : {"polyline", "spline"}
    layer : str, optional
        GeoPackage table.

    Returns
    -------
    list of Fault
        A trace is reversed where needed so that the fault dips to its
        right, as given by ``dip_dir``. Multi-part features give one fault
        per part (``name``, ``name_1``, ...).
    """
    from faultmesher.fault import Fault
    sc = 1000.0 if depth_units == "km" else 1.0
    df = {"dip": 90.0, "top": 0.0, "bottom": 15.0 if depth_units == "km" else 15000.0}
    df.update(defaults or {})
    out, seen = [], set()
    for k, (parts, rec) in enumerate(read_features(path, layer)):
        base = str(_col(rec, "name", columns) or f"f{k}")
        dip = min(max(number(_col(rec, "dip", columns), df["dip"]), 1.0), 90.0)
        top = -sc * abs(number(_col(rec, "top", columns), df["top"])) + 0.0
        bot = -sc * abs(number(_col(rec, "bottom", columns), df["bottom"]))
        dd = azimuth(_col(rec, "dip_dir", columns))
        for j, p in enumerate(parts):
            xy = project(p, in_crs, out_crs)[:, :2]
            if len(xy) < 2:
                continue
            if dd is not None and dip < 90:
                w = xy[-1] - xy[0]
                rhr = np.degrees(np.arctan2(w[1], -w[0])) % 360
                if abs((rhr - dd + 180) % 360 - 180) > 90:
                    xy = xy[::-1]
            nm = base if j == 0 else f"{base}_{j}"
            while nm in seen:
                nm += "_"
            seen.add(nm)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    out.append(Fault(nm, xy, top, bot, dip, curve_type=curve_type))
            except ValueError as e:
                warnings.warn(f"{path}: skipped feature {nm!r}: {e}", RuntimeWarning, stacklevel=2)
    return out


# openquake nrml
def _local(tag):
    return tag.rsplit("}", 1)[-1]


def _poslist(el, dim):
    txt = next((e.text for e in el.iter() if _local(e.tag) == "posList"), None)
    if txt is None:
        return None
    v = np.array(txt.split(), dtype=float)
    return v.reshape(-1, dim)


def _child(el, name):
    return next((e for e in el.iter() if _local(e.tag) == name), None)


def read_nrml(path, out_crs, in_crs="EPSG:4326", curve_type="polyline"):
    """Fault geometries from an OpenQuake NRML file.

    Reads ``simpleFaultGeometry`` (trace, dip, seismogenic depths) as a
    trace ``Fault``, ``complexFaultGeometry`` (top, intermediate and bottom
    edges) and ``kiteSurface`` (down-dip profiles) as ``ContourFault``.
    Depths in NRML are km, positive down.

    Returns
    -------
    list of Fault and ContourFault
    """
    from faultmesher.fault import Fault
    from faultmesher.contour import ContourFault
    root = ET.parse(str(path)).getroot()
    out, seen = [], set()

    def name_of(el, k):
        nm = el.get("name") or el.get("id") or f"f{k}"
        nm = re.sub(r"\s+", "_", nm.strip())
        while nm in seen:
            nm += "_"
        seen.add(nm)
        return nm

    def xyz(a):
        return np.c_[project(a[:, :2], in_crs, out_crs)[:, :2], -1000.0 * a[:, 2]]

    k = 0
    for el in root.iter():
        tag = _local(el.tag)
        if tag in ("simpleFaultSource", "characteristicFaultSource", "section", "complexFaultSource",
                   "kiteFaultSource"):
            g = _child(el, "simpleFaultGeometry")
            if g is not None:
                tr = _poslist(g, 2)
                usd = number(_child(g, "upperSeismoDepth").text)
                lsd = number(_child(g, "lowerSeismoDepth").text)
                out.append(Fault(name_of(el, k), project(tr, in_crs, out_crs)[:, :2], -1000 * usd, -1000 * lsd,
                                 number(_child(g, "dip").text), curve_type=curve_type))
                k += 1
                continue
            g = _child(el, "complexFaultGeometry")
            if g is not None:
                edges = [e for e in g if _local(e.tag) in ("faultTopEdge", "intermediateEdge", "faultBottomEdge")]
                out.append(ContourFault(name_of(el, k), [xyz(_poslist(e, 3)) for e in edges], curve_type=curve_type))
                k += 1
                continue
            g = _child(el, "kiteSurface")
            if g is not None:
                prof = [p for p in g if _local(p.tag) == "profile"]
                out.append(ContourFault(name_of(el, k), [xyz(_poslist(p, 3)) for p in prof], curve_type=curve_type))
                k += 1
    return out


# triangulated surfaces
def read_tsurf(path):
    """Surfaces of a GOCAD TSurf (.ts) file.

    Returns
    -------
    list of (name, xyz (n, 3), tri (m, 3))
    """
    out, name, vid, xyz, tri = [], None, {}, [], []
    for line in Path(path).read_text(errors="replace").splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] == "GOCAD" and xyz:
            out.append((name, np.array(xyz), np.array(tri)))
            vid, xyz, tri = {}, [], []
        if t[0].startswith("name:"):
            name = line.split(":", 1)[1].strip()
        elif t[0] == "HEADER" and "name:" in line:
            name = line.split("name:", 1)[1].strip(" }")
        elif t[0] in ("VRTX", "PVRTX"):
            vid[int(t[1])] = len(xyz)
            xyz.append([float(t[2]), float(t[3]), float(t[4])])
        elif t[0] in ("ATOM", "PATOM"):
            vid[int(t[1])] = vid[int(t[2])]
        elif t[0] == "TRGL":
            tri.append([vid[int(t[1])], vid[int(t[2])], vid[int(t[3])]])
    if xyz:
        out.append((name, np.array(xyz), np.array(tri)))
    return [(n or f"tsurf{i}", x, t) for i, (n, x, t) in enumerate(out)]


def outline(xyz, tri):
    """Longest closed boundary loop of a triangulation, as vertex indices."""
    e = np.sort(np.r_[tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], axis=1)
    u, c = np.unique(e, axis=0, return_counts=True)
    b = u[c == 1]
    if len(b) == 0:
        raise ValueError("surface is closed: no boundary")
    nb = {}
    for a, c2 in b:
        nb.setdefault(a, []).append(c2)
        nb.setdefault(c2, []).append(a)
    left, loops = set(nb), []
    while left:
        s = left.pop()
        loop, prev, cur = [s], None, s
        while True:
            nxt = [v for v in nb[cur] if v != prev and (v in left or (v == s and len(loop) > 2))]
            if not nxt or nxt[0] == s:
                break
            prev, cur = cur, nxt[0]
            left.discard(cur)
            loop.append(cur)
        loops.append(loop)
    best = max(loops, key=lambda L: np.linalg.norm(np.diff(xyz[L + L[:1]], axis=0), axis=1).sum())
    return np.array(best)


def read_mesh(path, name=None, in_crs=None, out_crs=None, z_scale=1.0):
    """Triangulated fault surfaces as point-cloud faults meshed in their own plane.

    Parameters
    ----------
    path : str or Path
        GOCAD TSurf (.ts), or any surface meshio reads.
    name : str, optional
        Name of a single surface; TSurf names are used otherwise.
    in_crs, out_crs : str, optional
        Reproject x, y.
    z_scale : float
        Multiplies z, e.g. -1000 for depth in km positive down.

    Returns
    -------
    list of PointCloudFault
        The vertices are the cloud and the outer boundary loop, in the
        surface's best-fit plane, is the outline.
    """
    from faultmesher.pointcloud import PointCloudFault
    from faultmesher.seis import frame
    path = Path(path)
    if path.suffix.lower() == ".ts":
        surfs = read_tsurf(path)
    else:
        import meshio
        m = meshio.read(str(path))
        tri = np.vstack([c.data for c in m.cells if c.type == "triangle"])
        surfs = [(name or path.stem, np.asarray(m.points, float)[:, :3], tri)]
    out = []
    for nm, xyz, tri in surfs:
        xyz = np.c_[project(xyz[:, :2], in_crs, out_crs)[:, :2], z_scale * xyz[:, 2]]
        used = np.unique(tri)
        c, R = frame(xyz[used])
        loop = outline(xyz, tri)
        bnd = ((xyz[loop] - c) @ R.T)[:, :2]
        out.append(PointCloudFault(name if (name and len(surfs) == 1) else nm, xyz[used], boundary=bnd, frame=(c, R)))
    return out


def write_tsurf(path, surfaces):
    """Write (name, xyz, tri) surfaces as GOCAD TSurf."""
    with open(path, "w") as fh:
        for nm, xyz, tri in surfaces:
            fh.write(f"GOCAD TSurf 1\nHEADER {{\nname:{nm}\n}}\nTFACE\n")
            for i, p in enumerate(xyz, 1):
                fh.write(f"VRTX {i} {p[0]:.3f} {p[1]:.3f} {p[2]:.3f}\n")
            for t in np.asarray(tri) + 1:
                fh.write(f"TRGL {t[0]} {t[1]} {t[2]}\n")
            fh.write("END\n")
    return path
