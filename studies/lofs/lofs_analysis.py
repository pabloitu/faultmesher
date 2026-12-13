import warnings
from pathlib import Path

import numpy as np
import shapefile
from pyproj import Transformer
from scipy.spatial import cKDTree

from faultmesher import Fault, FaultSystem


SHAPEFILE = str(Path(__file__).resolve().parents[2] / "examples" / "data" / "lofs")
IN_CRS = "EPSG:4326"
OUT_CRS = "EPSG:32718"

CL = 2000.0
TRIM_GAP = CL
NAME_FIELD = "id_seg"

# Seismogenic base of the crustal faults: the brittle-plastic transition
# under the LOFS, a data constraint.
LOFS_BOTTOM = -10000.0

# Top of the buried NW family. Not independently constrained: it is the
# value that keeps them blind while leaving enough vertical extent to
# mesh. Sensitivity is large (NW/N10E slip ratio 0.89 at 2 km, 0.74 at
# 3 km, 0.51 at 5 km), so state it as an assumption.
NW_TOP = -5000.0

# family -> (top_depth, bottom_depth, dip)
GEOMETRY = {
    "N10E": (0.0, LOFS_BOTTOM, 89.0),
    "N45E": (0.0, LOFS_BOTTOM, 89.0),
    "N-S": (0.0, LOFS_BOTTOM, 89.0),
    "NW": (NW_TOP, LOFS_BOTTOM, 60.0),
}

# rup_type expected per family, for the cross-check in section 1
EXPECTED_RUP = {
    "N10E": {"dextral", "dextral-normal"},
    "N45E": {"dextral", "dextral-normal"},
    "N-S": {"sinistral-reverse"},
    "NW": {"sinistral-reverse"},
}

COMPASS = {"N": (0, 1), "S": (0, -1), "E": (1, 0), "W": (-1, 0),
           "NE": (1, 1), "SE": (1, -1), "SW": (-1, -1), "NW": (-1, 1)}

# CL-022 carries dip_dir VERTICAL. Reversing its trace makes the RHR dip
# direction point SW, matching its 19 neighbours. Set False to leave the
# stored order alone and let it dip NE.
FLIP_CL022 = True

# a trimmed remnant shorter than this cannot carry a slip distribution at
# this resolution and is discarded. One element length; at 2*CL the 16 km
# NW faults get thrown away whole after a single tip trim.
MIN_PIECE = CL

# down-dip sample spacing when hunting for intersections at depth
PROBE_STEP = CL / 4


# geometry helpers

def family_of(strike):
    if strike < 30 or strike >= 170:
        return "N10E"
    if strike < 70:
        return "N45E"
    if 100 <= strike < 150:
        return "NW"
    if 150 <= strike < 170:
        return "N-S"
    return "OTHER"


def strike_of(trace):
    d = trace[-1] - trace[0]
    return np.degrees(np.arctan2(d[0], d[1])) % 180


def arclen(trace):
    seg = np.linalg.norm(np.diff(trace, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def resample(trace, s):
    """Points at arc-length positions s along a polyline."""
    cum = arclen(trace)
    return np.column_stack([np.interp(s, cum, trace[:, 0]),
                            np.interp(s, cum, trace[:, 1])])


def subtrace(trace, s0, s1):
    """The piece of a polyline between two arc-length positions."""
    cum = arclen(trace)
    inner = cum[(cum > s0) & (cum < s1)]
    s = np.concatenate([[s0], inner, [s1]])
    return resample(trace, s)


def dip_vector(trace):
    """RHR down-dip horizontal unit vector, same convention as faultmesher."""
    w = trace[-1] - trace[0]
    w = w / np.linalg.norm(w)
    return np.array([w[1], -w[0]])


def surface_tris(trace, top_z, bot_z, dip):
    """Triangulate a fault's ruled surface coarsely, for intersection tests."""
    off = np.zeros(2) if dip == 90 else (
        (top_z - bot_z) / np.tan(np.radians(dip)) * dip_vector(trace)
    )
    top = np.column_stack([trace, np.full(len(trace), top_z)])
    bot = np.column_stack([trace + off, np.full(len(trace), bot_z)])
    tris = []
    for i in range(len(trace) - 1):
        a, b, c, d = top[i], top[i + 1], bot[i + 1], bot[i]
        tris += [[a, b, c], [a, c, d]]
    return np.asarray(tris)


def segments_hit_tris(p0, p1, tris):
    """Which of the segments p0[i]->p1[i] pierce any triangle in tris.

    Moller-Trumbore, vectorised over triangles for one segment at a time.

    Parameters
    ----------
    p0, p1 : (n, 3) arrays
        Segment endpoints.
    tris : (m, 3, 3) array

    Returns
    -------
    (n,) bool array
    """
    if len(tris) == 0:
        return np.zeros(len(p0), dtype=bool)

    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    e1, e2 = v1 - v0, v2 - v0
    lo = tris.reshape(-1, 3).min(axis=0)
    hi = tris.reshape(-1, 3).max(axis=0)

    out = np.zeros(len(p0), dtype=bool)
    for i in range(len(p0)):
        a, b = p0[i], p1[i]
        if np.any(np.maximum(a, b) < lo) or np.any(np.minimum(a, b) > hi):
            continue
        d = b - a
        h = np.cross(d, e2)
        det = np.einsum("ij,ij->i", e1, h)
        ok = np.abs(det) > 1e-12
        if not ok.any():
            continue
        inv = np.zeros_like(det)
        inv[ok] = 1.0 / det[ok]
        s = a - v0
        u = inv * np.einsum("ij,ij->i", s, h)
        q = np.cross(s, e1)
        v = inv * (q @ d)
        t = inv * np.einsum("ij,ij->i", e2, q)
        if np.any(ok & (u >= 0) & (u <= 1) & (v >= 0) & (u + v <= 1)
                  & (t >= 0) & (t <= 1)):
            out[i] = True
    return out


def crossings_2d(a, b):
    """Arc-length positions where two polylines cross in map view."""
    hits = []
    ca, cb = arclen(a), arclen(b)
    for i in range(len(a) - 1):
        p, r = a[i], a[i + 1] - a[i]
        for j in range(len(b) - 1):
            q, s = b[j], b[j + 1] - b[j]
            den = r[0] * s[1] - r[1] * s[0]
            if abs(den) < 1e-12:
                continue
            qp = q - p
            t = (qp[0] * s[1] - qp[1] * s[0]) / den
            u = (qp[0] * r[1] - qp[1] * r[0]) / den
            if 0 <= t <= 1 and 0 <= u <= 1:
                hits.append((ca[i] + t * np.linalg.norm(r),
                             cb[j] + u * np.linalg.norm(s)))
    return hits


def cut(trace, blocked, gap):
    """Remove blocked arc-length intervals (widened by gap) from a trace.

    Returns a list of surviving pieces, longest first, each at least
    MIN_PIECE long.
    """
    total = arclen(trace)[-1]
    spans = sorted((max(0.0, lo - gap), min(total, hi + gap))
                   for lo, hi in blocked)
    merged = []
    for lo, hi in spans:
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])

    keep, prev = [], 0.0
    for lo, hi in merged:
        if lo - prev >= MIN_PIECE:
            keep.append((prev, lo))
        prev = hi
    if total - prev >= MIN_PIECE:
        keep.append((prev, total))

    keep.sort(key=lambda ab: ab[1] - ab[0], reverse=True)
    return [subtrace(trace, s0, s1) for s0, s1 in keep]


# load and classify

tfm = Transformer.from_crs(IN_CRS, OUT_CRS, always_xy=True)
reader = shapefile.Reader(SHAPEFILE)
fields = [f[0] for f in reader.fields[1:]]
idx = {k: fields.index(k) for k in (NAME_FIELD, "rup_type", "dip_dir")}

faults = []
n_skipped = 0
for i, (sh, rec) in enumerate(zip(reader.shapes(), reader.records())):
    if len(sh.points) < 2:
        n_skipped += 1
        continue
    lons, lats = zip(*sh.points)
    xs, ys = tfm.transform(lons, lats)
    trace = np.column_stack([xs, ys])
    strike = strike_of(trace)
    faults.append(dict(
        name=str(rec[idx[NAME_FIELD]]).strip() or f"flt_{i:04d}",
        trace=trace,
        strike=strike,
        family=family_of(strike),
        rup=str(rec[idx["rup_type"]]).strip(),
        dip_dir=str(rec[idx["dip_dir"]]).strip(),
    ))

print(f"loaded {len(faults)} faults from {SHAPEFILE} (skipped {n_skipped})")

print("\nfamily counts")
for fam in ("N10E", "N45E", "NW", "N-S", "OTHER"):
    n = sum(f["family"] == fam for f in faults)
    if n:
        print(f"  {fam:6s} {n:3d}")

mismatch = [f for f in faults if f["rup"] not in EXPECTED_RUP[f["family"]]]
print(f"\nstrike/rup_type disagreements: {len(mismatch)}")
for f in mismatch:
    print(f"  {f['name']:10s} strike={f['strike']:6.1f} "
          f"family={f['family']:5s} rup_type={f['rup']}")

# CL-022 has no stated dip direction; reverse it so RHR points SW like
# the rest of the NW family.
if FLIP_CL022:
    for f in faults:
        if f["name"] == "CL-022":
            f["trace"] = f["trace"][::-1]
            print("\nCL-022: trace reversed so RHR dip direction points SW")


# trace crossings in map view

length_before = {}
for f in faults:
    length_before[f["family"]] = (length_before.get(f["family"], 0.0)
                                  + arclen(f["trace"])[-1])

blocked = {f["name"]: [] for f in faults}
print("\nmap-view crossings")
n_cross = 0
for i in range(len(faults)):
    for j in range(i + 1, len(faults)):
        fa, fb = faults[i], faults[j]
        for sa, sb in crossings_2d(fa["trace"], fb["trace"]):
            n_cross += 1
            a_nw = fa["family"] == "NW"
            b_nw = fb["family"] == "NW"
            if a_nw != b_nw:
                loser, s, winner = ((fa, sa, fb) if a_nw else (fb, sb, fa))
                rule = "NW gives way"
            else:
                la = arclen(fa["trace"])[-1]
                lb = arclen(fb["trace"])[-1]
                if min(sa, la - sa) <= min(sb, lb - sb):
                    loser, s, winner = fa, sa, fb
                else:
                    loser, s, winner = fb, sb, fa
                rule = "tip-nearest"
            blocked[loser["name"]].append((s, s))
            print(f"  {loser['name']:10s} trimmed for {winner['name']:10s} "
                  f"({rule}, {winner['family']} wins)")
print(f"  {n_cross} crossing(s)")


# intersections at depth

print("\nintersections at depth")
others = [f for f in faults if f["family"] != "NW"]
other_tris = {}
for f in others:
    top, bot, dip = GEOMETRY[f["family"]]
    other_tris[f["name"]] = surface_tris(f["trace"], top, bot, dip)

n_deep = 0
for f in faults:
    if f["family"] != "NW":
        continue
    top, bot, dip = GEOMETRY["NW"]
    off = (top - bot) / np.tan(np.radians(dip)) * dip_vector(f["trace"])
    total = arclen(f["trace"])[-1]
    s = np.arange(0.0, total + PROBE_STEP, PROBE_STEP)
    xy = resample(f["trace"], s)
    p0 = np.column_stack([xy, np.full(len(xy), top)])
    p1 = np.column_stack([xy + off, np.full(len(xy), bot)])

    hit = np.zeros(len(s), dtype=bool)
    who = {}
    for g in others:
        h = segments_hit_tris(p0, p1, other_tris[g["name"]])
        if h.any():
            for k in np.nonzero(h)[0]:
                who.setdefault(k, g["name"])
        hit |= h

    if not hit.any():
        continue
    edges = np.diff(np.concatenate([[0], hit.view(np.int8), [0]]))
    for lo, hi in zip(np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]):
        blocked[f["name"]].append((s[lo], s[hi - 1]))
        n_deep += 1
        print(f"  {f['name']:10s} blocked {s[lo]/1e3:6.1f}-{s[hi-1]/1e3:6.1f} km "
              f"by {who.get(lo, '?')}")
print(f"  {n_deep} blocked span(s)")


# apply trims

kept = []
dropped = []
for f in faults:
    if not blocked[f["name"]]:
        kept.append(f)
        continue
    pieces = cut(f["trace"], blocked[f["name"]], TRIM_GAP)
    if not pieces:
        dropped.append(f["name"])
        continue
    for k, piece in enumerate(pieces):
        g = dict(f)
        g["trace"] = piece
        g["name"] = f["name"] if k == 0 else f"{f['name']}_{chr(97 + k)}"
        kept.append(g)

n_split = sum(1 for f in kept if f["name"].endswith(("_b", "_c", "_d")))
print(f"\ntrimming: {len(faults)} -> {len(kept)} faults, "
      f"{len(dropped)} dropped, {n_split} extra piece(s) from splits")
if dropped:
    print(f"  dropped entirely: {', '.join(dropped)}")

print("\ntrace length by family (km)")
length_after = {}
for f in kept:
    length_after[f["family"]] = (length_after.get(f["family"], 0.0)
                                 + arclen(f["trace"])[-1])
for fam in sorted(length_before):
    b = length_before[fam] / 1e3
    a = length_after.get(fam, 0.0) / 1e3
    print(f"  {fam:6s} {b:8.1f} -> {a:8.1f}   lost {100 * (b - a) / b:5.1f}%")


# build the mesh

sys_ = FaultSystem(cl=CL)
family_of_name = {}
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    for f in kept:
        top, bot, dip = GEOMETRY[f["family"]]
        sys_.add(Fault(
            name=f["name"],
            trace=f["trace"],
            top_depth=top,
            bottom_depth=bot,
            dip=dip,
            curve_type="polyline",
        ))
        family_of_name[f["name"]] = f["family"]

surf = sys_.build_surface_mesh(intersections="none")
family = np.array([family_of_name[t] for t in surf.tags], dtype=object)

surf.write("lofs.vtu", cell_data={"family": family.astype(str)})
surf.write("lofs.npz")

print(f"\n{surf.n_cells} triangles, {surf.n_points} nodes")
print(f"  x: {surf.xyz[:, 0].min():.0f} .. {surf.xyz[:, 0].max():.0f}")
print(f"  y: {surf.xyz[:, 1].min():.0f} .. {surf.xyz[:, 1].max():.0f}")
print(f"  z: {surf.xyz[:, 2].min():.0f} .. {surf.xyz[:, 2].max():.0f}")


# checks

print("\nNW faults: geometry and dip direction")
normals = surf.normals()
cent = surf.centroids()
bad_dir = []
for f in kept:
    if f["family"] != "NW":
        continue
    m = surf.tag_mask(f["name"])
    z = surf.xyz[np.unique(surf.ien[m].ravel()), 2]
    mean_dip = np.degrees(np.arccos(np.abs(normals[m][:, 2]))).mean()
    want = dip_vector(f["trace"])
    n_h = normals[m][:, :2]
    agree = np.sign(n_h @ want)
    ok = np.abs(agree.sum()) == len(agree)
    if not ok:
        bad_dir.append(f["name"])
    print(f"  {f['name']:12s} z {z.min():8.0f}..{z.max():8.0f}  "
          f"dip {mean_dip:5.1f}  dip_dir {f['dip_dir']:>8s}  "
          f"normal {'consistent' if ok else 'MIXED'}")
if bad_dir:
    print(f"  normals not one-sided on: {', '.join(bad_dir)}")

nw_mask = np.array([family_of_name[t] == "NW" for t in surf.tags])
nw_nodes = np.unique(surf.ien[nw_mask].ravel())
z_above = surf.xyz[nw_nodes, 2].max()
print(f"\nburial: shallowest NW node z = {z_above:.0f} "
      f"(limit {NW_TOP:.0f}) "
      f"{'OK' if z_above <= NW_TOP + 1 else 'VIOLATED'}")

z_deep = surf.xyz[:, 2].min()
print(f"seismogenic base: deepest node z = {z_deep:.0f} "
      f"(limit {LOFS_BOTTOM:.0f}) "
      f"{'OK' if z_deep >= LOFS_BOTTOM - 1 else 'VIOLATED'}")

not_reaching = []
for f in kept:
    if f["family"] == "NW":
        continue
    m = surf.tag_mask(f["name"])
    if surf.xyz[np.unique(surf.ien[m].ravel()), 2].max() < -1:
        not_reaching.append(f["name"])
print(f"surface-breaking: {len(not_reaching)} non-NW fault(s) fail to reach z=0"
      + (f" ({', '.join(not_reaching)})" if not_reaching else ""))

# down-dip resolution: a triangle reaching from the top edge to the bottom
# edge leaves no interior node, so slip cannot taper across it. The nominal
# row count understates the real resolution because gmsh refines below the
# target size in the narrow direction.
print("\ndown-dip resolution")
for fam, (top, bot, dip) in GEOMETRY.items():
    m = np.array([family_of_name[t] == fam for t in surf.tags])
    if not m.any():
        continue
    width = (top - bot) / np.sin(np.radians(dip))
    z = surf.xyz[surf.ien[m]][:, :, 2]
    spans = ((np.abs(z.max(axis=1) - top) < 1)
             & (np.abs(z.min(axis=1) - bot) < 1))
    edge = np.sqrt(4 * surf.areas()[m].mean() / np.sqrt(3))
    print(f"  {fam:6s} width {width / 1e3:5.1f} km, nominal "
          f"{width / CL:4.1f} rows at CL, {width / edge:4.1f} rows at the "
          f"realised edge ({edge / 1e3:.1f} km); "
          f"{spans.sum()}/{m.sum()} triangles span the full width")

# meshed area is what sets the moment budget, so report it per family
areas = surf.areas()
print("\nmeshed area by family (km2)")
fam_area = {}
for t, a in zip(surf.tags, areas):
    fam = family_of_name[t]
    fam_area[fam] = fam_area.get(fam, 0.0) + a
total_area = sum(fam_area.values())
for fam in sorted(fam_area):
    print(f"  {fam:6s} {fam_area[fam] / 1e6:9.0f}  "
          f"({100 * fam_area[fam] / total_area:4.1f}% of total)")
nw_a = fam_area.get("NW", 0.0)
print(f"  NW / non-NW area ratio: {nw_a / (total_area - nw_a):.3f}")

tree = cKDTree(cent[~nw_mask])
d, j = tree.query(cent[nw_mask])
nw_names = surf.tags[nw_mask]
other_names = surf.tags[~nw_mask]
thresh = 0.5 * CL
risk = np.nonzero(d < thresh)[0]
print(f"\nclosest NW / non-NW centroid pair: {d.min() / 1e3:.2f} km "
      f"({nw_names[int(np.argmin(d))]} - {other_names[j[int(np.argmin(d))]]})")
print(f"  {len(risk)} NW triangle(s) within 0.5*CL ({thresh / 1e3:.1f} km) "
      f"of a non-NW triangle")
for k in risk[np.argsort(d[risk])]:
    print(f"    {d[k] / 1e3:5.2f} km  {nw_names[k]:12s} - {other_names[j[k]]}")