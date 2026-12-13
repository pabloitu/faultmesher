"""Shared helpers for the examples: element size, output paths and figures.

Environment variables, used by ``tests/test_examples.py``:

- ``FM_COARSE``: multiplies every element size (default 1).
- ``FM_OUT``: folder for meshes and figures (default: the script's folder).
- ``FM_FIG=0``: skip figures.
- ``FM_WEB=dir``: also write each figure's scene as JSON for ``viewer/``.
"""
import os
import sys
from pathlib import Path

import numpy as np

import faultmesher

faultmesher.verbose = False
COARSE = float(os.environ.get("FM_COARSE", 1))
SCRIPT = Path(sys.argv[0]).resolve()
DATA = Path(__file__).parent / "data"
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3", "#8C8C8C", "#CCB974",
          "#64B5CD"]


def cl(x):
    """Element size, scaled by ``FM_COARSE``."""
    return x * COARSE


def out(name):
    """Path of an output file: next to the script, or in ``FM_OUT``."""
    d = Path(os.environ.get("FM_OUT", SCRIPT.parent))
    d.mkdir(parents=True, exist_ok=True)
    return d / name


def show(*panels, name=None, zscale=1.0, view=(-0.55, -1.0, 0.75), size=(1000, 650), zoom=1.1):
    """Render panels side by side, off screen, to ``<script>.png``.

    Parameters
    ----------
    *panels : SurfaceMesh or dict
        A dict takes ``mesh`` (SurfaceMesh or pyvista dataset), ``title``,
        ``scalars`` (cell or point array, or ``"depth"``), ``cmap``, ``clim``,
        ``points`` ((n, 3) array, or (array, values)), ``lines`` (list of
        (n, 2|3) arrays), ``extra`` (list of (pyvista dataset, kwargs)).
        Without scalars, faults get one colour each.
    name : str, optional
        File name without extension; the script's name by default.
    zscale : float
        Vertical exaggeration.
    view : 3-tuple
        Direction from the scene centre to the camera.
    """
    panels = [p if isinstance(p, dict) else {"mesh": p} for p in panels]
    if os.environ.get("FM_WEB"):
        web(panels, name or SCRIPT.stem, zscale)
    if os.environ.get("FM_FIG") == "0":
        return None
    import pyvista as pv
    p = pv.Plotter(off_screen=True, shape=(1, len(panels)), window_size=(size[0] * len(panels), size[1]),
                   border=False)
    p.set_background("white")
    for k, pn in enumerate(panels):
        p.subplot(0, k)
        b = draw(p, pn, zscale)
        c = b.mean(1)
        d = np.asarray(pn.get("view", view), float)
        r = 1.6 * np.linalg.norm(np.ptp(b, axis=1))
        p.camera_position = [tuple(c + r * d / np.linalg.norm(d)), tuple(c), (0, 0, 1)]
        p.reset_camera()
        p.camera.zoom(pn.get("zoom", zoom))
        if pn.get("title"):
            p.add_text(pn["title"], font_size=11, color="black")
    path = out(f"{name or SCRIPT.stem}.png")
    p.screenshot(str(path))
    p.close()
    return path


def draw(p, pn, zscale):
    import pyvista as pv
    m = pn.get("mesh")
    bs = []
    edge = dict(show_edges=True, edge_color="#303030", line_width=0.3, edge_opacity=0.35, smooth_shading=True,
                specular=0.2, ambient=0.35)
    bar = {"color": "black", "title_font_size": 14, "label_font_size": 12, "vertical": False, "width": 0.4,
           "position_x": 0.55, "position_y": 0.04}
    if m is not None:
        g = m.to_pyvista() if hasattr(m, "to_pyvista") else m.copy()
        g.points[:, 2] *= zscale
        s = pn.get("scalars")
        if isinstance(s, str) and s == "depth":
            g["depth (km)"] = -g.points[:, 2] / zscale / 1000
            s = "depth (km)"
        if s is not None:
            if not isinstance(s, str):
                g[pn.get("label", "value")] = s
                s = pn.get("label", "value")
            p.add_mesh(g, scalars=s, cmap=pn.get("cmap", "viridis"), clim=pn.get("clim"), scalar_bar_args=bar,
                       **edge)
        elif hasattr(m, "fault_names"):
            for k, n in enumerate(m.fault_names):
                sub = g.extract_cells(np.flatnonzero(m.tags == n))
                p.add_mesh(sub, color=COLORS[k % len(COLORS)], **edge)
        else:
            p.add_mesh(g, color=COLORS[0], **edge)
        bs.append(np.array(g.bounds).reshape(3, 2))
    pts = pn.get("points")
    if pts is not None:
        xyz, v = pts if isinstance(pts, tuple) else (pts, None)
        c = pv.PolyData(np.c_[xyz[:, :2], xyz[:, 2] * zscale])
        if v is None:
            p.add_mesh(c, color="#555555", point_size=2, render_points_as_spheres=True, opacity=0.5)
        else:
            v = np.asarray(v)
            if (v < 0).any():
                p.add_mesh(c.extract_points(v < 0, adjacent_cells=False), color="#888888", point_size=3,
                           render_points_as_spheres=True, opacity=0.3)
            c = c.extract_points(v >= 0, adjacent_cells=False)
            c["v"] = v[v >= 0]
            p.add_mesh(c, scalars="v", cmap=pn.get("pcmap", "tab10"), clim=(0, 9), point_size=5,
                       render_points_as_spheres=True, show_scalar_bar=False)
        bs.append(np.array(c.bounds).reshape(3, 2))
    for ln in pn.get("lines", []):
        ln = np.asarray(ln, float)
        ln = np.c_[ln[:, :2], ln[:, 2] * zscale if ln.shape[1] > 2 else np.zeros(len(ln))]
        p.add_mesh(pv.lines_from_points(ln), color="black", line_width=3)
        bs.append(np.c_[ln.min(0), ln.max(0)])
    for obj, kw in pn.get("extra", []):
        obj = obj.copy()
        obj.points[:, 2] *= zscale
        p.add_mesh(obj, **kw)
        bs.append(np.array(obj.bounds).reshape(3, 2))
    b = np.array(bs)
    return np.c_[b[:, :, 0].min(0), b[:, :, 1].max(0)]


def junctions(m):
    """Edges shared by two or more faults (the conformed intersection lines), as pyvista lines for ``extra``."""
    import pyvista as pv
    e = np.r_[m.ien[:, [0, 1]], m.ien[:, [1, 2]], m.ien[:, [2, 0]]]
    e = np.c_[np.sort(e, axis=1), np.tile(np.unique(m.tags, return_inverse=True)[1], 3)]
    e = np.unique(e, axis=0)
    k, c = np.unique(e[:, :2], axis=0, return_counts=True)
    k = k[c > 1]
    if not len(k):
        return pv.PolyData(np.zeros((1, 3)))
    return pv.PolyData(m.xyz, lines=np.c_[np.full(len(k), 2), k].ravel())


RED = {"color": "#d62728", "line_width": 5, "render_lines_as_tubes": True}


def web(panels, name, zscale):
    """Write the panels as a JSON scene (base64 arrays) for the browser viewer."""
    import base64
    import json
    import matplotlib
    import pyvista as pv

    def b64(a, t):
        return base64.b64encode(np.ascontiguousarray(a, t).tobytes()).decode()

    def rgb(c):
        return [int(255 * v) for v in matplotlib.colors.to_rgb(c)]

    def surf(g, col=None, vals=None, pn=None):
        g = g.extract_surface().triangulate()
        if g.n_cells == 0:
            return None
        f = g.faces.reshape(-1, 4)[:, 1:]
        d = {"kind": "mesh", "pos": b64(g.points, "<f4"), "idx": b64(f, "<u4")}
        if vals is not None:
            cm = matplotlib.colormaps[pn.get("cmap", "viridis")]
            lo, hi = pn.get("clim") or (np.nanmin(vals), np.nanmax(vals))
            d["col"] = b64(255 * cm(np.clip((vals - lo) / (hi - lo + 1e-12), 0, 1))[:, :3], "u1")
            d["bar"] = [pn.get("label", "value"), float(lo), float(hi), [rgb(cm(t)) for t in np.linspace(0, 1, 9)]]
        else:
            d["rgb"] = rgb(col or COLORS[0])
        return d

    out_ = []
    for pn in panels:
        items, m = [], pn.get("mesh")
        if m is not None:
            g = m.to_pyvista() if hasattr(m, "to_pyvista") else m.copy()
            s = pn.get("scalars")
            if isinstance(s, str) and s == "depth":
                s = -g.points[:, 2] / 1000
                pn = dict(pn, label="depth (km)")
            if s is not None and not isinstance(s, str):
                s = np.asarray(s, float)
                if len(s) == g.n_cells:
                    g.cell_data["v"] = s
                    s = g.cell_data_to_point_data().point_data["v"]
                g.point_data["v"] = s
                gs = g.extract_surface().triangulate()
                items.append(surf(gs, vals=np.asarray(gs.point_data["v"]), pn=pn))
            elif hasattr(m, "fault_names"):
                for k, n in enumerate(m.fault_names):
                    it = surf(g.extract_cells(np.flatnonzero(m.tags == n)), COLORS[k % len(COLORS)])
                    it["name"] = str(n)
                    items.append(it)
            elif g.n_cells and g.extract_surface().n_faces_strict:
                items.append(surf(g))
        pts = pn.get("points")
        if pts is not None:
            xyz, v = pts if isinstance(pts, tuple) else (pts, None)
            c = np.full((len(xyz), 3), 136.0)
            if v is not None:
                v = np.asarray(v)
                cm = matplotlib.colormaps["tab10"]
                c[v >= 0] = 255 * cm(v[v >= 0] % 10)[:, :3]
            items.append({"kind": "points", "pos": b64(xyz, "<f4"), "col": b64(c, "u1")})
        for ln in pn.get("lines", []):
            ln = np.asarray(ln, float)
            ln = np.c_[ln[:, :2], ln[:, 2] if ln.shape[1] > 2 else np.zeros(len(ln))]
            items.append({"kind": "line", "pos": b64(ln, "<f4"), "rgb": [0, 0, 0]})
        for obj, kw in pn.get("extra", []):
            if obj.n_cells and obj.extract_surface().n_faces_strict:
                items.append(surf(obj, kw.get("color", "#333333")))
            elif obj.n_lines:
                ln = obj.lines.reshape(-1, 3)[:, 1:] if np.all(obj.lines[::3] == 2) else None
                if ln is not None and len(ln) > 50:
                    items.append({"kind": "segs", "pos": b64(obj.points[ln.ravel()], "<f4"),
                                  "rgb": rgb(kw.get("color", "#333333"))})
                else:
                    for k in range(obj.n_cells):
                        items.append({"kind": "line", "pos": b64(obj.get_cell(k).points, "<f4"),
                                      "rgb": rgb(kw.get("color", "#333333"))})
            else:
                items.append({"kind": "points", "pos": b64(obj.points, "<f4"),
                              "col": b64(np.tile(rgb(kw.get("color", "#d62728")), (obj.n_points, 1)), "u1"),
                              "size": 2})
        out_.append({"title": pn.get("title", ""), "items": [i for i in items if i]})
    d = Path(os.environ["FM_WEB"])
    d.mkdir(parents=True, exist_ok=True)
    key = f"{SCRIPT.parent.name}_{name}"
    (d / f"{key}.json").write_text(json.dumps({"name": key, "zscale": zscale, "panels": out_}))
