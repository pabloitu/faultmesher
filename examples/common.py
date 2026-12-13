"""Shared helpers for the examples: element size, output paths and figures.

Environment variables, used by ``tests/test_examples.py``:

- ``FM_COARSE``: multiplies every element size (default 1).
- ``FM_OUT``: folder for meshes and figures (default: the script's folder).
- ``FM_FIG=0``: skip figures.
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
    if os.environ.get("FM_FIG") == "0":
        return None
    import pyvista as pv
    panels = [p if isinstance(p, dict) else {"mesh": p} for p in panels]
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
    """Nodes shared by two or more faults, as a pyvista point set for ``extra``."""
    import pyvista as pv
    n = np.zeros(m.n_points, int)
    for f in m.fault_names:
        n[np.unique(m.ien[m.tags == f])] += 1
    return pv.PolyData(m.xyz[n > 1] if (n > 1).any() else np.zeros((1, 3)))


RED = {"color": "#d62728", "point_size": 7, "render_points_as_spheres": True}
