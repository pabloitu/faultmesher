"""Build every gallery scenario, check it, and render it.

    python examples/gallery/run.py            # all scenarios
    python examples/gallery/run.py listric    # some of them

Writes ``out/<name>.vtu``, ``out/<name>_splines.json`` and ``img/<name>.png``,
and prints the checks and quality per scenario.
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pyvista as pv

import faultmesher
from faultmesher import spline
sys.path.insert(0, str(Path(__file__).parent))
from scenarios import SCENARIOS  # noqa: E402

HERE = Path(__file__).parent
VIEWS = {"subduction": (-1.0, -0.35, 0.9), "slab": (-0.35, -1.0, 0.45), "listric": (-0.4, -1.0, 0.9)}
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3", "#8C8C8C", "#CCB974",
          "#64B5CD"]


def render(m, path, title, zscale=1.0, splines=None, view=(-0.55, -1.0, 0.75)):
    """Faults coloured by name with mesh edges, plus depth contours, off screen."""
    g = m.to_pyvista()
    g.points[:, 2] *= zscale
    names = m.fault_names
    p = pv.Plotter(off_screen=True, window_size=(1600, 1000))
    p.set_background("white")
    if len(names) == 1:
        g["depth (km)"] = g.points[:, 2] / zscale / 1000
        p.add_mesh(g, scalars="depth (km)", cmap="viridis", show_edges=True, edge_color="#303030", line_width=0.3,
                   edge_opacity=0.25, smooth_shading=True, scalar_bar_args={"color": "black"})
        names = []
    for k, n in enumerate(names):
        sub = g.extract_cells(np.flatnonzero(m.tags == n))
        p.add_mesh(sub, color=COLORS[k % len(COLORS)], show_edges=True, edge_color="#303030", line_width=0.3,
                   edge_opacity=0.35, smooth_shading=True, specular=0.3, ambient=0.2)
    if splines:
        for s in splines.values():
            net = s.control_net()
            net.points[:, 2] *= zscale
            p.add_mesh(net.extract_all_edges(), color="#333333", line_width=1, opacity=0.35)
    p.add_text(title, font_size=14, color="black")
    b = np.array(g.bounds).reshape(3, 2)
    c = b.mean(1)
    d = np.array(view, float)
    p.camera_position = [tuple(c + 1.6 * np.linalg.norm(np.ptp(b, axis=1)) * d / np.linalg.norm(d)), tuple(c),
                         (0, 0, 1)]
    p.reset_camera()
    p.camera.zoom(1.15)
    p.screenshot(str(path))
    p.close()


def run(name, **kw):
    faultmesher.verbose = False
    t = time.time()
    s, mk = SCENARIOS[name](**kw)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = s.build_surface_mesh(**mk)
    dt = time.time() - t
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "img").mkdir(exist_ok=True)
    m.write(str(HERE / "out" / f"{name}.vtu"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        surfs = s.to_splines()
    spline.write(surfs, HERE / "out" / f"{name}_splines.json")
    chk = m.check(conformed=mk.get("intersections") == "conform")
    q = m.quality()
    print(f"{name}: {len(s.faults)} faults, {m.n_cells} triangles, {dt:.1f} s")
    print(f"  checks {chk}")
    print(f"  min angle {min(v['min_angle'] for v in q.values()):.1f} deg, "
          f"aspect p95 {max(v['aspect_p95'] for v in q.values()):.2f}, "
          f"spline fit rms {max(v.err['rms'] for v in surfs.values()):.1f} m")
    for x in w:
        print(f"  warning: {str(x.message)[:140]}")
    zs = {"slab": 5.0, "subduction": 3.0}.get(name, 1.0)
    view = VIEWS.get(name, (-0.55, -1.0, 0.75))
    render(m, HERE / "img" / f"{name}.png", f"{name}: {len(s.faults)} faults, {m.n_cells} triangles", zs,
           surfs if name in ("seismicity", "tsurf") else None, view)
    return m, chk


def montage(names, path, cols=3):
    """All renders on one sheet."""
    import matplotlib.pyplot as plt
    rows = -(-len(names) // cols)
    fig, ax = plt.subplots(rows, cols, figsize=(6 * cols, 3.75 * rows))
    for a, n in zip(ax.ravel(), list(names) + [None] * (rows * cols - len(names))):
        a.axis("off")
        if n:
            a.imshow(plt.imread(HERE / "img" / f"{n}.png")[40:-20, 60:-60])
    fig.subplots_adjust(0, 0, 1, 1, 0.01, 0.01)
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    names = sys.argv[1:] or list(SCENARIOS)
    for n in names:
        run(n)
    if not sys.argv[1:]:
        montage(names, HERE / "img" / "gallery.png")
