from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


def node_tags(m):
    t = np.full(m.n_points, -1)
    t[m.ien.ravel()] = np.repeat(np.unique(m.tags, return_inverse=True)[1], 3)
    return t


def arrival(m, hypo, vr, jump=0.0, delay=0.0, ring=2):
    """Rupture arrival time at mesh nodes, as shortest paths along the faults.

    Parameters
    ----------
    m : SurfaceMesh
    hypo : (3,) or (k, 3) array
        Hypocentre(s); each starts at its nearest node at t=0.
    vr : float or (n_points,) array
        Rupture speed, m/s.
    jump : float
        Nodes of different faults closer than this are linked, so the
        rupture can jump gaps between faults that share no nodes.
    delay : float
        Extra time, s, for every jump.
    ring : int
        1 uses mesh edges only; 2 adds second-ring links, which cuts the
        zig-zag excess of graph distances from ~8% to ~2%.

    Returns
    -------
    t0 : (n_points,) array
        inf where unreachable.
    """
    e = np.r_[m.ien[:, [0, 1]], m.ien[:, [1, 2]], m.ien[:, [2, 0]]]
    n = m.n_points
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(float)
    if ring > 1:
        A = ((A + A @ A) > 0).astype(float)
    i, j = A.nonzero()
    k = i < j
    i, j = i[k], j[k]
    v = np.broadcast_to(np.asarray(vr, float), (n,))
    w = np.linalg.norm(m.xyz[i] - m.xyz[j], axis=1) / (0.5 * (v[i] + v[j]))
    if jump > 0 and m.tags is not None:
        tg = node_tags(m)
        pr = cKDTree(m.xyz).query_pairs(jump, output_type='ndarray')
        pr = pr[tg[pr[:, 0]] != tg[pr[:, 1]]]
        d = np.linalg.norm(m.xyz[pr[:, 0]] - m.xyz[pr[:, 1]], axis=1)
        i, j = np.r_[i, pr[:, 0]], np.r_[j, pr[:, 1]]
        w = np.r_[w, d / (0.5 * (v[pr[:, 0]] + v[pr[:, 1]])) + delay]
    G = coo_matrix((w, (i, j)), shape=(n, n)).tocsr()
    src = cKDTree(m.xyz).query(np.atleast_2d(hypo))[1]
    return dijkstra(G, directed=False, indices=np.unique(src), min_only=True)


# source time functions: cumulative F(x) and rate F'(x) on x in [0, 1]
STF = {
    'boxcar': (lambda x: x, lambda x: np.ones_like(x)),
    'triangle': (lambda x: np.where(x < .5, 2 * x ** 2, 1 - 2 * (1 - x) ** 2),
                 lambda x: np.where(x < .5, 4 * x, 4 * (1 - x))),
    'cosine': (lambda x: 0.5 * (1 - np.cos(np.pi * x)), lambda x: 0.5 * np.pi * np.sin(np.pi * x)),
}


def slip_at(t, t0, tr, D, stf='cosine', rate=False):
    """Slip (or slip rate) at time t from arrival t0, rise time tr and final slip D."""
    x = np.clip((t - t0) / tr, 0, 1)
    F, dF = STF[stf]
    if not rate:
        return D * F(x)
    on = (t >= t0) & (t <= t0 + tr)
    return np.where(on, D / tr * dF(x), 0.0)


def kinematic(m, hypo, vr=2800., tr=2.0, D=1.0, stf='cosine', **kw):
    """Point fields t0, tr, D of a kinematic rupture; the whole history follows from them."""
    n = m.n_points
    t0 = arrival(m, hypo, vr, **kw)
    return {'t0': t0, 'tr': np.broadcast_to(np.asarray(tr, float), (n,)).copy(),
            'D': np.broadcast_to(np.asarray(D, float), (n,)).copy(), 'stf': stf}


def times(r, n=200):
    fin = np.isfinite(r['t0'])
    return np.linspace(0, (r['t0'][fin] + r['tr'][fin]).max(), n)


def write_pvd(m, r, path, ts, fields=('slip', 'rate')):
    """ParaView time series: one .vtu per step plus a .pvd index."""
    path = Path(path)
    d = path.with_suffix('')
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, t in enumerate(ts):
        pd = {}
        if 'slip' in fields:
            pd['slip'] = slip_at(t, r['t0'], r['tr'], r['D'], r['stf'])
        if 'rate' in fields:
            pd['rate'] = slip_at(t, r['t0'], r['tr'], r['D'], r['stf'], rate=True)
        f = d / f'{d.name}_{k:04d}.vtu'
        m.to_pyvista(point_data=pd).save(f)
        rows.append(f'<DataSet timestep="{t:.6g}" file="{d.name}/{f.name}"/>')
    path.write_text('<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1">\n<Collection>\n'
                    + '\n'.join(rows) + '\n</Collection>\n</VTKFile>\n')
    return path


def animate(m, r, path, ts, field='rate', clim=None, cmap='inferno', fps=20, camera=None, off=True):
    """Movie of slip or slip rate, updating one actor in place (no files per frame)."""
    import pyvista as pv
    g = m.to_pyvista(point_data={'t0': r['t0']})
    fn = lambda t: slip_at(t, r['t0'], r['tr'], r['D'], r['stf'], rate=field == 'rate')
    g.point_data[field] = fn(ts[0])
    if clim is None:
        clim = (0, np.nanmax(r['D'] / r['tr']) * 1.6 if field == 'rate' else np.nanmax(r['D']))
    p = pv.Plotter(off_screen=off, window_size=(1000, 600))
    p.add_mesh(g, scalars=field, clim=clim, cmap=cmap, show_edges=False)
    p.add_mesh(g.extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False,
                                       non_manifold_edges=True), color='k', line_width=1)
    txt = p.add_text('', position='upper_left', font_size=10)
    if camera is not None:
        p.camera_position = camera
    else:
        p.view_isometric()
    p.open_movie(str(path), framerate=fps) if str(path).endswith('.mp4') else p.open_gif(str(path), fps=fps)
    for t in ts:
        g.point_data[field] = fn(t)
        txt.SetText(2, f't = {t:5.1f} s')
        p.write_frame()
    p.close()
    return path
