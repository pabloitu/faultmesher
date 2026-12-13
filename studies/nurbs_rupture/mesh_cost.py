import sys
import numpy as np
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))

# triangle quadrature rules (barycentric, weights sum to 1)
G3 = (np.array([[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]]), np.full(3, 1 / 3))
a1, b1, a2, b2 = 0.0597158717, 0.4701420641, 0.7974269853, 0.1012865073
G7 = (np.array([[1 / 3] * 3, [a1, b1, b1], [b1, a1, b1], [b1, b1, a1], [a2, b2, b2], [b2, a2, b2], [b2, b2, a2]]),
      np.r_[0.225, [0.1323941527] * 3, [0.1259391805] * 3])


def kern(y, x):
    r = y - x
    return 1 / np.linalg.norm(r, axis=-1) ** 3


def rule(T, x, q):
    b, w = q
    A = 0.5 * np.linalg.norm(np.cross(T[1] - T[0], T[2] - T[0]))
    return A * (w * kern(b @ T, x)).sum(), len(w)


def adaptive(T, x, tol, depth=0):
    """Hypersingular-like 1/r^3 integral by 4-way subdivision; returns (value, kernel calls)."""
    i3, n3 = rule(T, x, G3)
    i7, n7 = rule(T, x, G7)
    if abs(i7 - i3) <= tol * abs(i7) or depth > 14:
        return i7, n3 + n7
    m = 0.5 * (T[[0, 1, 2]] + T[[1, 2, 0]])
    tot, n = 0., n3 + n7
    for S in ([T[0], m[0], m[2]], [m[0], T[1], m[1]], [m[2], m[1], T[2]], [m[0], m[1], m[2]]):
        v, k = adaptive(np.array(S), x, tol, depth + 1)
        tot, n = tot + v, n + k
    return tot, n


def polar_sinh(T, x, n=12):
    """Same integral, polar about the projection of x with a sinh radial map."""
    nrm = np.cross(T[1] - T[0], T[2] - T[0])
    nrm /= np.linalg.norm(nrm)
    d = abs((x - T[0]) @ nrm)
    p = x - ((x - T[0]) @ nrm) * nrm
    g, w = np.polynomial.legendre.leggauss(n)
    tot = 0.
    for k in range(3):
        a, b = T[k], T[(k + 1) % 3]
        t = 0.5 * (g + 1)
        e = a + t[:, None] * (b - a)
        v = e - p
        rm = np.linalg.norm(v, axis=1)
        h = np.linalg.norm(np.cross(b - a, a - p)) / np.linalg.norm(b - a)
        sgn = np.sign(np.cross(a - p, b - a) @ nrm)
        q1 = np.arcsinh(rm / d)
        s = 0.5 * (g + 1)[None] * q1[:, None]
        r = d * np.sinh(s)
        y = p + (v / rm[:, None])[:, None] * r[..., None]
        f = kern(y, x) * r * d * np.cosh(s) * q1[:, None] * 0.5
        dth = h * np.linalg.norm(b - a) / rm ** 2 * 0.5 * w
        tot += sgn * (f * w[None]).sum(1) @ dth
    return abs(tot), 3 * n * n


def shapes(area=1.0):
    out = {}
    for name, ar in (('equilateral', None), ('right isosceles', 1.0), ('aspect 4', 4.0), ('aspect 10', 10.0),
                     ('aspect 30', 30.0)):
        if ar is None:
            T = np.array([[0, 0, 0], [1, 0, 0], [0.5, np.sqrt(3) / 2, 0]])
        else:
            T = np.array([[0, 0, 0], [ar, 0, 0], [ar / 2, 1, 0]]) if ar != 1.0 else np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
        A = 0.5 * np.linalg.norm(np.cross(T[1] - T[0], T[2] - T[0]))
        out[name] = T * np.sqrt(area / A)
    return out


def unique_pairs(xyz, ien, cut):
    """Near-field element pairs and how many differ up to translation."""
    from scipy.spatial import cKDTree
    c = xyz[ien].mean(1)
    pr = cKDTree(c).query_pairs(cut, output_type='ndarray')
    pr = np.r_[pr, pr[:, ::-1], np.c_[np.arange(len(c)), np.arange(len(c))]]
    h = np.sqrt(2 * np.linalg.norm(np.cross(xyz[ien[:, 1]] - xyz[ien[:, 0]], xyz[ien[:, 2]] - xyz[ien[:, 0]]), axis=1).mean())
    rel = np.concatenate([xyz[ien[pr[:, 0]]] - c[pr[:, 1], None], xyz[ien[pr[:, 1]]] - c[pr[:, 1], None]], 1)
    key = np.round(rel.reshape(len(pr), -1) / (1e-6 * h)).astype(np.int64)
    return len(pr), len(np.unique(key, axis=0))


def structured(L, W, h, dip=90.):
    nx, nz = int(round(L / h)), int(round(W / h))
    u, v = np.meshgrid(np.linspace(0, L, nx + 1), np.linspace(0, W, nz + 1), indexing='ij')
    b = np.radians(dip)
    xyz = np.c_[u.ravel(), v.ravel() * np.cos(b), -v.ravel() * np.sin(b)]
    k = np.arange(len(xyz)).reshape(nx + 1, nz + 1)
    a, b_, c, e = k[:-1, :-1].ravel(), k[1:, :-1].ravel(), k[1:, 1:].ravel(), k[:-1, 1:].ravel()
    return xyz, np.r_[np.c_[a, b_, c], np.c_[a, c, e]]


if __name__ == '__main__':
    print('# cost of one near-singular 1/r^3 element integral, target above the centroid, element area 1')
    print(f"{'shape':16s}{'d/h':>6s}{'adaptive calls':>16s}{'polar-sinh calls':>18s}{'rel diff':>10s}")
    for name, T in shapes().items():
        cen = T.mean(0)
        for dh in (1.0, 0.2, 0.05, 0.01):
            x = cen + [0, 0, dh]
            va, na = adaptive(T, x, 1e-6)
            vp, npn = polar_sinh(T, x, 16)
            print(f'{name:16s}{dh:6.2f}{na:16d}{npn:18d}{abs(va - vp) / vp:10.1e}')
    print('\n# target near an edge midpoint (d/h = 0.05), polar-sinh checked at 16 and 32')
    for name, T in shapes().items():
        x = 0.5 * (T[0] + T[1]) + [0, 0.02 * np.linalg.norm(T[2] - T[0]), 0.05]
        va, na = adaptive(T, x, 1e-6)
        v1, n1 = polar_sinh(T, x, 16)
        v2, n2 = polar_sinh(T, x, 32)
        print(f'{name:16s} adaptive {na:7d} calls; polar-sinh 16: {abs(v1 - v2) / v2:.1e} rel err ({n1} calls)')

    print('\n# near-field pairs (centroids within 3h) on a 20 x 10 km vertical fault, h = 500 m')
    from faultmesher import Fault, FaultSystem
    import faultmesher
    faultmesher.verbose = False
    xyz, ien = structured(20000, 10000, 500)
    print('structured grid:', dict(zip(('pairs', 'distinct up to translation'), unique_pairs(xyz, ien, 1500))), len(ien), 'tris')
    sy = FaultSystem(cl=500)
    sy.add(Fault('f', np.array([[0, 0], [20000, 0]]), 0, -10000, 90, curve_type='polyline'))
    m = sy.build_surface_mesh()
    print('gmsh unstructured:', dict(zip(('pairs', 'distinct up to translation'), unique_pairs(m.xyz, m.ien, 1500))), m.n_cells, 'tris')
