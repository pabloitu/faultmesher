"""Line QBX for the normal derivative of a Laplace double layer (hypersingular, stress-like).

The field along the line c + s e through an expansion centre c is expanded
with the Legendre generating function, 1/|c + s e - y| = sum s^k P_k(mu) / rho^(k+1),
so its coefficients need only smooth quadrature at distance r from the surface.
"""
import sys
import time
import numpy as np
from numpy.polynomial import legendre as L
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import spl
from bem_demo import spline_int, rho_f, s as surf


def panels(m, q):
    """Tensor Gauss points of an m x m panelization of [0, 1]^2, q x q per panel."""
    g, w = L.leggauss(q)
    e = np.linspace(0, 1, m + 1)
    u = (0.5 * (g[None] + 1) * np.diff(e)[:, None] + e[:-1, None]).ravel()
    wu = (0.5 * w[None] * np.diff(e)[:, None]).ravel()
    U, V = np.meshgrid(u, u, indexing='ij')
    W = np.outer(wu, wu)
    S, Su, Sv = surf.eval(U.ravel(), V.ravel(), d=1)
    return S, np.cross(Su, Sv) * W.ravel()[:, None], rho_f(U.ravel(), V.ravel())


def qbx(x, e, r, src, p):
    """Normal derivative d/ds at target x = c + s0 e of the double layer, from centre c = x + r e."""
    S, nA, rho = src
    c = x + r * e
    w = S - c
    R = np.linalg.norm(w, axis=1)
    mu = (w @ e) / R
    s0 = -r
    tot = 0.
    for k in range(1, p + 1):
        ck = np.zeros(k + 1)
        ck[k] = 1
        Pk, dPk = L.legval(mu, ck), L.legval(mu, L.legder(ck))
        dmu = e[None] / R[:, None] - (w @ e)[:, None] * w / R[:, None] ** 3
        g = dPk[:, None] * dmu / R[:, None] ** (k + 1) - (k + 1) * Pk[:, None] * w / R[:, None] ** (k + 3)
        a = (rho * (g * nA).sum(1)).sum()
        tot -= k * a * s0 ** (k - 1)
    return tot


if __name__ == '__main__':
    u0, v0 = 0.47, 0.53
    S0, Su, Sv = surf.eval(u0, v0, d=1)
    n = np.cross(Su, Sv)[0]
    n /= np.linalg.norm(n)
    h = 10000 / 20
    print('# cylinder fault R=10 km, smooth density; derivative along the normal of the double layer')
    for d in (1.0, 10.0, 100.0):
        x = S0[0] + d * n
        ref = spline_int(x, rho_f, n=120, grad=True) @ n
        print(f'\ntarget d = {d:g} m, reference {ref:.6e}')
        for m, q in ((20, 4), (20, 8), (40, 8)):
            src = panels(m, q)
            for rr in (h / 2, h):
                row = []
                for p in (4, 8, 16, 24):
                    t = time.time()
                    v = qbx(x, n, rr, src, p)
                    row.append(f'p={p}: {abs(v - ref) / abs(ref):.1e}')
                print(f'  panels {m}x{m}, {q}x{q} pts (h_panel {10000 / m:.0f} m), r = {rr:.0f} m: ' + ', '.join(row))
    print('\n# a second, parallel fault at distance delta in front of the target (centre side); the expansion fails once it enters the centre ball')
    x = S0[0] + 10.0 * n
    src = panels(40, 8)
    for delta in (2000., 600., 300., 150.):
        S2, nA2, rho2 = src
        two = (np.r_[S2, S2 + (delta + 10.0) * n], np.r_[nA2, nA2], np.r_[rho2, rho2])
        ref = (spline_int(x, rho_f, n=120, grad=True) + spline_int(x - (delta + 10.0) * n, rho_f, n=120, grad=True)) @ n
        out = [f'p={p}: {abs(qbx(x, n, 250., two, p) - ref) / abs(ref):.1e}' for p in (8, 16, 24)]
        print(f'  delta = {delta:5.0f} m, r = 250 m: ' + ', '.join(out))
