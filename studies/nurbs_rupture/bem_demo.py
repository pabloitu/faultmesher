import sys, time
import numpy as np
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import spl

R, phi, H = 10000., np.pi / 3, 10000.
s = spl.cylinder(R, phi, H)
rho_f = lambda u, v: np.sin(np.pi * u) * np.sin(np.pi * v)


def kern(S, N, x, grad):
    r = S - x
    r2 = (r * r).sum(-1)
    rn = (r * N).sum(-1)
    if not grad:
        return rn / r2 ** 1.5
    return -N / r2[:, None] ** 1.5 + 3 * rn[:, None] * r / r2[:, None] ** 2.5


def spline_int(x, rho, n=40, grad=False):
    """Double-layer potential (or its gradient) of density rho on s at x.

    Polar coordinates about the closest parameter point, sinh map in the
    radial variable scaled by the parametric distance.
    """
    u0, v0 = s.closest(x[None])
    u0, v0 = u0[0], v0[0]
    S0, Su, Sv = s.eval(u0, v0)
    d = np.linalg.norm(S0[0] - x)
    dp = max(d / np.sqrt(np.linalg.norm(Su) * np.linalg.norm(Sv)), 1e-12)
    g, w = np.polynomial.legendre.leggauss(n)
    tot = 0.
    cs = [(0, 0), (1, 0), (1, 1), (0, 1)]
    for k in range(4):
        a, b = np.array(cs[k], float), np.array(cs[(k + 1) % 4], float)
        th = 0.5 * (g + 1)
        e = a + th[:, None] * (b - a)
        vec = e - [u0, v0]
        rm = np.linalg.norm(vec, axis=1)
        if rm.max() < 1e-14:
            continue
        dirs = vec / np.maximum(rm, 1e-300)[:, None]
        perp = abs((b - a)[0] * (a - [u0, v0])[1] - (b - a)[1] * (a - [u0, v0])[0])
        if perp < 1e-14:
            continue
        # integrate over the triangle (apex, a, b): param by t along edge, polar radius
        tq = 0.5 * (g + 1)
        q1 = np.arcsinh(rm / dp)
        sq = 0.5 * (g + 1)[None, :] * q1[:, None]
        rr = dp * np.sinh(sq)
        jac = dp * np.cosh(sq) * q1[:, None] * 0.5
        U = u0 + dirs[:, 0:1] * rr
        V = v0 + dirs[:, 1:2] * rr
        Sx, Sux, Svx = s.eval(U.ravel(), V.ravel())
        Nn = np.cross(Sux, Svx)
        f = kern(Sx, Nn, x, grad) * (rho(U.ravel(), V.ravel()) if grad is False else rho(U.ravel(), V.ravel())[:, None])
        f = f.reshape(rr.shape + f.shape[1:])
        # polar area element r dr dtheta, dtheta = perp / rm^2 dt
        wt = (w[None, :] * jac * rr) * (perp / rm ** 2 * 0.5 * w)[:, None]
        tot = tot + np.tensordot(wt, f, axes=([0, 1], [0, 1]))
    return tot


def tri_omega(P, x):
    a, b, c = P[:, 0] - x, P[:, 1] - x, P[:, 2] - x
    la, lb, lc = [np.linalg.norm(z, axis=1) for z in (a, b, c)]
    det = np.einsum('ij,ij->i', a, np.cross(b, c))
    den = la * lb * lc + (a * b).sum(1) * lc + (a * c).sum(1) * lb + (b * c).sum(1) * la
    return 2 * np.arctan2(det, den)


def tri_grad(P, x):
    g = 0.
    for i, j in ((0, 1), (1, 2), (2, 0)):
        r1, r2 = x - P[:, i], x - P[:, j]
        n1, n2 = np.linalg.norm(r1, axis=1), np.linalg.norm(r2, axis=1)
        c = np.cross(r1, r2)
        g = g + c * ((n1 + n2) / (n1 * n2 * (n1 * n2 + (r1 * r2).sum(1))))[:, None]
    return g


def facets(n):
    xyz, ien, uv = s.tess(n, n)
    cuv = uv[ien].mean(1)
    return xyz[ien], cuv


def facet_eval(P, cuv, x, rho, grad, sgn):
    w = rho(cuv[:, 0], cuv[:, 1])
    if grad:
        return sgn * (w[:, None] * tri_grad(P, x)).sum(0)
    return (w * tri_omega(P, x)).sum()


if __name__ == '__main__':
    one = lambda u, v: np.ones_like(u)
    P, cuv = facets(10)
    P2, cuv2 = facets(40)
    h = np.linalg.norm(P[:, 1] - P[:, 0], axis=1).mean()
    print(f'cylinder R={R/1e3:.0f} km, 60 deg x {H/1e3:.0f} km; facets h~{h:.0f} m, sagitta h^2/8R = {h*h/8/R:.1f} m')
    xt = np.array([6000., 2000., -5000.])
    sg = np.sign(spline_int(xt, one, grad=True) @ tri_grad(P, xt).sum(0))
    print(f'far check: spline {spline_int(xt, one):.6f}  facets {facet_eval(P, cuv, xt, one, False, 1):.6f}')
    sites = {'node': (0.5, 0.5), 'edge': (0.55, 0.5), 'centroid': (0.5 + 2 / 30, 0.5 + 1 / 30)}
    rows = []
    for name, (u, v) in sites.items():
        S0, Su, Sv = s.eval(u, v)
        nrm = np.cross(Su, Sv)[0]
        nrm /= np.linalg.norm(nrm)
        for d in (1, 10, 100, 1000):
            for side in (1, -1):
                x = S0[0] + side * d * nrm
                ref = spline_int(x, rho_f, n=120)
                gref = spline_int(x, rho_f, n=120, grad=True)
                lo = spline_int(x, rho_f, n=24)
                glo = spline_int(x, rho_f, n=24, grad=True)
                fa = facet_eval(P, cuv, x, rho_f, False, sg)
                gfa = facet_eval(P, cuv, x, rho_f, True, sg)
                gf2 = facet_eval(P2, cuv2, x, rho_f, True, sg)
                e = lambda a: np.linalg.norm(a - gref) / np.linalg.norm(gref)
                rows.append((name, d * side, ref, abs(lo - ref) / abs(ref), abs(fa - ref) / abs(ref),
                             np.linalg.norm(gref), e(glo), e(gfa), e(gf2)))
    print(f"{'site':9s}{'d[m]':>7s} {'phi ref':>10s} {'spl24 err':>10s} {'facet err':>10s} {'|grad| ref':>12s} {'spl24 err':>10s} {'facet err':>10s} {'fct/4 err':>10s}")
    for r in rows:
        print(f'{r[0]:9s}{r[1]:7.0f} {r[2]:10.4f} {r[3]:10.1e} {r[4]:10.1e} {r[5]:12.3e} {r[6]:10.1e} {r[7]:10.1e} {r[8]:10.1e}')
