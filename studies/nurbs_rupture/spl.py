import numpy as np
from scipy.interpolate import BSpline, make_interp_spline, RectBivariateSpline, LSQBivariateSpline


def basis(t, k, x, d=0):
    n = len(t) - k - 1
    x = np.clip(x, t[k], t[n] - 1e-12 * (t[n] - t[k]))
    return BSpline(t, np.eye(n), k)(x, nu=d)


def greville(t, k):
    n = len(t) - k - 1
    return np.array([t[i + 1:i + k + 1].mean() for i in range(n)])


class Surf:
    """Tensor-product B-spline or NURBS surface.

    Parameters
    ----------
    tu, tv : array
        Knot vectors.
    p, q : int
        Degrees in u and v.
    P : (nu, nv, 3) array
        Control net.
    w : (nu, nv) array, optional
        Weights. None gives a non-rational B-spline.
    """

    def __init__(self, tu, tv, p, q, P, w=None):
        self.tu, self.tv, self.p, self.q = np.asarray(tu, float), np.asarray(tv, float), p, q
        self.P = np.asarray(P, float)
        self.w = np.ones(self.P.shape[:2]) if w is None else np.asarray(w, float)

    @property
    def bounds(self):
        return (self.tu[self.p], self.tu[-self.p - 1]), (self.tv[self.q], self.tv[-self.q - 1])

    def eval(self, u, v, d=1):
        """Points and first derivatives at paired (u, v).

        Returns
        -------
        S, Su, Sv : (m, 3) arrays
        """
        u, v = np.atleast_1d(u), np.atleast_1d(v)
        Nu = [basis(self.tu, self.p, u, k) for k in range(d + 1)]
        Nv = [basis(self.tv, self.q, v, k) for k in range(d + 1)]
        Pw = self.P * self.w[..., None]

        def comb(a, b):
            A = np.einsum('mi,ijc,mj->mc', a, Pw, b)
            W = np.einsum('mi,ij,mj->m', a, self.w, b)
            return A, W

        A, W = comb(Nu[0], Nv[0])
        S = A / W[:, None]
        if d == 0:
            return S
        Au, Wu = comb(Nu[1], Nv[0])
        Av, Wv = comb(Nu[0], Nv[1])
        Su = (Au - Wu[:, None] * S) / W[:, None]
        Sv = (Av - Wv[:, None] * S) / W[:, None]
        return S, Su, Sv

    def closest(self, x, n0=30, it=30):
        """Closest (u, v) on the surface to each point in x (Gauss-Newton)."""
        (u0, u1), (v0, v1) = self.bounds
        gu, gv = np.meshgrid(np.linspace(u0, u1, n0), np.linspace(v0, v1, n0), indexing='ij')
        G = self.eval(gu.ravel(), gv.ravel(), d=0)
        x = np.atleast_2d(x)
        i = np.argmin(((x[:, None] - G[None]) ** 2).sum(-1), axis=1)
        u, v = gu.ravel()[i], gv.ravel()[i]
        for _ in range(it):
            S, Su, Sv = self.eval(u, v)
            r = S - x
            J = np.stack([Su, Sv], -1)
            du = np.linalg.solve(np.einsum('mci,mcj->mij', J, J), -np.einsum('mci,mc->mi', J, r)[..., None])[..., 0]
            u, v = np.clip(u + du[:, 0], u0, u1), np.clip(v + du[:, 1], v0, v1)
        return u, v

    def tess(self, nu, nv):
        (u0, u1), (v0, v1) = self.bounds
        uu, vv = np.meshgrid(np.linspace(u0, u1, nu + 1), np.linspace(v0, v1, nv + 1), indexing='ij')
        xyz = self.eval(uu.ravel(), vv.ravel(), d=0)
        k = np.arange((nu + 1) * (nv + 1)).reshape(nu + 1, nv + 1)
        a, b, c, e = k[:-1, :-1].ravel(), k[1:, :-1].ravel(), k[1:, 1:].ravel(), k[:-1, 1:].ravel()
        ien = np.r_[np.c_[a, b, c], np.c_[a, c, e]]
        return xyz, ien, np.c_[uu.ravel(), vv.ravel()]


# constructors
def from_fault(f, k=3):
    """Exact surface of a faultmesher trace Fault: degree (k, 1) ruled B-spline."""
    tr = f.resampled_trace()
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(tr, axis=0), axis=1))]
    s /= s[-1]
    k = 1 if f.curve_type != 'spline' else min(k, len(tr) - 1)
    c = make_interp_spline(s, tr, k=k)
    off = f.bottom_offset()
    top = np.c_[c.c, np.full(len(c.c), f.top_depth)]
    bot = np.c_[c.c + off, np.full(len(c.c), f.bottom_depth)]
    return Surf(c.t, [0, 0, 1, 1], k, 1, np.stack([top, bot], 1))


def from_graph(x, y, z, k=3, s=0, frame=None):
    """B-spline of a gridded graph w(x, y); control points at Greville abscissae.

    frame=(c, R) maps local (x, y, w) back to global xyz (affine invariance).
    """
    f = RectBivariateSpline(x, y, z, kx=k, ky=k, s=s)
    tu, tv = f.tck[0], f.tck[1]
    gu, gv = greville(tu, k), greville(tv, k)
    C = f.get_coeffs().reshape(len(gu), len(gv))
    P = np.stack(np.broadcast_arrays(gu[:, None], gv[None], C), -1)
    if frame is not None:
        P = frame[0] + P @ frame[1]
    return Surf(tu, tv, k, k, P)


def from_cloud(pts, frame, nk=8, k=3):
    """Least-squares B-spline through a scattered cloud in a plane frame (c, R)."""
    q = (pts - frame[0]) @ frame[1].T
    lo, hi = q[:, :2].min(0), q[:, :2].max(0)
    tx = np.linspace(lo[0], hi[0], nk + 2)[1:-1]
    ty = np.linspace(lo[1], hi[1], nk + 2)[1:-1]
    f = LSQBivariateSpline(q[:, 0], q[:, 1], q[:, 2], tx, ty, kx=k, ky=k,
                           bbox=[lo[0], hi[0], lo[1], hi[1]])
    tu, tv = f.tck[0], f.tck[1]
    gu, gv = greville(tu, k), greville(tv, k)
    C = f.get_coeffs().reshape(len(gu), len(gv))
    P = frame[0] + np.stack(np.broadcast_arrays(gu[:, None], gv[None], C), -1) @ frame[1]
    return Surf(tu, tv, k, k, P), f


def cylinder(R, phi, H):
    """Exact NURBS patch of a vertical cylinder sector (needs weights)."""
    a = phi / 2
    ring = np.array([[R * np.cos(-a), R * np.sin(-a)], [R / np.cos(a), 0], [R * np.cos(a), R * np.sin(a)]])
    P = np.stack([np.c_[ring, np.zeros(3)], np.c_[ring, np.full(3, -H)]], 1)
    w = np.array([[1, 1], [np.cos(a)] * 2, [1, 1]])
    return Surf([0, 0, 0, 1, 1, 1], [0, 0, 1, 1], 2, 1, P, w)
