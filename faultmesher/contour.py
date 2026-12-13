from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np

from faultmesher.fault import clean_polyline


@dataclass
class ContourFault:
    """A fault lofted through a stack of 3D curves.

    The curves can be depth contours (isocurves of a fault or slab), the
    top, intermediate and bottom edges of an OpenQuake complex fault, or
    cross-sections down dip. They are put in order across the stack and
    drawn in one direction before lofting, so a curve given backwards
    cannot twist the surface. OCC lofts them into one smooth B-spline
    surface (or a ruled one, flat between curves), which then meshes,
    conforms and sizes like a trace fault.

    Parameters
    ----------
    name : str
    contours : list of (n_i, 3) array_like, or path
        At least two curves, each with at least two points. A path is a
        text file with columns ``id x y z``; rows of one id form a curve.
    curve_type : {"spline", "polyline"}
        Interpolation along each curve.
    ruled : bool
        Flat between consecutive curves instead of smooth across them.
    """

    name: str
    contours: object
    curve_type: Literal["spline", "polyline"] = "spline"
    ruled: bool = False

    def __post_init__(self):
        if isinstance(self.contours, str):
            self.contours = read_contours(self.contours)
        if self.curve_type not in ("spline", "polyline"):
            raise ValueError(f"ContourFault {self.name!r}: curve_type must be 'spline' or 'polyline'")
        cs = [np.asarray(c, dtype=float) for c in self.contours]
        if len(cs) < 2:
            raise ValueError(f"ContourFault {self.name!r}: need at least 2 contours")
        for k, c in enumerate(cs):
            if c.ndim != 2 or c.shape[1] != 3:
                raise ValueError(f"ContourFault {self.name!r}: contour {k} must be (n, 3), got {c.shape}")
        cs = [clean_polyline(c, f"ContourFault {self.name!r} contour {k}") for k, c in enumerate(cs)]
        self.contours = orient(cs)

    @classmethod
    def from_trace(cls, name, trace, depths, dips, top_depth=None, n_levels=12, curve_type="spline"):
        """Listric or kinked fault: a trace swept down with dip varying with depth.

        Parameters
        ----------
        name : str
        trace : (n, 2) array_like
            Map trace at ``top_depth``; the fault dips to its right.
        depths : (k,) array_like
            Depths (negative, m) where ``dips`` apply, from shallow to deep;
            the last one is the bottom of the fault.
        dips : (k,) array_like
            Dip in degrees at each depth, linear in between.
        top_depth : float, optional
            Default ``depths[0]``.
        n_levels : int
            Contours generated between top and bottom.
        curve_type : {"spline", "polyline"}

        Returns
        -------
        ContourFault
        """
        tr = clean_polyline(trace, f"ContourFault {name!r}")
        dz, dp = np.asarray(depths, float), np.asarray(dips, float)
        if len(dz) != len(dp) or len(dz) < 1:
            raise ValueError(f"ContourFault {name!r}: depths and dips must have the same length")
        if np.any(np.diff(dz) >= 0):
            raise ValueError(f"ContourFault {name!r}: depths must decrease (shallow to deep, negative down)")
        if np.any((dp <= 0) | (dp > 90)):
            raise ValueError(f"ContourFault {name!r}: dips must be in (0, 90]")
        z0 = dz[0] if top_depth is None else float(top_depth)
        z = np.linspace(z0, dz[-1], max(n_levels, 2))
        fine = np.linspace(z0, dz[-1], 2000)
        cot = 1 / np.tan(np.radians(np.interp(-fine, -dz, dp)))
        off = np.r_[0, np.cumsum(0.5 * (cot[1:] + cot[:-1]) * np.abs(np.diff(fine)))]
        h = np.interp(-z, -fine, off)
        t = np.gradient(tr, axis=0)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        nrm = np.c_[t[:, 1], -t[:, 0]]
        cs = [np.c_[tr + hk * nrm, np.full(len(tr), zk)] for hk, zk in zip(h, z)]
        return cls(name, cs, curve_type=curve_type)

    @property
    def top_depth(self):
        return float(max(c[:, 2].max() for c in self.contours))

    def points(self, n=60):
        """Points along every contour, resampled to ``n`` each."""
        out = []
        for c in self.contours:
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
            q = np.linspace(0, s[-1], n)
            out.append(np.c_[[np.interp(q, s, c[:, i]) for i in range(3)]].T)
        return np.array(out)


def orient(cs):
    """Order curves across the stack and draw them all in one direction."""
    cen = np.array([c.mean(0) for c in cs])
    if len(cs) > 2:
        d = np.linalg.svd(cen - cen.mean(0))[2][0]
        cs = [cs[i] for i in np.argsort((cen - cen[0]) @ d)]
        if cs[0][:, 2].mean() < cs[-1][:, 2].mean():
            cs = cs[::-1]
    elif cs[0][:, 2].mean() < cs[1][:, 2].mean():
        cs = cs[::-1]
    out = [cs[0]]
    for c in cs[1:]:
        a, b = out[-1][[0, -1]], c[[0, -1]]
        if np.linalg.norm(a - b[::-1], axis=1).sum() < np.linalg.norm(a - b, axis=1).sum():
            c = c[::-1]
        out.append(c)
    return out


def read_contours(path):
    """Curves from a text file with columns id, x, y, z (comma or whitespace)."""
    with open(path) as fh:
        first = fh.readline()
    delim = "," if "," in first else None
    try:
        a = np.loadtxt(path, delimiter=delim, ndmin=2)
    except ValueError:
        a = np.loadtxt(path, delimiter=delim, skiprows=1, ndmin=2)
    ids, first_row = np.unique(a[:, 0], return_index=True)
    return [a[a[:, 0] == i, 1:4] for i in ids[np.argsort(first_row)]]
