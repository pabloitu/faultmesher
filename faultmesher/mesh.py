import os
import warnings
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

import faultmesher


class SurfaceMesh:
    """Triangle surface mesh with optional per-cell fault tags."""

    def __init__(self, xyz=None, ien=None, tags=None):
        self.xyz = xyz
        self.ien = ien
        self.tags = tags

    @property
    def n_cells(self):
        return self.ien.shape[0]

    @property
    def n_points(self):
        return self.xyz.shape[0]

    def centroids(self):
        return self.xyz[self.ien].mean(axis=1)

    def areas(self):
        p0 = self.xyz[self.ien[:, 0]]
        p1 = self.xyz[self.ien[:, 1]]
        p2 = self.xyz[self.ien[:, 2]]
        return 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)

    def normals(self):
        """Unit normal of each triangle by right-hand rule on ien."""
        p0 = self.xyz[self.ien[:, 0]]
        p1 = self.xyz[self.ien[:, 1]]
        p2 = self.xyz[self.ien[:, 2]]
        n = np.cross(p1 - p0, p2 - p0)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        return n

    def edge_lengths(self):
        """Edge lengths of every triangle, shape (n_cells, 3)."""
        a = self.xyz[self.ien[:, 0]]
        b = self.xyz[self.ien[:, 1]]
        c = self.xyz[self.ien[:, 2]]
        return np.column_stack([
            np.linalg.norm(b - a, axis=1),
            np.linalg.norm(c - b, axis=1),
            np.linalg.norm(a - c, axis=1),
        ])

    # tag selection

    def tag_mask(self, fault):
        """Boolean mask of triangles belonging to a fault.

        Accepts a Fault instance (uses its name) or a string tag.
        """
        if self.tags is None:
            raise ValueError("this SurfaceMesh has no tags")
        name = fault.name if hasattr(fault, "name") else str(fault)
        mask = self.tags == name
        if not mask.any():
            known = np.unique(self.tags).tolist()
            raise KeyError(f"no triangles tagged {name!r}; known tags: {known}")
        return mask

    @property
    def fault_names(self):
        if self.tags is None:
            return []
        return np.unique(self.tags).tolist()

    # quality

    def angles(self):
        """Interior angles of each triangle in degrees, shape (n_cells, 3)."""
        p = self.xyz[self.ien]
        out = np.empty((self.n_cells, 3))
        for k in range(3):
            a, b = p[:, (k + 1) % 3] - p[:, k], p[:, (k + 2) % 3] - p[:, k]
            c = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
            out[:, k] = np.degrees(np.arccos(np.clip(c, -1, 1)))
        return out

    def aspect(self):
        """Longest edge over the height on it, scaled so an equilateral triangle is 1."""
        e = self.edge_lengths().max(1)
        return e ** 2 / (2 * self.areas()) * np.sqrt(3) / 2

    def gaps(self):
        """Distance from each triangle to the nearest triangle of another fault, over its own size.

        Triangles of different faults that share a node (conformed or
        welded junctions) count as touching and are skipped: BEM codes
        treat those as adjacent pairs. Distances are centroid-to-centroid,
        so values below ~1 mean the other fault is within about one
        element. inf where there is no other fault.
        """
        from scipy.spatial import cKDTree
        out = np.full(self.n_cells, np.inf)
        if self.tags is None:
            return out
        c, h = self.centroids(), np.sqrt(2 * self.areas())
        names = np.unique(self.tags)
        for nm in names:
            me, ot = self.tags == nm, self.tags != nm
            if not ot.any():
                continue
            tree = cKDTree(c[ot])
            shared = np.zeros(self.n_points, bool)
            shared[self.ien[ot].ravel()] = True
            free = me & ~shared[self.ien].any(1)
            d, _ = tree.query(c[free])
            out[free] = d / h[free]
        return out

    def quality(self):
        """Per-fault element quality, the quantities that drive near-singular quadrature cost.

        Returns
        -------
        dict
            fault name -> n, min_angle (deg), small (fraction of triangles
            with an angle < 20 deg), aspect_max, aspect_p95, grading (max
            size ratio between edge neighbours), gap_min (``gaps``).
        """
        ang, asp, gap = self.angles().min(1), self.aspect(), self.gaps()
        h = np.sqrt(2 * self.areas())
        e = np.r_[self.ien[:, [0, 1]], self.ien[:, [1, 2]], self.ien[:, [2, 0]]]
        e = np.sort(e, axis=1)
        cell = np.tile(np.arange(self.n_cells), 3)
        o = np.lexsort(e.T[::-1])
        e, cell = e[o], cell[o]
        same = (e[1:] == e[:-1]).all(1)
        a, b = cell[:-1][same], cell[1:][same]
        r = np.maximum(h[a] / h[b], h[b] / h[a])
        grade = np.ones(self.n_cells)
        np.maximum.at(grade, a, r)
        np.maximum.at(grade, b, r)
        tags = self.tags if self.tags is not None else np.full(self.n_cells, "")
        out = {}
        for nm in np.unique(tags):
            m = tags == nm
            out[str(nm)] = {'n': int(m.sum()), 'min_angle': float(ang[m].min()),
                            'small': float((ang[m] < 20).mean()), 'aspect_max': float(asp[m].max()),
                            'aspect_p95': float(np.percentile(asp[m], 95)), 'grading': float(grade[m].max()),
                            'gap_min': float(gap[m].min())}
        return out

    def crossings(self, same_fault=True, other_faults=True):
        """Pairs of triangles that pierce each other without sharing a node.

        Parameters
        ----------
        same_fault, other_faults : bool
            Which pairs to test: within one fault (self-intersections) and
            between faults (crossings that were not conformed).

        Returns
        -------
        (k, 2) int array of triangle indices.
        """
        p = self.xyz[self.ien]
        c = p.mean(1)
        r = np.linalg.norm(p - c[:, None], axis=2).max(1)
        tree = cKDTree(c)
        pr = tree.query_pairs(2 * r.max(), output_type="ndarray")
        if len(pr) == 0:
            return np.empty((0, 2), int)
        i, j = pr[:, 0], pr[:, 1]
        k = np.linalg.norm(c[i] - c[j], axis=1) <= r[i] + r[j]
        i, j = i[k], j[k]
        share = (self.ien[i][:, :, None] == self.ien[j][:, None, :]).any((1, 2))
        i, j = i[~share], j[~share]
        if self.tags is not None:
            same = self.tags[i] == self.tags[j]
            k = (same & same_fault) | (~same & other_faults)
            i, j = i[k], j[k]
        hit = np.zeros(len(i), bool)
        for a, b in ((i, j), (j, i)):
            for e in range(3):
                hit |= _seg_tri(p[a, e], p[a, (e + 1) % 3], p[b])
        return np.c_[i[hit], j[hit]]

    def check(self, conformed=False):
        """Defects of a finished mesh.

        Parameters
        ----------
        conformed : bool
            Count crossings between faults as defects (they should share
            nodes after ``intersections="conform"``).

        Returns
        -------
        dict
            degenerate, orphan_nodes, nonmanifold_edges (within one fault),
            flipped (triangles against their fault's orientation),
            self_crossings, fault_crossings: counts.
        """
        a = self.areas()
        h2 = np.median(self.edge_lengths().max(1)) ** 2
        used = np.zeros(self.n_points, bool)
        used[self.ien.ravel()] = True
        tags = self.tags if self.tags is not None else np.zeros(self.n_cells)
        tid = np.unique(tags, return_inverse=True)[1]
        e = np.r_[self.ien[:, [0, 1]], self.ien[:, [1, 2]], self.ien[:, [2, 0]]]
        t3 = np.tile(tid, 3)
        key = np.c_[np.sort(e, axis=1), t3]
        _, cnt = np.unique(key, axis=0, return_counts=True)
        dkey, dcnt = np.unique(np.c_[e, t3], axis=0, return_counts=True)
        cr = self.crossings(other_faults=conformed)
        same = (tags[cr[:, 0]] == tags[cr[:, 1]]) if len(cr) else np.zeros(0, bool)
        return {"degenerate": int((a <= 1e-8 * h2).sum()), "orphan_nodes": int((~used).sum()),
                "nonmanifold_edges": int((cnt > 2).sum()), "flipped": int((dcnt > 1).sum()),
                "self_crossings": int(same.sum()), "fault_crossings": int((~same).sum())}

    # winding

    def fix_winding(self, reference=(1, 1, 1), dry_run=False):
        """Make winding consistent and orient each component outward.

        Triangles are first re-stitched so that each connected component
        has internally consistent winding. Then each component's average
        normal is checked against `reference`; components whose normals
        point into the opposite half-space are flipped wholesale.

        With dry_run=True, the mesh is not modified and the method
        returns the same report as a real call would have produced.

        Returns
        -------
        dict
            n_components, n_inconsistent, n_flipped, ambiguous, components.
        """
        comp, needs_flip_stitch = self._winding_components()
        n_components = comp.max() + 1 if len(comp) else 0

        ien = self.ien if not dry_run else self.ien.copy()
        if needs_flip_stitch.any():
            ien[needs_flip_stitch] = ien[needs_flip_stitch][:, [0, 2, 1]]

        # per-component average normal score against reference
        ref = np.asarray(reference, dtype=float)
        ref = ref / np.linalg.norm(ref)
        # recompute normals from the (possibly stitched) ien
        p0 = self.xyz[ien[:, 0]]
        p1 = self.xyz[ien[:, 1]]
        p2 = self.xyz[ien[:, 2]]
        nrm = np.cross(p1 - p0, p2 - p0)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)

        components = []
        n_flipped = 0
        ambiguous = []
        for cid in range(n_components):
            mask = comp == cid
            avg = nrm[mask].mean(axis=0)
            avg /= max(np.linalg.norm(avg), 1e-12)
            score = float(avg @ ref)
            if abs(score) < 0.1:
                ambiguous.append(cid)
            if score < 0:
                ien[mask] = ien[mask][:, [0, 2, 1]]
                n_flipped += int(mask.sum())
            components.append({
                "id": cid,
                "n_tri": int(mask.sum()),
                "outward_score": score,
            })

        if not dry_run:
            self.ien = ien

        if faultmesher.verbose:
            verb = "would do" if dry_run else "did"
            print(f"fix_winding ({verb}): {int(needs_flip_stitch.sum())} "
                  f"stitching flips, {n_flipped} orientation flips "
                  f"across {n_components} component(s)")
        if ambiguous:
            warnings.warn(
                f"fix_winding: components {ambiguous} have average normal "
                f"nearly perpendicular to the reference direction; "
                f"orientation may be wrong.",
                RuntimeWarning, stacklevel=2,
            )

        return {
            "n_components": n_components,
            "n_inconsistent": int(needs_flip_stitch.sum()),
            "n_flipped": n_flipped,
            "ambiguous": ambiguous,
            "components": components,
        }

    def check_winding(self, reference=(1, 1, 1)):
        """Report winding diagnostics without modifying the mesh."""
        return self.fix_winding(reference=reference, dry_run=True)

    def _winding_components(self):
        edges = defaultdict(list)
        for ti, (a, b, c) in enumerate(self.ien):
            for u, v in ((a, b), (b, c), (c, a)):
                edges[(min(u, v), max(u, v))].append((ti, (u, v)))

        n = self.n_cells
        comp = -np.ones(n, dtype=np.int64)
        flip = np.zeros(n, dtype=bool)
        cid = 0
        for seed in range(n):
            if comp[seed] != -1:
                continue
            comp[seed] = cid
            stack = [seed]
            while stack:
                ti = stack.pop()
                a, b, c = self.ien[ti]
                fi = flip[ti]
                for u, v in ((a, b), (b, c), (c, a)):
                    key = (min(u, v), max(u, v))
                    for tj, (uj, vj) in edges[key]:
                        if tj == ti or comp[tj] != -1:
                            continue
                        comp[tj] = cid
                        flip[tj] = (not fi) if (uj, vj) == (u, v) else fi
                        stack.append(tj)
            cid += 1
        return comp, flip

    def merge_meshes(self, tolerance=None):
        """Weld vertices closer than `tolerance` and rewrite connectivity.

        Useful after meshing two faults that share a trace endpoint: each
        fault produces its own vertex at the shared point, and this welds
        them. Triangles that collapse are dropped. Defaults to 1% of the
        shortest edge in the mesh.
        """
        if tolerance is None:
            tolerance = 0.01 * self.edge_lengths().min()

        n_before = len(self.xyz)
        pairs = cKDTree(self.xyz).query_pairs(tolerance, output_type="ndarray")
        if len(pairs) == 0:
            faultmesher.log(f"merge_meshes: no pairs within {tolerance:.3g}")
            return

        rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
        cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
        graph = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)),
                           shape=(n_before, n_before))
        _, labels = connected_components(graph, directed=False)
        _, keep = np.unique(labels, return_index=True)

        self.xyz = self.xyz[keep]
        self.ien = labels[self.ien]
        i = self.ien
        ok = (i[:, 0] != i[:, 1]) & (i[:, 1] != i[:, 2]) & (i[:, 2] != i[:, 0])
        if not ok.all():
            self.ien = self.ien[ok]
            if self.tags is not None:
                self.tags = self.tags[ok]
        faultmesher.log(
            f"merge_meshes: {n_before} -> {len(self.xyz)} vertices "
            f"({n_before - len(self.xyz)} welded, tol={tolerance:.3g})"
        )

    # file I/O

    def to_pyvista(self, cell_data=None, point_data=None):
        """Build a pyvista UnstructuredGrid from this mesh.

        Tags, if present, attach as cell_data["tag"].
        """
        import pyvista as pv
        n = self.n_cells
        cells = np.hstack((3 * np.ones((n, 1), int), self.ien)).ravel()
        grid = pv.UnstructuredGrid(cells, [pv.CellType.TRIANGLE] * n, self.xyz)
        if self.tags is not None:
            grid.cell_data["tag"] = np.asarray(self.tags, dtype=str)
        for k, v in (cell_data or {}).items():
            grid.cell_data[k] = v
        for k, v in (point_data or {}).items():
            grid.point_data[k] = v
        return grid

    def to_tectosaur(self, order=None):
        """Return mesh data in the layout tectosaur expects.

        Tectosaur's CombinedMesh stores triangles ordered by named piece:
        rows with the same name occupy a contiguous slice. This method
        reorders ``ien`` accordingly and returns the four arrays needed
        to construct a CombinedMesh::

            from tectosaur import CombinedMesh
            pts, tris, names, bounds = surf.to_tectosaur()
            m = CombinedMesh(list(names), pts, tris, bounds)

        Parameters
        ----------
        order : sequence of str, optional
            Names in the order they should appear. Defaults to the order
            of first appearance in ``tags``.

        Returns
        -------
        pts : (n_points, 3) float64
        tris : (n_cells, 3) int64
        names : (n_pieces,) object array of strings
        bounds : (n_pieces + 1,) int64
        """
        if self.tags is None:
            raise ValueError("this SurfaceMesh has no tags; can't split into "
                             "named pieces for tectosaur")
        if order is None:
            order = []
            for t in self.tags:
                if t not in order:
                    order.append(t)
        order = list(order)

        ien_parts, sizes = [], []
        for name in order:
            mask = self.tags == name
            if not mask.any():
                raise KeyError(f"no triangles tagged {name!r}")
            ien_parts.append(self.ien[mask])
            sizes.append(int(mask.sum()))

        tris = np.vstack(ien_parts).astype(np.int64)
        bounds = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        return (
            np.ascontiguousarray(self.xyz, dtype=np.float64),
            tris,
            np.array(order, dtype=object),
            bounds,
        )

    def write(self, path, cell_data=None, point_data=None):
        """Write the mesh to disk.

        Dispatch by extension:
        - ``.vtu``  -> pyvista (carries tags and any extra data)
        - ``.msh``, ``.vtk``, ``.stl``  -> meshio (geometry only)
        - ``.npz``  -> the tectosaur-compatible (pts, tris, names, bounds)
        """
        ext = os.path.splitext(path)[1].lower()
        if ext == ".vtu":
            self.to_pyvista(cell_data, point_data).save(path, binary=True)
        elif ext == ".npz":
            pts, tris, names, bounds = self.to_tectosaur()
            np.savez(path, pts=pts, tris=tris, names=names, bounds=bounds)
        else:
            import meshio
            fmt = {".msh": "gmsh", ".vtk": "vtk", ".stl": "stl"}.get(ext)
            if fmt is None:
                raise ValueError(f"unsupported extension {ext}")
            meshio.write(path, meshio.Mesh(self.xyz, {"triangle": self.ien}),
                         file_format=fmt)
        faultmesher.log(f"wrote {path}")

    @classmethod
    def read(cls, path):
        """Load a triangle mesh from disk.

        Dispatch by extension:
        - ``.vtu`` -> pyvista (preserves tags)
        - ``.npz`` -> tectosaur-compatible (pts, tris, names, bounds);
                     tags are reconstructed from names + bounds
        - other  -> meshio
        """
        ext = os.path.splitext(path)[1].lower()
        if ext == ".vtu":
            import pyvista as pv
            g = pv.read(path)
            cells = np.asarray(g.cells).reshape(-1, 4)
            if not np.all(cells[:, 0] == 3):
                raise ValueError(f"{path} contains non-triangle cells")
            tags = (np.asarray(g.cell_data["tag"], dtype=object)
                    if "tag" in g.cell_data else None)
            return cls(xyz=np.asarray(g.points), ien=cells[:, 1:], tags=tags)
        if ext == ".npz":
            data = np.load(path, allow_pickle=True)
            names = data["names"]
            bounds = data["bounds"]
            tags = np.empty(int(bounds[-1]), dtype=object)
            for i, name in enumerate(names):
                tags[bounds[i]:bounds[i + 1]] = str(name)
            return cls(xyz=data["pts"], ien=data["tris"], tags=tags)
        import meshio
        m = meshio.read(path)
        return cls(xyz=m.points, ien=m.cells_dict["triangle"])


def _seg_tri(p0, p1, v, tol=1e-9):
    """Segments p0-p1 crossing the interiors of triangles v (Moller-Trumbore), vectorized."""
    d = p1 - p0
    e1, e2 = v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]
    h = np.cross(d, e2)
    a = np.einsum("ij,ij->i", e1, h)
    sc = np.linalg.norm(d, axis=1) * np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1)
    ok = np.abs(a) > 1e-9 * sc
    f = np.where(ok, 1 / np.where(ok, a, 1), 0)
    s = p0 - v[:, 0]
    u = f * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, e1)
    w = f * np.einsum("ij,ij->i", d, q)
    t = f * np.einsum("ij,ij->i", e2, q)
    return ok & (t > 1e-6) & (t < 1 - 1e-6) & (u > tol) & (w > tol) & (u + w < 1 - tol)
