import os

import numpy as np
import pytest

import faultmesher
from faultmesher import Fault, FaultSystem, SurfaceMesh
from faultmesher.cli import main


@pytest.fixture(autouse=True)
def silence():
    prev = faultmesher.verbose
    faultmesher.verbose = False
    yield
    faultmesher.verbose = prev


def two_fault_mesh():
    sys_ = FaultSystem(cl=200)
    sys_.add(Fault(name="A", trace=np.array([[0, 0], [1000, 0]]),
                   top_depth=0, bottom_depth=-500, dip=90))
    sys_.add(Fault(name="B", trace=np.array([[0, 2000], [1000, 2000]]),
                   top_depth=0, bottom_depth=-500, dip=90))
    return sys_.build_surface_mesh(intersections="none")


# to_tectosaur

def test_to_tectosaur_shapes_and_dtypes():
    surf = two_fault_mesh()
    pts, tris, names, bounds = surf.to_tectosaur()
    assert pts.shape == (surf.n_points, 3)
    assert pts.dtype == np.float64
    assert tris.shape == (surf.n_cells, 3)
    assert tris.dtype == np.int64
    assert names.dtype == object
    assert set(names) == {"A", "B"}
    assert bounds.shape == (3,)
    assert bounds[0] == 0
    assert bounds[-1] == surf.n_cells


def test_to_tectosaur_pieces_contiguous():
    surf = two_fault_mesh()
    pts, tris, names, bounds = surf.to_tectosaur()
    # the rows for each name must occupy a single contiguous slice
    for i, name in enumerate(names):
        slice_ = tris[bounds[i]:bounds[i + 1]]
        n_a = surf.tag_mask(str(name)).sum()
        assert len(slice_) == n_a


def test_to_tectosaur_preserves_geometry():
    surf = two_fault_mesh()
    pts, tris, names, bounds = surf.to_tectosaur()
    # the reordered tris must reference the same vertex coordinates
    # (so triangle centroids reordered match centroids of the original)
    original_centroids = surf.centroids()
    reordered_centroids = pts[tris].mean(axis=1)
    # match centroids irrespective of row order
    o = original_centroids[np.lexsort(original_centroids.T)]
    r = reordered_centroids[np.lexsort(reordered_centroids.T)]
    np.testing.assert_allclose(o, r, atol=1e-9)


def test_to_tectosaur_order_override():
    surf = two_fault_mesh()
    pts, tris, names, bounds = surf.to_tectosaur(order=["B", "A"])
    assert list(names) == ["B", "A"]


def test_to_tectosaur_unknown_name_raises():
    surf = two_fault_mesh()
    with pytest.raises(KeyError):
        surf.to_tectosaur(order=["A", "missing"])


def test_to_tectosaur_without_tags_raises():
    surf = SurfaceMesh(
        xyz=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float),
        ien=np.array([[0, 1, 2]], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="tags"):
        surf.to_tectosaur()


# npz round-trip

def test_npz_round_trip(tmp_path):
    surf = two_fault_mesh()
    path = tmp_path / "scene.npz"
    surf.write(str(path))
    loaded = SurfaceMesh.read(str(path))
    assert loaded.n_cells == surf.n_cells
    assert loaded.n_points == surf.n_points
    assert set(loaded.fault_names) == set(surf.fault_names)
    # tags reconstructed correctly: counts match per name
    for name in surf.fault_names:
        assert loaded.tag_mask(name).sum() == surf.tag_mask(name).sum()


def test_npz_contents_match_to_tectosaur(tmp_path):
    surf = two_fault_mesh()
    path = tmp_path / "scene.npz"
    surf.write(str(path))
    pts, tris, names, bounds = surf.to_tectosaur()
    data = np.load(str(path), allow_pickle=True)
    np.testing.assert_array_equal(data["pts"], pts)
    np.testing.assert_array_equal(data["tris"], tris)
    np.testing.assert_array_equal(data["names"], names)
    np.testing.assert_array_equal(data["bounds"], bounds)


# CLI

def test_cli_npz_format(tmp_path):
    cfg = tmp_path / "scene.yaml"
    cfg.write_text(
        "cl: 300\n"
        "faults:\n"
        "  - name: A\n"
        "    trace: [[0, 0], [1000, 0]]\n"
        "    top_depth: 0\n"
        "    bottom_depth: -500\n"
    )
    rc = main(["run", str(cfg), "-f", "npz", "-q"])
    assert rc == 0
    out = tmp_path / "scene.npz"
    assert out.exists()
    data = np.load(str(out), allow_pickle=True)
    assert set(data.files) == {"pts", "tris", "names", "bounds"}


def test_cli_npz_via_filename(tmp_path):
    cfg = tmp_path / "scene.yaml"
    cfg.write_text(
        "cl: 300\n"
        "faults:\n"
        "  - name: A\n"
        "    trace: [[0, 0], [1000, 0]]\n"
        "    top_depth: 0\n"
        "    bottom_depth: -500\n"
    )
    out = tmp_path / "mine.npz"
    rc = main(["run", str(cfg), "-o", str(out), "-q"])
    assert rc == 0
    assert out.exists()
