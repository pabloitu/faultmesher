import os

import numpy as np
import pytest

import faultmesher
from faultmesher import GriddedFault, FaultSystem


TIFF = os.path.join(os.path.dirname(__file__), "..", "examples", "data", "depth.tif")


@pytest.fixture(autouse=True)
def silence():
    prev = faultmesher.verbose
    faultmesher.verbose = False
    yield
    faultmesher.verbose = prev


def has_tiff():
    return os.path.isfile(TIFF)


requires_tiff = pytest.mark.skipif(
    not has_tiff(), reason="example TIFF not present"
)


# construction and validation

def test_gridded_fault_basic():
    f = GriddedFault(name="slab", source="x.tif",
                     in_crs="EPSG:4326", out_crs="EPSG:32719")
    assert f.name == "slab"
    assert f.depth_units == "m"
    assert f.bbox is None


def test_gridded_fault_rejects_bad_depth_units():
    with pytest.raises(ValueError, match="depth_units"):
        GriddedFault(name="x", source="x.tif",
                     in_crs="EPSG:4326", out_crs="EPSG:32719",
                     depth_units="feet")


def test_gridded_fault_rejects_inverted_bbox():
    with pytest.raises(ValueError, match="bbox"):
        GriddedFault(name="x", source="x.tif",
                     in_crs="EPSG:4326", out_crs="EPSG:32719",
                     bbox=((1, 0), (-1, 1)))


# polygon helpers (no IO)

def test_resample_polygon_uniform_step():
    from faultmesher.gridded import resample_polygon
    # unit square
    square = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=float)
    out = resample_polygon(square, 1.0)
    # perimeter = 40, so we get ~40 segments of length ~1
    seg = np.linalg.norm(np.diff(np.vstack([out, out[:1]]), axis=0), axis=1)
    assert 0.9 < seg.mean() < 1.1
    assert len(out) >= 38


def test_smooth_polygon_zero_is_noop():
    from faultmesher.gridded import smooth_polygon
    xy = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    np.testing.assert_array_equal(smooth_polygon(xy, 0), xy)


def test_clip_polygon_to_bbox_shrinks():
    from faultmesher.gridded import clip_polygon_to_bbox
    poly = np.array([[-180, -90], [180, -90], [180, 90], [-180, 90]], float)
    out = clip_polygon_to_bbox(poly, (-1, 1), (-1, 1))
    assert out[:, 0].min() >= -1 - 1e-9
    assert out[:, 0].max() <= 1 + 1e-9
    assert out[:, 1].min() >= -1 - 1e-9
    assert out[:, 1].max() <= 1 + 1e-9


def test_project_round_trip_within_tolerance():
    from faultmesher.gridded import project, unproject
    lon = np.array([-75.0, -73.0])
    lat = np.array([-30.0, -28.0])
    x, y = project(lon, lat, "EPSG:4326", "EPSG:32719")
    lon2, lat2 = unproject(x, y, "EPSG:4326", "EPSG:32719")
    np.testing.assert_allclose(lon, lon2, atol=1e-9)
    np.testing.assert_allclose(lat, lat2, atol=1e-9)


# end-to-end with real raster

@requires_tiff
def test_mesh_gridded_minimal():
    sys_ = FaultSystem(cl=30000)
    sys_.add(GriddedFault(
        name="slab",
        source=TIFF,
        in_crs="EPSG:4326",
        out_crs="EPSG:32719",
        max_depth=-70000,
        depth_units="km",
        boundary_step=30000,
    ))
    surf = sys_.build_surface_mesh(intersections="none")
    assert surf.n_cells > 100
    assert surf.n_points > 50
    assert "slab" in surf.fault_names


@requires_tiff
def test_mesh_gridded_respects_bbox():
    sys_ = FaultSystem(cl=30000)
    full = sys_.add(GriddedFault(
        name="full", source=TIFF,
        in_crs="EPSG:4326", out_crs="EPSG:32719",
        max_depth=-70000, depth_units="km", boundary_step=30000,
    ))
    surf_full = sys_.build_surface_mesh(intersections="none")
    extent_full = np.ptp(surf_full.xyz[:, 0])

    sys2 = FaultSystem(cl=30000)
    sys2.add(GriddedFault(
        name="clip", source=TIFF,
        in_crs="EPSG:4326", out_crs="EPSG:32719",
        bbox=((-75, -70), (-35, -25)),
        max_depth=-70000, depth_units="km", boundary_step=30000,
    ))
    surf_clip = sys2.build_surface_mesh(intersections="none")
    assert surf_clip.n_cells > 0
    assert np.ptp(surf_clip.xyz[:, 0]) < extent_full


@requires_tiff
def test_mesh_gridded_z_lifted_to_meters():
    sys_ = FaultSystem(cl=30000)
    sys_.add(GriddedFault(
        name="slab", source=TIFF,
        in_crs="EPSG:4326", out_crs="EPSG:32719",
        max_depth=-70000, depth_units="km", boundary_step=30000,
    ))
    surf = sys_.build_surface_mesh(intersections="none")
    z = surf.xyz[:, 2]
    # depths read in km, converted to meters; max_depth=-70000 m
    assert z.min() >= -75000  # a little slack for smoothing
    assert z.max() <= 0
    # not all zero (depths actually got lifted)
    assert z.min() < -10000


@requires_tiff
def test_mixed_system_trace_and_gridded():
    from faultmesher import Fault
    sys_ = FaultSystem(cl=30000)
    sys_.add(Fault(
        name="strike_slip",
        trace=np.array([[200000, 6000000], [250000, 6050000]]),
        top_depth=0, bottom_depth=-15000,
        dip=85,
    ))
    sys_.add(GriddedFault(
        name="slab", source=TIFF,
        in_crs="EPSG:4326", out_crs="EPSG:32719",
        max_depth=-70000, depth_units="km", boundary_step=30000,
    ))
    surf = sys_.build_surface_mesh(intersections="none")
    assert set(surf.fault_names) == {"strike_slip", "slab"}
    # trace fault z should span [0, -15000]; gridded should go deeper
    z_trace = surf.xyz[np.unique(surf.ien[surf.tag_mask("strike_slip")].ravel()), 2]
    z_grid = surf.xyz[np.unique(surf.ien[surf.tag_mask("slab")].ravel()), 2]
    assert z_trace.min() >= -15001
    assert z_grid.min() < z_trace.min()


# YAML

@requires_tiff
def test_yaml_gridded_round_trip(tmp_path):
    cfg = tmp_path / "scene.yaml"
    cfg.write_text(
        f"cl: 30000\n"
        f"faults:\n"
        f"  - name: slab\n"
        f"    kind: gridded\n"
        f"    source: {TIFF}\n"
        f"    in_crs: EPSG:4326\n"
        f"    out_crs: EPSG:32719\n"
        f"    bbox: [[-79, -68], [-48, -18]]\n"
        f"    max_depth: -70000\n"
        f"    depth_units: km\n"
        f"    boundary_step: 30000\n"
        f"    boundary_smooth: 5\n"
        f"    depth_smooth_km: 5\n"
    )
    sys_ = FaultSystem.from_yaml(cfg)
    assert len(sys_.faults) == 1
    f = sys_.faults[0]
    assert f.name == "slab"
    assert f.bbox == ((-79, -68), (-48, -18))
    surf = sys_.build_surface_mesh(intersections="none")
    assert surf.n_cells > 100


def test_yaml_unknown_kind(tmp_path):
    cfg = tmp_path / "bad.yaml"
    cfg.write_text(
        "cl: 100\n"
        "faults:\n"
        "  - name: x\n"
        "    kind: blob\n"
    )
    with pytest.raises(ValueError, match="kind"):
        FaultSystem.from_yaml(cfg)


def test_yaml_gridded_missing_field(tmp_path):
    cfg = tmp_path / "bad.yaml"
    cfg.write_text(
        "cl: 100\n"
        "faults:\n"
        "  - name: slab\n"
        "    kind: gridded\n"
        "    source: x.tif\n"
        "    in_crs: EPSG:4326\n"
    )
    with pytest.raises(ValueError, match="out_crs"):
        FaultSystem.from_yaml(cfg)


def test_extend_to_surface_keeps_winding():
    if not os.path.isfile(TIFF):
        pytest.skip("example TIFF not present")
    s = FaultSystem(cl=20000)
    s.add(GriddedFault("slab", TIFF, "EPSG:4326", "EPSG:32719", bbox=((-76, -69), (-36, -30)), max_depth=-60000,
                       depth_units="km", extend_to_surface=True, trench_strike=10, trench_strike_tol=30))
    m = s.build_surface_mesh()
    assert m.xyz[:, 2].max() == 0
    assert m.check()["flipped"] == 0
    assert m.check_winding()["n_inconsistent"] == 0
