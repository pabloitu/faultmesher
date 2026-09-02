from faultmesher import FaultSystem, GriddedFault


sys_ = FaultSystem(cl=5000)
sys_.add(GriddedFault(
    name="slab",
    source="depth.tif",
    in_crs="EPSG:4326",
    out_crs="EPSG:32719",
    bbox=((-79, -68), (-48, -18)),
    max_depth=-70000,
    depth_units="km",
    boundary_step=30000,
    boundary_smooth=0.0,
    depth_smooth_km=0.0,
))

surf = sys_.build_surface_mesh()
surf.write("slab_chile.vtu")

print(f"{surf.n_cells} triangles, {surf.n_points} nodes")
print(f"  x: {surf.xyz[:, 0].min():.0f} .. {surf.xyz[:, 0].max():.0f}")
print(f"  y: {surf.xyz[:, 1].min():.0f} .. {surf.xyz[:, 1].max():.0f}")
print(f"  z: {surf.xyz[:, 2].min():.0f} .. {surf.xyz[:, 2].max():.0f}")