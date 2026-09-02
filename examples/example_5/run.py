"""Load a SURF xyz fit and mesh it with faultmesher.

Expects ``surf_fit.xyz`` produced by ``surf_fit.py``. Writes a .vtu
viewable in ParaView and a tectosaur-compatible .npz.
"""
from faultmesher import FaultSystem, PointCloudFault


sys_ = FaultSystem(cl=200)
sys_.add(PointCloudFault(
    name="fault",
    points="surf_fit.xyz",
    boundary_smooth=4,
))

mesh = sys_.build_surface_mesh(intersections="none")
mesh.write("surf_fault.vtu")
mesh.write("surf_fault.npz")

print(f"{mesh.n_cells} triangles, {mesh.n_points} nodes")
print(f"  x: {mesh.xyz[:, 0].min():.0f} .. {mesh.xyz[:, 0].max():.0f}")
print(f"  y: {mesh.xyz[:, 1].min():.0f} .. {mesh.xyz[:, 1].max():.0f}")
print(f"  z: {mesh.xyz[:, 2].min():.0f} .. {mesh.xyz[:, 2].max():.0f}")