import sys, time, numpy as np
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import spl
from faultmesher import Fault, FaultSystem, GriddedFault
from faultmesher import gridded as gr
from faultmesher.fault import FaultSystem as FS

def dist(s, xyz):
    u, v = s.closest(xyz)
    return np.linalg.norm(s.eval(u, v, d=0) - xyz, axis=1)

# trace faults
tr = np.array([[0, 0], [3000, 500], [6000, 0], [9000, 1000]], float)
for ct in ['polyline', 'spline']:
    f = Fault('f', tr, 0, -3000, 70, curve_type=ct)
    m = FaultSystem(cl=200, faults=[f]).build_surface_mesh() if False else None
    sy = FaultSystem(cl=200); sy.add(f); m = sy.build_surface_mesh()
    s = spl.from_fault(f)
    d = dist(s, m.xyz)
    print(f'trace {ct}: {m.n_points} nodes, node-to-Bspline max {d.max():.3g} m, median {np.median(d):.3g} m')

# gridded slab (example_3), (lon,lat) parametrization, x,y,z as splines on same knots
g = GriddedFault(name='slab', source='examples/data/depth.tif', in_crs='EPSG:4326', out_crs='EPSG:32718',
                 bbox=[[-79, -68], [-48, -37]], max_depth=-50000, depth_units='km', depth_smooth_km=3)
lons, lats, Z = gr.read_raster(g)
Zs = gr.smooth_depth_field(Z, lons, lats, 3)
ki = (lons >= -79) & (lons <= -68); kj = (lats >= -48) & (lats <= -37)
lo, la, Zc = lons[ki], lats[kj], Zs[np.ix_(kj, ki)]
from scipy.ndimage import distance_transform_edt
_, (ii, jj) = distance_transform_edt(~np.isfinite(Zc), return_indices=True)
Zf = Zc[ii, jj]
LO, LA = np.meshgrid(lo, la)
X, Y = gr.project(LO.ravel(), LA.ravel(), 'EPSG:4326', 'EPSG:32718')
X, Y = X.reshape(LO.shape), Y.reshape(LO.shape)
from scipy.interpolate import RectBivariateSpline as RB
t0 = time.time()
fs = [RB(la, lo, A, kx=3, ky=3, s=0) for A in (X, Y, Zf)]
tu, tv = fs[0].tck[:2]
P = np.stack([f_.get_coeffs().reshape(len(tu) - 4, len(tv) - 4) for f_ in fs], -1)
s = spl.Surf(tu, tv, 3, 3, P)
print(f'slab: grid {Zc.shape}, control net {P.shape[:2]} ({P.shape[0]*P.shape[1]} pts), built in {time.time()-t0:.2f}s, '
      f'valid fraction of param domain {np.isfinite(Zc).mean():.2f} -> needs trimming')
sy = FaultSystem(cl=12000); sy.add(GriddedFault(name='slab', source='examples/data/depth.tif', in_crs='EPSG:4326',
    out_crs='EPSG:32718', bbox=[[-79, -68], [-48, -37]], max_depth=-50000, depth_units='km', boundary_step=12000,
    boundary_smooth=1, depth_smooth_km=3))
m = sy.build_surface_mesh()
mlo, mla = gr.unproject(m.xyz[:, 0], m.xyz[:, 1], 'EPSG:4326', 'EPSG:32718')
S = s.eval(mla, mlo, d=0)
d = np.linalg.norm(S - m.xyz, axis=1)
print(f'slab mesh nodes ({m.n_points}) vs B-spline at same (lat,lon): max {d.max():.3g} m, median {np.median(d):.3g} m')
