import numpy as np, warnings, faultmesher, traceback, tempfile, os
from faultmesher import Fault, FaultSystem, GriddedFault, PointCloudFault
faultmesher.verbose = False
warnings.simplefilter("ignore")
def tryit(lab, fn):
    try:
        r = fn(); print('OK  ', lab, '->', r)
    except Exception as e:
        print('FAIL', lab, '->', type(e).__name__, str(e)[:150])
def mesh(*fs, cl=1000, **kw):
    s = FaultSystem(cl=cl)
    for f in fs: s.add(f)
    m = s.build_surface_mesh(**kw)
    a = m.areas()
    return f'{m.n_cells} tris, min area {a.min():.3g}, min angle {m.angles().min():.1f}'
tryit('duplicate consecutive points', lambda: mesh(Fault('a', np.array([[0,0],[5000,0],[5000,0],[10000,2000]]), 0, -5000, 60, curve_type='polyline')))
tryit('duplicate points spline', lambda: mesh(Fault('a', np.array([[0,0],[5000,0],[5000,0],[10000,2000]]), 0, -5000, 60)))
tryit('trace shorter than cl', lambda: mesh(Fault('a', np.array([[0,0],[200,0]]), 0, -5000, 60), cl=1000))
tryit('self-intersecting trace', lambda: mesh(Fault('a', np.array([[0,0],[10000,0],[5000,3000],[5000,-3000]]), 0, -5000, 90, curve_type='polyline')))
tryit('hairpin trace dipping', lambda: mesh(Fault('a', np.array([[0,0],[10000,0],[0,500]]), 0, -5000, 45, curve_type='polyline')))
tryit('dip 1 deg', lambda: mesh(Fault('a', np.array([[0,0],[10000,0]]), 0, -5000, 1)))
tryit('lon/lat trace by mistake', lambda: mesh(Fault('a', np.array([[-71.0,-33.0],[-70.5,-32.0]]), 0, -15000, 60)))
tryit('NaN in trace', lambda: mesh(Fault('a', np.array([[0,0],[np.nan,0],[10000,0]]), 0, -5000, 60)))
tryit('coincident identical faults conform', lambda: mesh(Fault('a', np.array([[0,0],[10000,0]]), 0, -5000, 90, curve_type='polyline'), Fault('b', np.array([[0,0],[10000,0]]), 0, -5000, 90, curve_type='polyline'), intersections='conform'))
tryit('pointcloud 4 coplanar pts', lambda: mesh(PointCloudFault('p', np.array([[0,0,0],[1000,0,0],[0,0,-1000],[1000,0,-1000.]]), frame='plane')))
tryit('pointcloud collinear', lambda: mesh(PointCloudFault('p', np.c_[np.linspace(0,1e4,50), np.zeros(50), np.zeros(50)])))
def yml():
    d = tempfile.mkdtemp(); p = os.path.join(d, 'c.yaml')
    s = FaultSystem(cl=1000); s.add(Fault('a', np.array([[0,0],[1e4,0]]), 0, -5e3, 60))
    s.add(PointCloudFault('p', np.random.default_rng(0).normal(size=(100,3))*1000))
    s.to_yaml(p); return open(p).read()[:200]
tryit('to_yaml with pointcloud', yml)
tryit('yaml relative raster path from other cwd', lambda: FaultSystem.from_yaml('examples/yaml/slab.yaml').build_surface_mesh())
