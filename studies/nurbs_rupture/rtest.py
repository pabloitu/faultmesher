import sys, time, numpy as np
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import rupture as ru
from faultmesher import Fault, FaultSystem
sy = FaultSystem(cl=300); sy.add(Fault('p', np.array([[0, 0], [20000, 0]]), 0, -10000, 90, curve_type='polyline'))
m = sy.build_surface_mesh()
h = np.array([10000, 0, -5000.])
for ring in (1, 2):
    t = ru.arrival(m, h, 1.0, ring=ring)
    dd = np.linalg.norm(m.xyz - m.xyz[np.argmin(np.linalg.norm(m.xyz - h, axis=1))], axis=1)
    k = dd > 3000
    ex = t[k] / dd[k] - 1
    print(f'planar, ring {ring}: graph/true distance excess mean {ex.mean()*100:.1f}%, max {ex.max()*100:.1f}%')

sy = FaultSystem.from_yaml('examples/yaml/two_faults.yaml')
for mode in ('conform', 'none'):
    m = sy.build_surface_mesh(intersections=mode)
    r = ru.kinematic(m, [2000, -300, -4000], vr=2800, tr=1.5, D=1.0, jump=0.0)
    names = list(np.unique(m.tags))
    tg = ru.node_tags(m)
    print(mode, {nm: np.round(np.nanmax(np.where(np.isfinite(r['t0']), r['t0'], np.nan)[tg == i]), 2) for i, nm in enumerate(names)})
    if mode == 'none':
        r = ru.kinematic(m, [2000, -300, -4000], vr=2800, tr=1.5, D=1.0, jump=1500.0, delay=0.5)
        print(' none+jump1500', {nm: np.round(np.max(r['t0'][tg == i]), 2) for i, nm in enumerate(names)})
m = sy.build_surface_mesh(intersections='conform')
x = m.xyz
D = np.exp(-((x[:, 0] - 6000) ** 2 / 4e7 + (x[:, 2] + 3500) ** 2 / 4e6))
r = ru.kinematic(m, [2000, -300, -4000], vr=2800, tr=1.0 + 1.0 * D, D=2 * D + 0.1, jump=1500.0, delay=0.5)
ts = ru.times(r, 120)
t0 = time.time(); p = ru.write_pvd(m, r, '/tmp/rup_out/rup.pvd', ts); print(f'pvd {len(ts)} steps {time.time()-t0:.1f}s')
t0 = time.time(); ru.animate(m, r, '/tmp/rup_out/rup.gif', ts, field='rate'); print(f'gif {time.time()-t0:.1f}s')
m.write('/tmp/rup_out/rup_static.vtu', point_data={k: v for k, v in r.items() if k != 'stf'})
print(m.n_points, 'nodes')
