import numpy as np, gmsh, time, os, faultmesher
from faultmesher import FaultSystem, Fault, PointCloudFault, spline
faultmesher.verbose = False
def add_surf(occ, s):
    nu, nv = s.shape
    pts = [occ.addPoint(*s.P[i, j]) for j in range(nv) for i in range(nu)]
    ku, mu = np.unique(s.tu, return_counts=True)
    kv, mv = np.unique(s.tv, return_counts=True)
    w = [] if s.w is None else [s.w[i, j] for j in range(nv) for i in range(nu)]
    wires = []
    if s.trim is not None:
        tp = [occ.addPoint(u, v, 0) for u, v in s.trim]
        lines = [occ.addLine(tp[k], tp[(k + 1) % len(tp)]) for k in range(len(tp))]
        wires = [occ.addWire(lines)]
    return occ.addBSplineSurface(pts, nu, degreeU=s.p, degreeV=s.q, weights=w, knotsU=list(ku), knotsV=list(kv),
                                 multiplicitiesU=list(mu), multiplicitiesV=list(mv), wireTags=wires, wire3D=False)
os.chdir('examples/yaml')
g = FaultSystem.from_yaml('slab.yaml').faults[0]
s = spline.fit(g, n_ctrl=20)
os.chdir('../..')
rng = np.random.default_rng(0)
u_, v_ = rng.uniform(0, 20000, 800), rng.uniform(0, 12000, 800)
pc = PointCloudFault('pc', np.c_[u_, 1000 * np.sin(u_ / 20000 * np.pi), -v_], frame='plane')
s2 = spline.fit(pc, n_ctrl=8)
for nm, sf, cl in (('slab', s, 12000), ('cloud', s2, 500)):
    gmsh.initialize(); gmsh.option.setNumber('General.Terminal', 0)
    t = time.time()
    tag = add_surf(gmsh.model.occ, sf)
    gmsh.model.occ.synchronize()
    gmsh.option.setNumber('Mesh.MeshSizeMax', cl); gmsh.option.setNumber('Mesh.MeshSizeMin', cl / 3)
    gmsh.model.mesh.generate(2)
    _, xyz, _ = gmsh.model.mesh.getNodes(); xyz = xyz.reshape(-1, 3)
    _, _, nt = gmsh.model.mesh.getElements(2)
    area = gmsh.model.occ.getMass(2, tag)
    gmsh.finalize()
    d = sf.distance(xyz)
    print(f'{nm}: {len(nt[0])//3} tris in {time.time()-t:.1f}s, node-to-spline max {d.max():.2e} m, area {area/1e6:.0f} km2, fit rms {sf.err["rms"]:.0f} m')
for nm, sf in (('slab', s), ('cloud', s2)):
    gmsh.initialize(); gmsh.option.setNumber('General.Terminal', 0)
    sf0 = spline.Surf(sf.tu, sf.tv, sf.p, sf.q, sf.P, sf.w, None, sf.name)
    tag = add_surf(gmsh.model.occ, sf0); gmsh.model.occ.synchronize()
    uv = np.random.default_rng(2).uniform(0, 1, (50, 2))
    b = gmsh.model.getParametrizationBounds(2, tag)
    g = np.array(gmsh.model.getValue(2, tag, uv.ravel())).reshape(-1, 3)
    print(nm, 'param bounds', b, 'max |occ - mine|', np.abs(g - sf.eval(uv[:, 0], uv[:, 1])).max())
    gmsh.finalize()
for nm, sf, cl in (('slab', s, 12000), ('cloud', s2, 500)):
    gmsh.initialize(); gmsh.option.setNumber('General.Terminal', 0)
    tag = add_surf(gmsh.model.occ, sf); gmsh.model.occ.synchronize()
    gmsh.option.setNumber('Mesh.MeshSizeMax', cl); gmsh.option.setNumber('Mesh.MeshSizeMin', cl / 3)
    gmsh.model.mesh.generate(2)
    _, xyz, uv = gmsh.model.mesh.getNodes(2, tag, includeBoundary=False, returnParametricCoord=True)
    xyz, uv = xyz.reshape(-1, 3), uv.reshape(-1, 2)
    e = np.linalg.norm(sf.eval(uv[:, 0], uv[:, 1]) - xyz, axis=1)
    u2, v2 = sf.closest(xyz)
    bad = np.linalg.norm(sf.eval(u2, v2) - xyz, axis=1)
    print(nm, 'nodes vs eval at gmsh uv', e.max(), '| my closest fails on', (bad > 1).sum(), 'of', len(xyz))
    gmsh.finalize()
print('--- nodes used by triangles')
for nm, sf, cl in (('slab', s, 12000), ('cloud', s2, 500)):
    gmsh.initialize(); gmsh.option.setNumber('General.Terminal', 0)
    tag = add_surf(gmsh.model.occ, sf); gmsh.model.occ.synchronize()
    print(nm, 'entities', [len(gmsh.model.getEntities(d)) for d in range(3)])
    gmsh.option.setNumber('Mesh.MeshSizeMax', cl); gmsh.option.setNumber('Mesh.MeshSizeMin', cl / 3)
    gmsh.model.mesh.generate(2)
    tags, xyz, _ = gmsh.model.mesh.getNodes(); xyz = xyz.reshape(-1, 3)
    _, _, nt = gmsh.model.mesh.getElements(2, tag)
    idx = np.searchsorted(tags, np.unique(nt[0])) if np.all(np.diff(tags) > 0) else None
    order = np.argsort(tags); used = order[np.searchsorted(tags[order], np.unique(nt[0]))]
    d = sf.distance(xyz[used])
    print(nm, 'used nodes', len(used), 'of', len(xyz), 'max dist', d.max())
    gmsh.finalize()
