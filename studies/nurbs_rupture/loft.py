import numpy as np, gmsh, time
def listric(z):
    return 6000 * (1 - np.exp(z / 6000.))
def contours(nz=5, n=40, rot=25.):
    out = []
    for z in np.linspace(0, -12000, nz):
        s = np.linspace(0, 20000, n + int(z / -3000))
        a = np.radians(rot * s / 20000)
        x0, y0 = s, 1500 * np.sin(s / 20000 * np.pi)
        off = listric(z)
        out.append(np.c_[x0 + off * np.sin(a) * 0, y0 - off, np.full(len(s), z)])
    return out
def mesh_loft(cs, cl, ruled=False):
    gmsh.initialize(); gmsh.option.setNumber('General.Terminal', 0)
    occ = gmsh.model.occ
    wires = []
    for c in cs:
        pts = [occ.addPoint(*p) for p in c]
        wires.append(occ.addWire([occ.addSpline(pts)]))
    t = time.time()
    occ.addThruSections(wires, makeSolid=False, makeRuled=ruled)
    occ.synchronize()
    gmsh.option.setNumber('Mesh.MeshSizeMax', cl); gmsh.option.setNumber('Mesh.MeshSizeMin', cl / 2)
    gmsh.model.mesh.generate(2)
    _, xyz, _ = gmsh.model.mesh.getNodes(); xyz = xyz.reshape(-1, 3)
    et, _, nt = gmsh.model.mesh.getElements(2)
    typ = [gmsh.model.getType(2, s) for _, s in gmsh.model.getEntities(2)]
    gmsh.finalize()
    return xyz, time.time() - t, typ
for ruled in (False, True):
    xyz, dt, typ = mesh_loft(contours(), 800, ruled)
    y_true = 1500 * np.sin(xyz[:, 0] / 20000 * np.pi) - listric(xyz[:, 2])
    e = np.abs(xyz[:, 1] - y_true)
    print(f'ruled={ruled}: surface type {typ}, {len(xyz)} nodes, {dt:.2f}s, |y - exact| median {np.median(e):.1f} m, max {e.max():.1f} m')
for nz in (3, 5, 9):
    xyz, dt, typ = mesh_loft(contours(nz=nz), 800, False)
    e = np.abs(xyz[:, 1] - (1500 * np.sin(xyz[:, 0] / 20000 * np.pi) - listric(xyz[:, 2])))
    print(f'{nz} contours smooth loft: max {e.max():.1f} m, median {np.median(e):.1f} m')
# staggered ends: deeper contours shorter
cs = contours()
cs = [c[(c[:, 0] > 2000 * i) & (c[:, 0] < 20000 - 1500 * i)] for i, c in enumerate(cs)]
xyz, dt, typ = mesh_loft(cs, 800, False)
e = np.abs(xyz[:, 1] - (1500 * np.sin(xyz[:, 0] / 20000 * np.pi) - listric(xyz[:, 2])))
print(f'staggered tips: max {e.max():.1f} m, median {np.median(e):.1f} m')
# reversed contour order
cs = contours(); cs[2] = cs[2][::-1]
try:
    xyz, dt, typ = mesh_loft(cs, 800, False)
    e = np.abs(xyz[:, 1] - (1500 * np.sin(xyz[:, 0] / 20000 * np.pi) - listric(xyz[:, 2])))
    print(f'one contour reversed: max {e.max():.1f} m (twisted surface)')
except Exception as ex:
    print('one contour reversed: error', ex)
