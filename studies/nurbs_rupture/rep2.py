import sys, numpy as np
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import spl
rng = np.random.default_rng(0)
def plane(strike, dip, n, noise, size=(20000, 12000), bend=1000.0):
    s, d = rng.uniform(0, size[0], n), rng.uniform(0, size[1], n)
    a, b = np.radians(strike), np.radians(dip)
    sv = np.array([np.sin(a), np.cos(a), 0])
    dv = np.cos(b) * np.array([np.cos(a), -np.sin(a), 0]) + [0, 0, -np.sin(b)]
    w = bend * np.sin(s / size[0] * np.pi)
    p = s[:, None] * sv + d[:, None] * dv + w[:, None] * np.cross(sv, dv)
    return p + rng.normal(scale=noise, size=p.shape), p
for dip in (85, 40):
    obs, true = plane(0, dip, 600, 150)
    c = obs.mean(0); R = np.linalg.svd(obs - c)[2]
    for nk in (2, 4, 8):
        s, f = spl.from_cloud(obs, (c, R), nk=nk)
        u, v = s.closest(true)
        e = np.linalg.norm(s.eval(u, v, d=0) - true, axis=1)
        print(f'cloud dip {dip}, {nk} interior knots, net {s.P.shape[:2]}: error vs true surface median {np.median(e):.0f} m, p95 {np.percentile(e,95):.0f} m (noise 150 m)')
