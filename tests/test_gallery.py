import os
import sys
import warnings

import pytest

import faultmesher

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples", "gallery"))
from scenarios import SCENARIOS  # noqa: E402

COARSE = {"listric": 4000, "strike_slip": 3000, "subduction": 8000, "seismicity": 2000, "tsurf": 3000,
          "slab": 40000}


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_scenario_meshes_clean(name):
    tif = os.path.join(os.path.dirname(__file__), "..", "examples", "data", "depth.tif")
    if name == "slab" and not os.path.isfile(tif):
        pytest.skip("example TIFF not present")
    faultmesher.verbose = False
    s, kw = SCENARIOS[name](cl=COARSE[name])
    kw.pop("proximity", None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = s.build_surface_mesh(**kw)
    c = m.check(conformed=kw.get("intersections") == "conform")
    assert c == dict.fromkeys(c, 0), c
    assert len(m.fault_names) == len(s.faults)
    assert min(q["min_angle"] for q in m.quality().values()) > 3
