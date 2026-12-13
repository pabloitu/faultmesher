"""Smoke test: every example script runs at a coarse element size.

Each script runs in its own process with ``FM_COARSE`` (element sizes
times 4, catalogues thinned 4x), ``FM_OUT`` (outputs to a temporary
folder) and ``FM_FIG=0`` (no rendering). ``FM_FIG=1`` in the environment
renders the figures as well.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples"
SCRIPTS = sorted(p for p in EX.glob("*/*.py") if p.parent.name != "gallery")


@pytest.mark.parametrize("path", SCRIPTS, ids=[f"{p.parent.name}/{p.name}" for p in SCRIPTS])
def test_example_runs(path, tmp_path):
    if path.parent.name == "seismicity":
        pytest.importorskip("sklearn")
    env = dict(os.environ, FM_COARSE="4", FM_OUT=str(tmp_path), FM_FIG=os.environ.get("FM_FIG", "0"),
               PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run([sys.executable, str(path)], cwd=tmp_path, env=env, capture_output=True, text=True,
                       timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
