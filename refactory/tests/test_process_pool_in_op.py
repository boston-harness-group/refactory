"""ProcessPoolExecutor works with the DEFAULT context on both runtimes.

A builder writes ``ProcessPoolExecutor()`` without specifying mp_context.
The walker's op child sets ``_REFACTORY_WORKSPACE_PATHS`` so that
forkserver/spawn grandchildren can import workspace packages on fresh
import of ``refactory_packages``.  This keeps the default start method
(forkserver in the op child) instead of forcing fork, which is unsafe
after BLAS thread pools have started.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from refactory_dsh import nn, registry, sandbox
from refactory_dsh.nn.executor import execute

PKG_NAME = "pool_probe"

INIT = (
    "from refactory_dsh.nn import Package\n"
    "from .mode import PoolMode\n\n"
    f"PACKAGE = Package(name={PKG_NAME!r}, description='process pool probe',\n"
    f"                  modes=(PoolMode,), ops=('refactory_packages.{PKG_NAME}.ops',))\n"
)

OPS_DEFAULT_CTX = '''\
from concurrent.futures import ProcessPoolExecutor
import json

def _square(x):
    return x * x

def pool_op(ctx):
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(_square, range(6)))
    ctx.write_json("result.json", {"values": results})
    return {"computed": json.dumps(results)}
'''

OPS_NUMPY_THEN_POOL = '''\
from concurrent.futures import ProcessPoolExecutor
import json

def _square(x):
    return x * x

def pool_op(ctx):
    import numpy as np
    a = np.random.randn(200, 200)
    _ = np.dot(a, a)
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(_square, range(6)))
    ctx.write_json("result.json", {"values": results})
    return {"computed": json.dumps(results)}
'''

OPS_REPORT_METHOD = '''\
import json
import multiprocessing

def pool_op(ctx):
    method = multiprocessing.get_start_method()
    ctx.write_json("result.json", {"method": method})
    return {"computed": method}
'''

MODE = f'''\
from refactory_dsh import nn

OPS = "refactory_packages.{PKG_NAME}.ops"


class PoolMode(nn.Mode):
    name = "pool"
    description = "uses a process pool in an op"

    @classmethod
    def declare(cls):
        return {{"target": nn.Knob(3, "int", lo=1, hi=9)}}

    def build(self):
        g = nn.Graph()
        g.add(nn.Node("compute", "op", call=OPS + ":pool_op",
                       writes=("result.json",), produces=("computed",),
                       knobs=("target",)))
        return g

    def score(self, run):
        return 1.0 if run.facts.get("computed") else 0.0
'''

EXPECTED = json.dumps([0, 1, 4, 9, 16, 25])


def _install(project: Path, ops: str = OPS_DEFAULT_CTX) -> None:
    root = registry.workspace_root(project) / PKG_NAME
    root.mkdir(parents=True, exist_ok=True)
    (root / "__init__.py").write_text(INIT)
    (root / "ops.py").write_text(ops)
    (root / "mode.py").write_text(MODE)
    registry.install_workspace(project)


def test_default_process_pool_works_in_walker(tmp_path):
    """Default ProcessPoolExecutor() with a workspace callable succeeds on walker."""
    _install(tmp_path)
    _package, mode_class = registry.resolve(tmp_path, f"{PKG_NAME}/pool")
    mode = mode_class()
    graph = mode.build()
    result = execute(graph, tmp_path / "run", max_steps=20)
    assert result.exit_ok, result.error
    assert result.facts.get("computed") == EXPECTED


def test_default_process_pool_works_in_smoke(tmp_path):
    """Default ProcessPoolExecutor() with a workspace callable succeeds in smoke."""
    _install(tmp_path)
    result = sandbox.smoke(f"{PKG_NAME}/pool", tmp_path / "smoke", project=tmp_path)
    assert result.ok, f"smoke failed: {result.stderr}"
    assert result.payload.get("score", 0) > 0, f"score was 0; payload: {result.payload}"


def test_process_pool_after_numpy_threading(tmp_path):
    """ProcessPoolExecutor works after numpy BLAS threads, without hanging.

    fork is unsafe after BLAS thread pools start; the walker uses forkserver
    instead, which is safe.  _REFACTORY_WORKSPACE_PATHS makes workspace
    packages importable in forkserver workers.
    """
    pytest.importorskip("numpy")
    _install(tmp_path, ops=OPS_NUMPY_THEN_POOL)
    _package, mode_class = registry.resolve(tmp_path, f"{PKG_NAME}/pool")
    mode = mode_class()
    graph = mode.build()
    result = execute(graph, tmp_path / "run", max_steps=20)
    assert result.exit_ok, result.error
    assert result.facts.get("computed") == EXPECTED


def test_walker_op_child_does_not_force_fork(tmp_path):
    """Mutation check: the op child's default start method is NOT forced to fork.

    If set_start_method('fork') were added to _op_child_target, this test
    would fail.  The env-var approach (_REFACTORY_WORKSPACE_PATHS) keeps
    forkserver as the default, which is safe after threading.
    """
    _install(tmp_path, ops=OPS_REPORT_METHOD)
    _package, mode_class = registry.resolve(tmp_path, f"{PKG_NAME}/pool")
    mode = mode_class()
    graph = mode.build()
    result = execute(graph, tmp_path / "run", max_steps=20)
    assert result.exit_ok, result.error
    assert result.facts.get("computed") != "fork"
