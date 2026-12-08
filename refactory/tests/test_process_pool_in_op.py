"""ProcessPoolExecutor works with the DEFAULT context on both runtimes.

A builder writes ``ProcessPoolExecutor()`` without specifying mp_context.
The walker's forkserver child resets the default start method to "fork"
(op_child.py) so that worker processes inherit the child's memory (which
has workspace packages loaded). This test proves the default context works
on both runtimes, using a workspace-defined callable (not stdlib).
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


def test_walker_op_child_uses_fork_start_method(tmp_path):
    """Mutation check: op_child.py sets the default start method to 'fork'.

    If set_start_method('fork') is removed from _op_child_target, the
    forkserver child would see 'forkserver' as default and the default
    ProcessPoolExecutor() would fail with workspace-defined callables.
    """
    _install(tmp_path, ops=OPS_REPORT_METHOD)
    _package, mode_class = registry.resolve(tmp_path, f"{PKG_NAME}/pool")
    mode = mode_class()
    graph = mode.build()
    result = execute(graph, tmp_path / "run", max_steps=20)
    assert result.exit_ok, result.error
    assert result.facts.get("computed") == "fork"
