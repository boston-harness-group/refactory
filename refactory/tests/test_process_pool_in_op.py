"""ProcessPoolExecutor works inside an op on both runtimes.

An op's code runs in a forkserver child (walker) or a run_command subprocess
(DSH spine). Neither sandbox uses namespace isolation, so spawning grandchild
processes via ProcessPoolExecutor is allowed. This test proves it by running a
trivial package op that uses a process pool through the same execute() path a
real mode run uses, on both runtimes.
"""
from __future__ import annotations

import json
import shlex
import sys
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

OPS = '''\
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing


def pool_op(ctx):
    mp_ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=2, mp_context=mp_ctx) as pool:
        results = list(pool.map(math.factorial, range(6)))
    ctx.write_json("result.json", {"values": results})
    return {"computed": json.dumps(results)}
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


def _install(project: Path) -> None:
    root = registry.workspace_root(project) / PKG_NAME
    root.mkdir(parents=True, exist_ok=True)
    (root / "__init__.py").write_text(INIT)
    (root / "ops.py").write_text(OPS)
    (root / "mode.py").write_text(MODE)
    registry.install_workspace(project)


def test_process_pool_works_in_walker_op(tmp_path):
    """ProcessPoolExecutor inside an op succeeds on the walker runtime."""
    _install(tmp_path)
    _package, mode_class = registry.resolve(tmp_path, f"{PKG_NAME}/pool")
    mode = mode_class()
    graph = mode.build()
    run_dir = tmp_path / "run"
    result = execute(graph, run_dir, max_steps=20)
    assert result.exit_ok, result.error
    assert result.facts.get("computed") == json.dumps([1, 1, 2, 6, 24, 120])


def test_process_pool_works_in_sandboxed_smoke(tmp_path):
    """ProcessPoolExecutor inside an op succeeds through run_sandboxed (smoke path)."""
    _install(tmp_path)
    result = sandbox.smoke(f"{PKG_NAME}/pool", tmp_path / "smoke", project=tmp_path)
    assert result.ok, f"smoke failed: {result.stderr}"
    assert result.payload.get("score", 0) > 0, f"score was 0; payload: {result.payload}"


def test_process_pool_default_context_works_in_smoke(tmp_path):
    """ProcessPoolExecutor with default context works in run_sandboxed.

    The smoke runs in its own subprocess (not a forkserver child), so the default
    multiprocessing context works: worker functions that use stdlib modules are
    pickled by reference and resolved against the child's sys.path.
    """
    root = registry.workspace_root(tmp_path) / PKG_NAME
    root.mkdir(parents=True, exist_ok=True)
    (root / "__init__.py").write_text(INIT)
    (root / "mode.py").write_text(MODE)
    (root / "ops.py").write_text(
        "from concurrent.futures import ProcessPoolExecutor\n"
        "import json, math\n\n"
        "def pool_op(ctx):\n"
        "    with ProcessPoolExecutor(max_workers=2) as pool:\n"
        "        results = list(pool.map(math.factorial, range(6)))\n"
        "    ctx.write_json('result.json', {'values': results})\n"
        "    return {'computed': json.dumps(results)}\n"
    )
    registry.install_workspace(tmp_path)
    result = sandbox.smoke(f"{PKG_NAME}/pool", tmp_path / "smoke", project=tmp_path)
    assert result.ok, f"smoke failed: {result.stderr}"
