"""Measure data-node per-item overhead on both runtimes.

Part B: time a trivial package op over N=200 items via:
  1. data node at parallelism 1 and 8
  2. one op with a loop
  3. one op with a ProcessPoolExecutor

Reports per-item wall-ms. This is a measurement, not a correctness test.
"""
from __future__ import annotations

import json
import math
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import nn, registry, sandbox
from refactory_dsh.nn.executor import execute
from refactory_dsh.nn.executor.walker import CURRENT_ITEM

N = 200
PKG = "overhead_probe"


# ── ops module source (written to the workspace package) ─────────────────

INIT = (
    "from refactory_dsh.nn import Package\n"
    "from .mode import Bench\n\n"
    f"PACKAGE = Package(name={PKG!r}, description='overhead benchmark',\n"
    f"                  modes=(Bench,), ops=('refactory_packages.{PKG}.ops',))\n"
)

OPS = '''\
import json
import math
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor


def trivial_body(ctx):
    """Per-item op: does almost nothing."""
    item = ctx.read_json("current_item.json")
    return {"counted": str(item.get("id", "?"))}


def loop_all(ctx):
    """One op that loops over all items itself."""
    items = ctx.read_json("items.json")
    for item in items:
        _ = str(item.get("id", "?"))
    ctx.write_json("result.json", {"n": len(items)})
    return {"computed": str(len(items))}


def pool_all(ctx):
    """One op that uses ProcessPoolExecutor over all items."""
    items = ctx.read_json("items.json")
    mp_ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=8, mp_context=mp_ctx) as pool:
        results = list(pool.map(math.factorial, range(len(items))))
    ctx.write_json("result.json", {"n": len(results)})
    return {"computed": str(len(results))}
'''


def _make_data_mode(parallelism: int) -> str:
    return f'''\
from refactory_dsh import nn

OPS = "refactory_packages.{PKG}.ops"


class Bench(nn.Mode):
    name = "bench"
    description = "data-node overhead benchmark"

    @classmethod
    def declare(cls):
        return {{"target": nn.Knob(1, "int", frozen=True)}}

    def build(self):
        g = nn.Graph()
        g.add(nn.Node("items", "data",
                       subgraph_entry="body", subgraph_exit="body",
                       writes=("current_item.json",),
                       produces=("item_scores",),
                       inline_items=tuple({{"id": str(i)}} for i in range({N})),
                       parallelism={parallelism}))
        g.add(nn.Node("body", "op", call=OPS + ":trivial_body",
                       reads=("current_item.json",),
                       produces=("counted",)))
        g.add(nn.Node("report", "op", call=OPS + ":write_best",
                       writes=("best.json",), produces=("best",)))
        g.connect("items", "report")
        return g

    def score(self, run):
        return 1.0
'''


LOOP_MODE = f'''\
from refactory_dsh import nn

OPS = "refactory_packages.{PKG}.ops"


class Bench(nn.Mode):
    name = "bench"
    description = "loop-in-one-op benchmark"

    @classmethod
    def declare(cls):
        return {{"target": nn.Knob(1, "int", frozen=True)}}

    def build(self):
        g = nn.Graph()
        g.add(nn.Node("compute", "op", call=OPS + ":loop_all",
                       reads=("items.json",),
                       writes=("result.json",), produces=("computed",),
                       knobs=("target",)))
        return g

    def score(self, run):
        return 1.0
'''

POOL_MODE = f'''\
from refactory_dsh import nn

OPS = "refactory_packages.{PKG}.ops"


class Bench(nn.Mode):
    name = "bench"
    description = "pool-in-one-op benchmark"

    @classmethod
    def declare(cls):
        return {{"target": nn.Knob(1, "int", frozen=True)}}

    def build(self):
        g = nn.Graph()
        g.add(nn.Node("compute", "op", call=OPS + ":pool_all",
                       reads=("items.json",),
                       writes=("result.json",), produces=("computed",),
                       knobs=("target",)))
        return g

    def score(self, run):
        return 1.0
'''

REPORT_OP = '''\
def write_best(ctx):
    return {"best": 1.0}
'''


def _install(project: Path, mode_py: str) -> None:
    root = registry.workspace_root(project) / PKG
    if root.exists():
        import shutil
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "__init__.py").write_text(INIT)
    ops_text = OPS
    if "write_best" not in ops_text:
        ops_text += "\n" + REPORT_OP
    (root / "ops.py").write_text(ops_text)
    (root / "mode.py").write_text(mode_py)
    registry.install_workspace(project)


def _write_items_json(run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    items = [{"id": str(i)} for i in range(N)]
    (run_dir / "items.json").write_text(json.dumps(items))


# ── Walker runtime benchmarks ───────────────────────────────────────────

def test_data_node_overhead_walker(tmp_path):
    """Time data-node per-item overhead on the walker at parallelism 1 and 8."""
    results = {}

    for parallelism in (1, 8):
        project = tmp_path / f"proj_p{parallelism}"
        project.mkdir()
        _install(project, _make_data_mode(parallelism))
        _package, mode_class = registry.resolve(project, f"{PKG}/bench")
        mode = mode_class()
        graph = mode.build()
        run_dir = project / "run"
        t0 = time.monotonic()
        result = execute(graph, run_dir, max_steps=N * 5)
        wall = time.monotonic() - t0
        assert result.exit_ok, result.error
        results[f"data_p{parallelism}"] = wall

    # One op with a loop
    project = tmp_path / "proj_loop"
    project.mkdir()
    _install(project, LOOP_MODE)
    _package, mode_class = registry.resolve(project, f"{PKG}/bench")
    mode = mode_class()
    graph = mode.build()
    run_dir = project / "run"
    _write_items_json(run_dir)
    t0 = time.monotonic()
    result = execute(graph, run_dir, max_steps=20)
    wall = time.monotonic() - t0
    assert result.exit_ok, result.error
    results["loop_in_op"] = wall

    # One op with ProcessPoolExecutor
    project = tmp_path / "proj_pool"
    project.mkdir()
    _install(project, POOL_MODE)
    _package, mode_class = registry.resolve(project, f"{PKG}/bench")
    mode = mode_class()
    graph = mode.build()
    run_dir = project / "run"
    _write_items_json(run_dir)
    t0 = time.monotonic()
    result = execute(graph, run_dir, max_steps=20)
    wall = time.monotonic() - t0
    assert result.exit_ok, result.error
    results["pool_in_op"] = wall

    _report("walker", results)


def test_data_node_overhead_smoke(tmp_path):
    """Time data-node per-item overhead through run_sandboxed (smoke/DSH path)."""
    results = {}

    for parallelism in (1, 8):
        project = tmp_path / f"proj_p{parallelism}"
        project.mkdir()
        _install(project, _make_data_mode(parallelism))
        smoke_dir = project / "smoke"
        t0 = time.monotonic()
        result = sandbox.smoke(f"{PKG}/bench", smoke_dir, project=project)
        wall = time.monotonic() - t0
        assert result.ok, f"smoke failed (p={parallelism}): {result.stderr}"
        results[f"data_p{parallelism}"] = wall

    # One op with a loop
    project = tmp_path / "proj_loop"
    project.mkdir()
    _install(project, LOOP_MODE)
    smoke_dir = project / "smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    _write_items_json(smoke_dir)
    t0 = time.monotonic()
    result = sandbox.smoke(f"{PKG}/bench", smoke_dir, project=project)
    wall = time.monotonic() - t0
    assert result.ok, f"smoke failed (loop): {result.stderr}"
    results["loop_in_op"] = wall

    # One op with ProcessPoolExecutor
    project = tmp_path / "proj_pool"
    project.mkdir()
    _install(project, POOL_MODE)
    smoke_dir = project / "smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    _write_items_json(smoke_dir)
    t0 = time.monotonic()
    result = sandbox.smoke(f"{PKG}/bench", smoke_dir, project=project)
    wall = time.monotonic() - t0
    assert result.ok, f"smoke failed (pool): {result.stderr}"
    results["pool_in_op"] = wall

    _report("smoke", results)


def _report(runtime: str, results: dict[str, float]) -> None:
    print(f"\n{'='*60}")
    print(f"Data-node overhead ({runtime}, N={N})")
    print(f"{'='*60}")
    print(f"{'scenario':<20} {'wall_s':>10} {'per_item_ms':>12}")
    print(f"{'-'*20} {'-'*10} {'-'*12}")
    for label, wall in results.items():
        per_item = (wall / N) * 1000
        print(f"{label:<20} {wall:>10.3f} {per_item:>12.2f}")
    if "data_p1" in results and "loop_in_op" in results:
        overhead = (results["data_p1"] - results["loop_in_op"]) / N * 1000
        print(f"\nData-node overhead per item: {overhead:.2f} ms")
    print(f"{'='*60}\n")
