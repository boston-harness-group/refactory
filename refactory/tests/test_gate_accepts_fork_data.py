"""Create's package check accepts fork/join and parallel data nodes.

A mode that uses fork/join or a data node with parallelism_knob must
pass the structure stage of check_package. These tests build a minimal
package with each pattern and confirm no structural rejection.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from refactory_dsh import registry
from refactory_dsh.create_ops import check_package

PKG_FORK = "gate_fork_probe"
PKG_DATA = "gate_data_probe"


def _write_fork_package(project: Path) -> None:
    root = registry.workspace_root(project) / PKG_FORK
    root.mkdir(parents=True, exist_ok=True)
    (root / "__init__.py").write_text(
        "from refactory_dsh.nn import Package\n"
        "from .mode import ForkMode\n\n"
        f"PACKAGE = Package(name={PKG_FORK!r}, description='fork/join probe',\n"
        f"                  modes=(ForkMode,), ops=('refactory_packages.{PKG_FORK}.ops',))\n"
        "INPUTS = ()\n"
    )
    (root / "ops.py").write_text(
        "def branch_a(ctx):\n"
        "    ctx.write_json('a.json', {'v': 1})\n"
        "    return {'a': '1'}\n\n"
        "def branch_b(ctx):\n"
        "    ctx.write_json('b.json', {'v': 2})\n"
        "    return {'b': '2'}\n\n"
        "def merge(ctx):\n"
        "    ctx.write_json('best.json', {'best': 1.0})\n"
        "    return {'best': '1.0'}\n"
    )
    (root / "mode.py").write_text(
        "from refactory_dsh import nn\n"
        f"OPS = 'refactory_packages.{PKG_FORK}.ops'\n\n"
        "class ForkMode(nn.Mode):\n"
        "    name = 'forkjoin'\n"
        "    description = 'fork/join test'\n"
        "    @classmethod\n"
        "    def declare(cls):\n"
        "        return {'depth': nn.Knob(1, 'int', lo=1, hi=4, description='depth')}\n"
        "    def build(self):\n"
        "        g = nn.Graph()\n"
        "        g.add(nn.Node('split', 'fork', targets=('ba', 'bb')))\n"
        "        g.add(nn.Node('ba', 'op', call=OPS+':branch_a',\n"
        "                       writes=('a.json',), produces=('a',),\n"
        "                       knobs=('depth',)))\n"
        "        g.add(nn.Node('bb', 'op', call=OPS+':branch_b',\n"
        "                       writes=('b.json',), produces=('b',)))\n"
        "        g.add(nn.Node('sync', 'join', sources=('ba', 'bb')))\n"
        "        g.add(nn.Node('merge', 'op', call=OPS+':merge',\n"
        "                       reads=('a.json', 'b.json'),\n"
        "                       writes=('best.json',), produces=('best',)))\n"
        "        g.connect('split', 'sync')\n"
        "        g.connect('sync', 'merge')\n"
        "        return g\n"
        "    def score(self, run):\n"
        "        return 1.0\n"
    )
    (root / "README.md").write_text(
        f"# {PKG_FORK}\nFork/join probe.\n\n"
        "## How to run it\n\n"
        f"    refactory optimize {PKG_FORK}/forkjoin\n\n"
        "## Outputs\nbest.json\n\n## Limits\nToy.\n"
    )


def _write_data_package(project: Path) -> None:
    root = registry.workspace_root(project) / PKG_DATA
    root.mkdir(parents=True, exist_ok=True)
    (root / "__init__.py").write_text(
        "from refactory_dsh.nn import Package\n"
        "from .mode import DataMode\n\n"
        f"PACKAGE = Package(name={PKG_DATA!r}, description='data parallelism probe',\n"
        f"                  modes=(DataMode,), ops=('refactory_packages.{PKG_DATA}.ops',))\n"
        "INPUTS = ()\n"
    )
    (root / "ops.py").write_text(
        "def process_item(ctx):\n"
        "    item = ctx.read_json('current_item.json')\n"
        "    return {'counted': str(item.get('id', '?'))}\n\n"
        "def report(ctx):\n"
        "    ctx.write_json('best.json', {'best': 1.0})\n"
        "    return {'best': '1.0'}\n"
    )
    (root / "mode.py").write_text(
        "from refactory_dsh import nn\n"
        f"OPS = 'refactory_packages.{PKG_DATA}.ops'\n\n"
        "class DataMode(nn.Mode):\n"
        "    name = 'datapar'\n"
        "    description = 'parallel data node'\n"
        "    @classmethod\n"
        "    def declare(cls):\n"
        "        return {'par': nn.Knob(4, 'int', lo=1, hi=16, description='parallelism')}\n"
        "    def build(self):\n"
        "        g = nn.Graph()\n"
        "        g.add(nn.Node('items', 'data',\n"
        "                       subgraph_entry='process', subgraph_exit='process',\n"
        "                       writes=('current_item.json',),\n"
        "                       produces=('item_scores',),\n"
        "                       source_path='items.jsonl', source_format='jsonl',\n"
        "                       parallelism_knob='par', knobs=('par',)))\n"
        "        g.add(nn.Node('process', 'op', call=OPS+':process_item',\n"
        "                       reads=('current_item.json',),\n"
        "                       produces=('counted',)))\n"
        "        g.add(nn.Node('report', 'op', call=OPS+':report',\n"
        "                       writes=('best.json',), produces=('best',)))\n"
        "        g.connect('items', 'report')\n"
        "        return g\n"
        "    def score(self, run):\n"
        "        return 1.0\n"
    )
    (root / "README.md").write_text(
        f"# {PKG_DATA}\nData parallelism probe.\n\n"
        "## How to run it\n\n"
        f"    refactory optimize {PKG_DATA}/datapar --knob par=8\n\n"
        "## Outputs\nbest.json\n\n## Limits\nToy.\n"
    )


def test_check_package_accepts_fork_join(tmp_path):
    """check_package does not reject a mode with fork/join nodes."""
    _write_fork_package(tmp_path)
    registry.install_workspace(tmp_path)
    problems = check_package(PKG_FORK, project_override=tmp_path)
    structural = [
        p for p in problems
        if any(w in p.lower() for w in ("'fork'", "'join'", "fork node", "join node",
                                         "targets", "sources"))
    ]
    assert structural == [], f"fork/join rejected: {structural}"


def test_check_package_accepts_parallel_data_node(tmp_path):
    """check_package does not reject a data node with parallelism_knob
    fed from a runtime source."""
    _write_data_package(tmp_path)
    registry.install_workspace(tmp_path)
    problems = check_package(PKG_DATA, project_override=tmp_path)
    structural = [
        p for p in problems
        if any(w in p.lower() for w in ("parallelism", "subgraph", "data node"))
        and "readme" not in p.lower()
    ]
    assert structural == [], f"parallel data node rejected: {structural}"
