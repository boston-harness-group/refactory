"""Smoke with ``--model`` caps data-node items and prints progress (F5).

The root cause of the apparent hang was ``smoke --model`` running every item
of the task (e.g. 120 game24 puzzles at 17 s each ≈ 34 min).  The fix caps
data nodes to :data:`SMOKE_ITEMS` and prints per-item progress via the
walker's ``on_item`` callback.
"""
from __future__ import annotations

import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from refactory_dsh import registry


# ── fake client ──────────────────────────────────────────────────────────

class _FakeClient:
    """A model client that records calls instead of hitting a real model."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def complete(self, prompt: str, **_kw: Any) -> str:
        self.calls.append(prompt)
        return "fake answer"

    def route(self) -> dict[str, str]:
        return {"provider": "fake", "model": "test-model"}


# ── fake result ──────────────────────────────────────────────────────────

class _FakeResult:
    exit_ok = True
    error = None
    score = 1.0
    iterations = 1


# ── fake mode with data-node graph ───────────────────────────────────────

_DATA_GRAPH_STATE: dict[str, Any] = {
    "start": "data_loop",
    "nodes": {
        "data_loop": {
            "id": "data_loop",
            "kind": "data",
            "subgraph_entry": "solve",
            "subgraph_exit": "solve",
            "inline_items": tuple({"id": f"q{i}"} for i in range(20)),
            "limit": 0,
        },
        "solve": {
            "id": "solve",
            "kind": "agent",
            "prompt_template": "solve {{question}}",
            "writes": ("answer.txt",),
        },
    },
    "edges": [
        {"source": "data_loop", "target": "solve", "condition": None},
    ],
}


class _DataMode:
    """A mode whose graph has a data node with 20 inline items."""

    name = "solve"
    description = "data-node mode"
    state_upgrades: list[Any] = []

    def __init__(self) -> None:
        import copy
        self._graph_state = copy.deepcopy(_DATA_GRAPH_STATE)
        self._items_seen: list[str] = []

    def evaluate(self, workdir: Path, *, model: Any = None, on_item: Any = None, **_kw: Any) -> _FakeResult:
        """Count how many items on_item reports; use that as the proof."""
        from refactory_dsh.nn.graph import Graph

        graph = Graph.from_state(self._graph_state)
        for node in graph.nodes.values():
            if node.kind == "data":
                items = list(node.inline_items)
                if node.limit:
                    items = items[:node.limit]
                for index, item in enumerate(items):
                    item_id = str(item.get("id", index))
                    self._items_seen.append(item_id)
                    if on_item is not None:
                        on_item("start", node.id, item_id, index, len(items))
                    if on_item is not None:
                        on_item("finish", node.id, item_id, index, len(items), ok=True)
        return _FakeResult()

    def graph(self) -> Any:
        from refactory_dsh.nn.graph import Graph
        return Graph.from_state(self._graph_state)

    def values(self) -> dict[str, Any]:
        return {}

    def parameters(self) -> dict[str, Any]:
        return {}

    def score(self, _result: Any) -> float:
        return 1.0


# ── fake mode without data node ─────────────────────────────────────────

class _SimpleMode:
    """A mode with no data node — just one agent node."""

    name = "fast"
    description = "no data node"
    state_upgrades: list[Any] = []

    def __init__(self) -> None:
        self._graph_state = {
            "start": "solve",
            "nodes": {
                "solve": {
                    "id": "solve",
                    "kind": "agent",
                    "prompt_template": "solve",
                    "writes": ("answer.txt",),
                },
            },
            "edges": [],
        }

    def evaluate(self, _workdir: Path, *, model: Any = None, on_item: Any = None, **_kw: Any) -> _FakeResult:
        return _FakeResult()

    def graph(self) -> Any:
        from refactory_dsh.nn.graph import Graph
        return Graph.from_state(self._graph_state)

    def values(self) -> dict[str, Any]:
        return {}

    def parameters(self) -> dict[str, Any]:
        return {}

    def score(self, _result: Any) -> float:
        return 1.0


# ── tests ────────────────────────────────────────────────────────────────

def test_smoke_model_caps_data_items(tmp_path: Path) -> None:
    """With --model, a data node with 20 items evaluates at most SMOKE_ITEMS."""
    mode = _DataMode()

    def fake_resolve(_project: Path, _ident: str) -> tuple[Any, type]:
        pkg = types.SimpleNamespace(name="testpkg")
        return pkg, lambda: mode

    with patch.object(registry, "resolve", fake_resolve):
        registry.smoke(tmp_path, "testpkg/solve", model=True, client=_FakeClient())

    assert len(mode._items_seen) == registry.SMOKE_ITEMS
    assert len(mode._items_seen) < 20


def test_smoke_model_prints_progress(capsys: pytest.CaptureFixture, tmp_path: Path) -> None:
    """Progress lines are printed for each item."""
    mode = _DataMode()

    def fake_resolve(_project: Path, _ident: str) -> tuple[Any, type]:
        pkg = types.SimpleNamespace(name="testpkg")
        return pkg, lambda: mode

    with patch.object(registry, "resolve", fake_resolve):
        registry.smoke(tmp_path, "testpkg/solve", model=True, client=_FakeClient())

    captured = capsys.readouterr()
    assert "smoke testpkg/solve" in captured.err
    assert "fake/test-model" in captured.err
    assert "item 1/" in captured.err
    assert "item 2/" in captured.err


def test_smoke_model_restores_limit(tmp_path: Path) -> None:
    """After smoke, the data node's limit is restored to its original value."""
    mode = _DataMode()
    original_limit = mode._graph_state["nodes"]["data_loop"]["limit"]

    def fake_resolve(_project: Path, _ident: str) -> tuple[Any, type]:
        pkg = types.SimpleNamespace(name="testpkg")
        return pkg, lambda: mode

    with patch.object(registry, "resolve", fake_resolve):
        registry.smoke(tmp_path, "testpkg/solve", model=True, client=_FakeClient())

    assert mode._graph_state["nodes"]["data_loop"]["limit"] == original_limit


def test_smoke_no_model_runs_all_items(tmp_path: Path) -> None:
    """Without --model, the data node's limit is not changed."""
    mode = _DataMode()

    def fake_resolve(_project: Path, _ident: str) -> tuple[Any, type]:
        pkg = types.SimpleNamespace(name="testpkg")
        return pkg, lambda: mode

    with patch.object(registry, "resolve", fake_resolve):
        registry.smoke(tmp_path, "testpkg/solve", model=False)

    assert mode._graph_state["nodes"]["data_loop"]["limit"] == 0


def test_smoke_simple_mode_no_data(tmp_path: Path) -> None:
    """A mode without a data node runs once as before."""

    def fake_resolve(_project: Path, _ident: str) -> tuple[Any, type]:
        pkg = types.SimpleNamespace(name="testpkg")
        return pkg, _SimpleMode

    with patch.object(registry, "resolve", fake_resolve):
        result = registry.smoke(tmp_path, "testpkg/fast", model=True, client=_FakeClient())

    assert result["exit_ok"]


def test_removing_cap_fails_item_count(tmp_path: Path) -> None:
    """Mutation check: without _cap_data_nodes, all 20 items would run."""
    mode = _DataMode()

    def fake_resolve(_project: Path, _ident: str) -> tuple[Any, type]:
        pkg = types.SimpleNamespace(name="testpkg")
        return pkg, lambda: mode

    with (
        patch.object(registry, "resolve", fake_resolve),
        patch.object(registry, "_cap_data_nodes", return_value={}),
    ):
        registry.smoke(tmp_path, "testpkg/solve", model=True, client=_FakeClient())

    assert len(mode._items_seen) == 20
