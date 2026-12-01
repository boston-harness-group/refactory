"""Smoke with ``--model`` samples data-node items and prints progress (F5).

The root cause of the apparent hang was ``smoke --model`` running every item
of the task (e.g. 120 game24 puzzles at 17 s each ≈ 34 min).  The fix uses
``smoke_sample`` to limit each data node to :data:`SMOKE_ITEMS` items.
"""
from __future__ import annotations

import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from refactory_dsh import registry


class _FakeClient:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def complete(self, prompt: str, **_kw: Any) -> str:
        self.calls.append(prompt)
        return "fake answer"

    def route(self) -> dict[str, str]:
        return {"provider": "fake", "model": "test-model"}


class _FakeResult:
    exit_ok = True
    error = None
    score = 1.0
    iterations = 1


class _SimpleMode:
    name = "fast"
    description = "no data node"
    state_upgrades: list[Any] = []

    def __init__(self) -> None:
        self._graph_state = {
            "start": "solve",
            "nodes": {
                "solve": {"id": "solve", "kind": "agent",
                          "prompt_template": "solve", "writes": ("answer.txt",)},
            },
            "edges": [],
        }

    def evaluate(self, _workdir: Path, *, model: Any = None, on_item: Any = None, **_kw: Any) -> _FakeResult:
        return _FakeResult()

    def graph(self) -> Any:
        from refactory_dsh.nn.graph import Graph
        return Graph.from_state(self._graph_state)

    def state_dict(self) -> dict[str, Any]:
        import copy
        return {"graph": copy.deepcopy(self._graph_state), "knobs": {}}

    def load_state_dict(self, state: Any, *, strict: bool = True) -> None:
        self._graph_state = state.get("graph", self._graph_state)

    def values(self) -> dict[str, Any]:
        return {}

    def parameters(self) -> dict[str, Any]:
        return {}

    def score(self, _result: Any) -> float:
        return 1.0


# ── tests ────────────────────────────────────────────────────────────────

def test_smoke_model_prints_progress(capsys: pytest.CaptureFixture, tmp_path: Path) -> None:
    """Progress line is printed before model smoke starts."""
    def fake_resolve(_project: Path, _ident: str) -> tuple[Any, type]:
        pkg = types.SimpleNamespace(name="testpkg")
        return pkg, _SimpleMode

    with patch.object(registry, "resolve", fake_resolve):
        registry.smoke(tmp_path, "testpkg/fast", model=True, client=_FakeClient())

    captured = capsys.readouterr()
    assert "smoke testpkg/fast" in captured.err
    assert "fake/test-model" in captured.err


def test_smoke_simple_mode_no_data(tmp_path: Path) -> None:
    """A mode without a data node runs once as before."""
    def fake_resolve(_project: Path, _ident: str) -> tuple[Any, type]:
        pkg = types.SimpleNamespace(name="testpkg")
        return pkg, _SimpleMode

    with patch.object(registry, "resolve", fake_resolve):
        result = registry.smoke(tmp_path, "testpkg/fast", model=True, client=_FakeClient())

    assert result["exit_ok"]
    assert "smoke_sample" not in result


def test_smoke_result_includes_sample_info(tmp_path: Path) -> None:
    """When smoke_sample runs, the result reports how many items were sampled."""
    def fake_resolve(_project: Path, _ident: str) -> tuple[Any, type]:
        pkg = types.SimpleNamespace(name="testpkg")
        return pkg, _SimpleMode

    sample_info = {"item_limit": 2, "items": ["q0", "q1"], "nodes": ["data"], "per_node": {}, "warnings": []}

    with (
        patch.object(registry, "resolve", fake_resolve),
        patch("refactory_dsh.sandbox.smoke_sample", return_value=sample_info) as mock_ss,
    ):
        result = registry.smoke(tmp_path, "testpkg/fast", model=True, client=_FakeClient())

    assert mock_ss.called
    assert "smoke_sample" in result
    assert "2 items" in result["smoke_sample"]


def test_smoke_no_model_skips_sample(tmp_path: Path) -> None:
    """Without --model, smoke_sample is not called."""
    def fake_resolve(_project: Path, _ident: str) -> tuple[Any, type]:
        pkg = types.SimpleNamespace(name="testpkg")
        return pkg, _SimpleMode

    with (
        patch.object(registry, "resolve", fake_resolve),
        patch("refactory_dsh.sandbox.smoke_sample") as mock_ss,
    ):
        result = registry.smoke(tmp_path, "testpkg/fast", model=False)

    assert not mock_ss.called
    assert "smoke_sample" not in result


def test_smoke_mutation_removing_sample_call(tmp_path: Path) -> None:
    """Mutation: if smoke_sample is never called, the result has no sample info."""
    def fake_resolve(_project: Path, _ident: str) -> tuple[Any, type]:
        pkg = types.SimpleNamespace(name="testpkg")
        return pkg, _SimpleMode

    with (
        patch.object(registry, "resolve", fake_resolve),
        patch("refactory_dsh.sandbox.smoke_sample", return_value={}) as mock_ss,
    ):
        result = registry.smoke(tmp_path, "testpkg/fast", model=True, client=_FakeClient())

    assert mock_ss.called
    assert "smoke_sample" not in result
