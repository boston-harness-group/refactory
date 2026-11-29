"""session_facts must detect turn_limit_reached whether the adapter writes a
boolean ``true`` or a truthy integer (the turn cap number, as the worker receipt
does).  A failed step whose facts are salvaged before workspace cleanup must
appear in finalize's output."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from refactory_packages.spreadsheetbench_v2 import swe_ops


class _Ctx:
    """Minimal item context for session_facts."""

    def __init__(self, root: Path) -> None:
        self._root = root

    def exists(self, path: str) -> bool:
        return (self._root / path).exists()

    def read_json(self, path: str, default: Any = None) -> Any:
        try:
            return json.loads((self._root / path).read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return default


def _write_session(root: Path, path: str, facts: dict[str, Any]) -> None:
    p = root / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(facts))


# -- turn_limit_reached detection -------------------------------------------

_BASE = {"num_turns": 50, "max_turns": 50, "tool_calls": [{"tool": "Bash"}]}


@pytest.mark.parametrize("value,expected", [
    (True, True),
    (False, False),
    (50, True),
    (1, True),
    (0, False),
    (None, False),
])
def test_session_facts_turn_limit_reached(tmp_path, value, expected):
    """bool() catches booleans and truthy integers alike."""
    _write_session(tmp_path, ".refactory-session.json", {**_BASE, "turn_limit_reached": value})
    ctx = _Ctx(tmp_path)
    facts = swe_ops.session_facts(ctx)
    assert facts["turn_limit_reached"] is expected


def test_session_facts_missing_returns_empty(tmp_path):
    ctx = _Ctx(tmp_path)
    assert swe_ops.session_facts(ctx) == {}


# -- mutation check: reverting to `is True` breaks integer detection --------

def test_integer_turn_limit_detected_mutation(tmp_path):
    """Mutation guard: if someone reverts the fix to ``is True``, this fails for
    integer 50."""
    _write_session(tmp_path, ".refactory-session.json", {**_BASE, "turn_limit_reached": 50})
    ctx = _Ctx(tmp_path)
    facts = swe_ops.session_facts(ctx)
    assert facts["turn_limit_reached"] is True, (
        "turn_limit_reached: 50 (integer) must be truthy — did bool() get reverted to `is True`?"
    )
