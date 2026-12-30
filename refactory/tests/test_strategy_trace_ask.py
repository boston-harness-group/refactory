"""``strategy_trace.ask``'s keywords for an agent session: ``session`` and ``attempts``.

A text call is made as the walker makes it, ``complete(user, system=...)``, and retried
``OPTIMIZER_ATTEMPTS`` times. An agent session passes its own keywords (``cwd``,
``confine``, ``seal``) beside ``system`` and may ask for fewer attempts: a session that
failed is a paid session, not a transient reply.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import strategy_trace
from refactory_dsh.strategy_trace import OPTIMIZER_ATTEMPTS, TraceRecorder, ask


@pytest.fixture(autouse=True)
def _no_retry_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(strategy_trace, "_sleep", lambda _s: None)


class Recording:
    """A client that records each call's keywords and fails its first ``fail`` calls."""

    def __init__(self, fail: int = 0) -> None:
        self.calls: list[dict[str, Any]] = []
        self.fail = fail

    def complete(self, prompt: str, **kwargs: Any) -> str:
        self.calls.append(kwargs)
        if len(self.calls) <= self.fail:
            raise RuntimeError("the session ended without an answer")
        return "done"


def test_a_text_call_passes_only_system_as_the_walker_does(tmp_path: Path) -> None:
    client = Recording()
    assert ask(client, TraceRecorder(tmp_path / "t.jsonl"), "reflect", "u", system="s",
               call_key=("reflect", 1, 0, 0)) == "done"
    assert client.calls == [{"system": "s"}]


def test_a_session_passes_its_keywords_beside_system(tmp_path: Path) -> None:
    client = Recording()
    session = {"cwd": str(tmp_path), "confine": True, "seal": {"tools": ["bash"]}}
    assert ask(client, TraceRecorder(tmp_path / "t.jsonl"), "build", "u", system="s",
               call_key=("build", 1, 0, 0), session=session) == "done"
    assert client.calls == [{"system": "s", **session}]


def test_attempts_bounds_the_calls_a_failing_session_makes(tmp_path: Path) -> None:
    trace = TraceRecorder(tmp_path / "t.jsonl")
    client = Recording(fail=OPTIMIZER_ATTEMPTS)
    assert ask(client, trace, "build", "u", system="s", call_key=("build", 1, 0, 0),
               attempts=1) is None
    assert len(client.calls) == 1
    assert trace.optimizer_failures == ["RuntimeError: the session ended without an answer"]


def test_without_attempts_a_failing_call_is_retried_as_before(tmp_path: Path) -> None:
    client = Recording(fail=OPTIMIZER_ATTEMPTS)
    assert ask(client, TraceRecorder(tmp_path / "t.jsonl"), "reflect", "u", system="s",
               call_key=("reflect", 1, 0, 0)) is None
    assert len(client.calls) == OPTIMIZER_ATTEMPTS
