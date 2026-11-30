"""Unit tests for the ``ChangeView`` protocol and its implementation.

``WorktreeChangeView`` is tested for protocol conformance and for the
view-internal fallback when no worktree is found.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from refactory_dsh.change_view import ChangeView, WorktreeChangeView


# ── protocol conformance ──────────────────────────────────────────────────


def test_worktree_view_protocol_conformance():
    """WorktreeChangeView satisfies the ChangeView runtime_checkable protocol."""
    assert isinstance(WorktreeChangeView(), ChangeView)


class _FakeCtx:
    """Minimal context for the view tests."""

    def __init__(self, workdir: Path, facts: dict[str, Any] | None = None):
        self.workdir = workdir
        self.facts = facts or {}


# ── WorktreeChangeView ───────────────────────────────────────────────────


def test_diff_stat_fallback_no_worktree(tmp_path: Path):
    """When no worktree record exists, diff_stat falls back to ctx.facts['files']."""
    view = WorktreeChangeView()
    ctx = _FakeCtx(tmp_path, facts={"files": ["a.py", "b.py"]})
    stat = view.diff_stat(ctx)
    assert "a.py" in stat
    assert "b.py" in stat


def test_worktree_diff_text_no_file(tmp_path: Path):
    """diff_text returns empty string when changes.diff does not exist."""
    view = WorktreeChangeView()

    class Ctx:
        workdir = tmp_path
        facts: dict[str, Any] = {}

        def exists(self, name: str) -> bool:
            return (tmp_path / name).is_file()

        def read_text(self, name: str) -> str:
            return (tmp_path / name).read_text()

    assert view.diff_text(Ctx()) == ""


def test_worktree_revert_raises():
    """WorktreeChangeView.revert raises NotImplementedError."""
    view = WorktreeChangeView()
    with pytest.raises(NotImplementedError):
        view.revert(None, "some_site")
