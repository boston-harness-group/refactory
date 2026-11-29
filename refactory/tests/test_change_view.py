"""Unit tests for the ``ChangeView`` protocol and both implementations.

``StagedChangeView`` is tested against fixture data (all six methods).
``WorktreeChangeView`` is tested for protocol conformance and for the
view-internal fallback when no worktree is found.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from refactory_dsh.change_view import ChangeView, StagedChangeView, WorktreeChangeView


# ── protocol conformance ──────────────────────────────────────────────────


def test_worktree_view_protocol_conformance():
    """WorktreeChangeView satisfies the ChangeView runtime_checkable protocol."""
    assert isinstance(WorktreeChangeView(), ChangeView)


def test_staged_view_protocol_conformance():
    """StagedChangeView satisfies the ChangeView protocol."""
    view = StagedChangeView(Path("/tmp/fake"), "pkg")
    assert isinstance(view, ChangeView)


# ── StagedChangeView ──────────────────────────────────────────────────────


def _staged_fixture(tmp_path: Path) -> tuple[StagedChangeView, Path]:
    """Create fixture data for a StagedChangeView and return (view, staging_base)."""
    staging = tmp_path / "staging"
    staging.mkdir()
    pkg_dir = tmp_path / "my_pkg"
    pkg_dir.mkdir()
    (pkg_dir / "main.py").write_text("print('hello')\n")
    (pkg_dir / "util.py").write_text("def helper(): pass\n")

    diff_data = {
        "source_file_count": 1,
        "staged_file_count": 2,
        "changes": [
            {"path": "main.py", "kind": "modified"},
            {"path": "util.py", "kind": "added"},
        ],
        "diff": "--- source/main.py\n+++ staged/main.py\n-print('old')\n+print('hello')\n",
    }
    (staging / "package-diff.json").write_text(json.dumps(diff_data))

    snapshot = {
        "main.py": "print('old')\n",
    }
    (staging / "source-snapshot.json").write_text(json.dumps(snapshot))

    return StagedChangeView(tmp_path, "my_pkg"), tmp_path


class _FakeCtx:
    """Minimal context for StagedChangeView tests."""

    def __init__(self, workdir: Path, facts: dict[str, Any] | None = None):
        self.workdir = workdir
        self.facts = facts or {}


def test_staged_diff_stat(tmp_path: Path):
    """StagedChangeView.diff_stat formats the changes list correctly."""
    view, base = _staged_fixture(tmp_path)
    ctx = _FakeCtx(base)
    stat = view.diff_stat(ctx)
    assert "2 files changed" in stat
    assert "1 modified" in stat
    assert "1 added" in stat


def test_staged_diff_text(tmp_path: Path):
    """StagedChangeView.diff_text returns the diff string from fixture data."""
    view, base = _staged_fixture(tmp_path)
    ctx = _FakeCtx(base)
    text = view.diff_text(ctx)
    assert "--- source/main.py" in text
    assert "+print('hello')" in text


def test_staged_files_returns_none(tmp_path: Path):
    """StagedChangeView.files returns None (no git worktree in create mode)."""
    view, base = _staged_fixture(tmp_path)
    assert view.files(base) is None


def test_staged_base_files(tmp_path: Path):
    """StagedChangeView.base_files returns keys from source-snapshot.json."""
    view, base = _staged_fixture(tmp_path)
    files = view.base_files(base, "deadbeef")
    assert files == ["main.py"]


def test_staged_checkout_for_probes(tmp_path: Path):
    """StagedChangeView.checkout_for_probes copies the staged package."""
    view, base = _staged_fixture(tmp_path)
    root = tmp_path / "scratch_root"
    root.mkdir()
    result = view.checkout_for_probes(base, root, "test", facts={})
    copy_path = Path(result["path"])
    assert copy_path.is_dir()
    assert (copy_path / "main.py").read_text() == "print('hello')\n"
    assert (copy_path / "util.py").read_text() == "def helper(): pass\n"


def test_staged_revert(tmp_path: Path):
    """StagedChangeView.revert restores a file from the source snapshot."""
    view, base = _staged_fixture(tmp_path)
    pkg_dir = base / "my_pkg"
    # Verify current content differs from snapshot
    assert (pkg_dir / "main.py").read_text() == "print('hello')\n"
    ctx = _FakeCtx(base)
    view.revert(ctx, "main.py")
    assert (pkg_dir / "main.py").read_text() == "print('old')\n"


def test_staged_revert_rejects_path_traversal(tmp_path: Path):
    """StagedChangeView.revert refuses snapshot keys that escape the package root."""
    view, base = _staged_fixture(tmp_path)
    # Inject a malicious key into the snapshot cache
    view._snapshot_cache = {"../escape.py": "malicious content"}
    ctx = _FakeCtx(base)
    with pytest.raises(ValueError, match="resolves outside the package root"):
        view.revert(ctx, "../escape.py")


def test_staged_diff_stat_non_list_changes(tmp_path: Path):
    """StagedChangeView.diff_stat handles a non-list changes value gracefully."""
    staging = tmp_path / "staging"
    staging.mkdir()
    diff_data = {"changes": "not a list"}
    (staging / "package-diff.json").write_text(json.dumps(diff_data))
    (staging / "source-snapshot.json").write_text("{}")
    (tmp_path / "pkg").mkdir()
    view = StagedChangeView(tmp_path, "pkg")
    stat = view.diff_stat(_FakeCtx(tmp_path))
    assert stat == "0 files changed"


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
