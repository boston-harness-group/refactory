"""Unit tests for the ``ChangeView`` protocol and both implementations.

``StagedChangeView`` is tested against the real create-mode layout
(``<run_dir>/staging/`` for JSON, ``<run_dir>/.factory-staging/.factory/packages/<name>``
for the package, ``source-baseline`` for the untouched copy).
``WorktreeChangeView`` is tested for protocol conformance and for the
view-internal fallback when no worktree is found.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh.change_view import ChangeView, StagedChangeView, WorktreeChangeView


# ── protocol conformance ──────────────────────────────────────────────────


def test_worktree_view_protocol_conformance():
    """WorktreeChangeView satisfies the ChangeView runtime_checkable protocol."""
    assert isinstance(WorktreeChangeView(), ChangeView)


def test_staged_view_protocol_conformance():
    """StagedChangeView satisfies the ChangeView protocol."""
    view = StagedChangeView(Path("/tmp/fake"), Path("/tmp/fake/pkg"))
    assert isinstance(view, ChangeView)


# ── StagedChangeView ──────────────────────────────────────────────────────


def _staged_fixture(tmp_path: Path) -> tuple[StagedChangeView, Path]:
    """Create the real create-mode layout and return (view, run_dir).

    Layout mirrors ``create_ops.prepare_create``:
    - ``<run_dir>/staging/package-diff.json``
    - ``<run_dir>/staging/source-snapshot.json``
    - ``<run_dir>/.factory-staging/.factory/packages/my_pkg/`` (staged package)
    - ``<run_dir>/.factory-staging/source-baseline/`` (untouched baseline)
    """
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    # Staging JSON directory
    staging = run_dir / "staging"
    staging.mkdir()

    # Package root (the real path create uses)
    pkg_root = run_dir / ".factory-staging" / ".factory" / "packages" / "my_pkg"
    pkg_root.mkdir(parents=True)
    (pkg_root / "main.py").write_text("print('hello')\n")
    (pkg_root / "util.py").write_text("def helper(): pass\n")

    # Baseline (untouched source copy, sibling of .factory)
    baseline = run_dir / ".factory-staging" / "source-baseline"
    baseline.mkdir(parents=True)
    (baseline / "main.py").write_text("print('old')\n")
    # binary file in baseline (a .png placeholder)
    (baseline / "icon.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    diff_data = {
        "source_file_count": 2,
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
        "icon.png": None,  # binary — None in snapshot
    }
    (staging / "source-snapshot.json").write_text(json.dumps(snapshot))

    return StagedChangeView(run_dir, pkg_root), run_dir


class _FakeCtx:
    """Minimal context for StagedChangeView tests."""

    def __init__(self, workdir: Path, facts: dict[str, Any] | None = None):
        self.workdir = workdir
        self.facts = facts or {}


def test_staged_diff_stat(tmp_path: Path):
    """StagedChangeView.diff_stat formats the changes list correctly."""
    view, run_dir = _staged_fixture(tmp_path)
    ctx = _FakeCtx(run_dir)
    stat = view.diff_stat(ctx)
    assert "2 files changed" in stat
    assert "1 modified" in stat
    assert "1 added" in stat


def test_staged_diff_text(tmp_path: Path):
    """StagedChangeView.diff_text returns the diff string from fixture data."""
    view, run_dir = _staged_fixture(tmp_path)
    ctx = _FakeCtx(run_dir)
    text = view.diff_text(ctx)
    assert "--- source/main.py" in text
    assert "+print('hello')" in text


def test_staged_files_returns_none(tmp_path: Path):
    """StagedChangeView.files returns None (no git worktree in create mode)."""
    view, run_dir = _staged_fixture(tmp_path)
    assert view.files(run_dir) is None


def test_staged_base_files(tmp_path: Path):
    """StagedChangeView.base_files returns keys from source-snapshot.json."""
    view, run_dir = _staged_fixture(tmp_path)
    files = view.base_files(run_dir, "deadbeef")
    assert sorted(files) == ["icon.png", "main.py"]


def test_staged_checkout_for_probes(tmp_path: Path):
    """StagedChangeView.checkout_for_probes copies the staged package by label."""
    view, run_dir = _staged_fixture(tmp_path)
    root = tmp_path / "scratch_root"
    root.mkdir()
    result = view.checkout_for_probes(run_dir, root, "test_probe", facts={})
    copy_path = Path(result["path"])
    assert copy_path.name == "test_probe"
    assert copy_path.is_dir()
    assert (copy_path / "main.py").read_text() == "print('hello')\n"
    assert (copy_path / "util.py").read_text() == "def helper(): pass\n"


def test_staged_revert_text_file(tmp_path: Path):
    """StagedChangeView.revert restores a text file from the baseline."""
    view, run_dir = _staged_fixture(tmp_path)
    pkg_root = run_dir / ".factory-staging" / ".factory" / "packages" / "my_pkg"
    assert (pkg_root / "main.py").read_text() == "print('hello')\n"
    ctx = _FakeCtx(run_dir)
    view.revert(ctx, "main.py")
    assert (pkg_root / "main.py").read_text() == "print('old')\n"


def test_staged_revert_binary_file(tmp_path: Path):
    """StagedChangeView.revert restores a binary file from the baseline."""
    view, run_dir = _staged_fixture(tmp_path)
    pkg_root = run_dir / ".factory-staging" / ".factory" / "packages" / "my_pkg"
    # The staged package has no icon.png (it was not carried over)
    assert not (pkg_root / "icon.png").exists()
    ctx = _FakeCtx(run_dir)
    view.revert(ctx, "icon.png")
    assert (pkg_root / "icon.png").read_bytes() == b"\x89PNG\r\n\x1a\n"


def test_staged_revert_added_file(tmp_path: Path):
    """StagedChangeView.revert removes a file the run added (not in baseline)."""
    view, run_dir = _staged_fixture(tmp_path)
    pkg_root = run_dir / ".factory-staging" / ".factory" / "packages" / "my_pkg"
    assert (pkg_root / "util.py").exists()
    ctx = _FakeCtx(run_dir)
    view.revert(ctx, "util.py")
    assert not (pkg_root / "util.py").exists()


def test_staged_revert_deleted_file(tmp_path: Path):
    """StagedChangeView.revert restores a file the run deleted."""
    view, run_dir = _staged_fixture(tmp_path)
    pkg_root = run_dir / ".factory-staging" / ".factory" / "packages" / "my_pkg"
    # Simulate the run deleting main.py
    (pkg_root / "main.py").unlink()
    assert not (pkg_root / "main.py").exists()
    ctx = _FakeCtx(run_dir)
    view.revert(ctx, "main.py")
    assert (pkg_root / "main.py").read_text() == "print('old')\n"


def test_staged_revert_rejects_path_traversal(tmp_path: Path):
    """StagedChangeView.revert refuses sites that escape the package root."""
    view, run_dir = _staged_fixture(tmp_path)
    ctx = _FakeCtx(run_dir)
    with pytest.raises(ValueError, match="resolves outside the package root"):
        view.revert(ctx, "../escape.py")


def test_staged_revert_symlink_unlinked_before_copy(tmp_path: Path):
    """StagedChangeView.revert unlinks a symlink before copying from baseline."""
    view, run_dir = _staged_fixture(tmp_path)
    pkg_root = run_dir / ".factory-staging" / ".factory" / "packages" / "my_pkg"
    target = pkg_root / "main.py"
    target.unlink()
    target.symlink_to("/dev/null")
    assert target.is_symlink()
    ctx = _FakeCtx(run_dir)
    view.revert(ctx, "main.py")
    assert not target.is_symlink()
    assert target.read_text() == "print('old')\n"


def test_staged_revert_directory_raises(tmp_path: Path):
    """StagedChangeView.revert raises ValueError for a directory site."""
    view, run_dir = _staged_fixture(tmp_path)
    pkg_root = run_dir / ".factory-staging" / ".factory" / "packages" / "my_pkg"
    (pkg_root / "subdir").mkdir()
    ctx = _FakeCtx(run_dir)
    with pytest.raises(ValueError, match="is a directory"):
        view.revert(ctx, "subdir")


def test_staged_diff_stat_non_list_changes(tmp_path: Path):
    """StagedChangeView.diff_stat handles a non-list changes value gracefully."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    staging = run_dir / "staging"
    staging.mkdir()
    diff_data = {"changes": "not a list"}
    (staging / "package-diff.json").write_text(json.dumps(diff_data))
    (staging / "source-snapshot.json").write_text("{}")
    pkg_root = run_dir / ".factory-staging" / ".factory" / "packages" / "pkg"
    pkg_root.mkdir(parents=True)
    view = StagedChangeView(run_dir, pkg_root)
    stat = view.diff_stat(_FakeCtx(run_dir))
    assert stat == "0 files changed"


def test_staged_diff_stat_non_dict_entries(tmp_path: Path):
    """StagedChangeView.diff_stat skips non-dict entries in the changes list."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    staging = run_dir / "staging"
    staging.mkdir()
    diff_data = {"changes": ["not a dict", {"path": "a.py", "kind": "added"}]}
    (staging / "package-diff.json").write_text(json.dumps(diff_data))
    (staging / "source-snapshot.json").write_text("{}")
    pkg_root = run_dir / ".factory-staging" / ".factory" / "packages" / "pkg"
    pkg_root.mkdir(parents=True)
    view = StagedChangeView(run_dir, pkg_root)
    stat = view.diff_stat(_FakeCtx(run_dir))
    assert "1 files changed" in stat
    assert "1 added" in stat


def test_staged_diff_stat_missing_package_diff(tmp_path: Path):
    """StagedChangeView.diff_stat reports 'no staging diff recorded' when file is missing."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    staging = run_dir / "staging"
    staging.mkdir()
    (staging / "source-snapshot.json").write_text("{}")
    pkg_root = run_dir / ".factory-staging" / ".factory" / "packages" / "pkg"
    pkg_root.mkdir(parents=True)
    view = StagedChangeView(run_dir, pkg_root)
    stat = view.diff_stat(_FakeCtx(run_dir))
    assert stat == "no staging diff recorded"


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
