"""Tests for the script import probe in _prepare_attempt.

The probe catches scripts whose top-level imports resolve from the repo root
but not from the script's own directory — the mismatch between ``python -c``
(cwd on sys.path) and ``python path/to/script.py`` (script dir on sys.path).
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest


@dataclass
class _FakeWorktree:
    path: str
    branch: str
    base: str
    head: str
    target: str
    run: str


class _Ctx:
    def __init__(self, workdir: Path, wt: _FakeWorktree) -> None:
        self.workdir = workdir
        self._wt = wt

    def set_fact(self, name: str, value: object) -> None:
        pass


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True, text=True, check=True,
        env={"GIT_AUTHOR_NAME": "test", "GIT_AUTHOR_EMAIL": "t@t",
             "GIT_COMMITTER_NAME": "test", "GIT_COMMITTER_EMAIL": "t@t",
             "HOME": str(repo.parent), "PATH": "/usr/bin:/bin"},
    )
    return result.stdout.strip()


def _make_repo(tmp_path: Path) -> tuple[Path, str]:
    """Create a git repo with a ``mylib/`` package at the root and return (repo, base_sha)."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "test")
    (repo / "mylib").mkdir()
    (repo / "mylib" / "__init__.py").write_text("VALUE = 42\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "init")
    base = _git(repo, "rev-parse", "HEAD")
    return repo, base


def test_broken_import_is_caught(tmp_path, monkeypatch):
    """A check script that imports a repo-root module without fixing sys.path
    is caught by the probe, with a message naming the file and line."""
    repo, base = _make_repo(tmp_path)

    (repo / "checks").mkdir()
    (repo / "checks" / "check_defect.py").write_text(
        "import mylib\n"
        "print(mylib.VALUE)\n"
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "add check")
    head = _git(repo, "rev-parse", "HEAD")

    run = tmp_path / "run"
    run.mkdir()
    wt = _FakeWorktree(path=str(repo), branch="test", base=base, head=head,
                       target=str(repo), run=str(run))

    from refactory_dsh import worktree
    monkeypatch.setattr(worktree, "recorded", lambda _run: wt)
    ctx = _Ctx(run, wt)

    from refactory_dsh.design_ops import _script_import_probe

    result = _script_import_probe(ctx)
    assert result is not None
    assert "checks/check_defect.py:1" in result
    assert "mylib" in result
    assert "sys.path" in result


def test_test_files_are_skipped(tmp_path, monkeypatch):
    """Test files in tests/ are run by pytest (which manages sys.path), not as
    standalone scripts — the probe must not flag them."""
    repo, base = _make_repo(tmp_path)

    (repo / "tests").mkdir()
    (repo / "tests" / "test_pin.py").write_text(
        "import mylib\n"
        "def test_it():\n"
        "    assert mylib.VALUE == 42\n"
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "add test")
    head = _git(repo, "rev-parse", "HEAD")

    run = tmp_path / "run"
    run.mkdir()
    wt = _FakeWorktree(path=str(repo), branch="test", base=base, head=head,
                       target=str(repo), run=str(run))

    from refactory_dsh import worktree
    monkeypatch.setattr(worktree, "recorded", lambda _run: wt)
    ctx = _Ctx(run, wt)

    from refactory_dsh.design_ops import _script_import_probe

    result = _script_import_probe(ctx)
    assert result is None


def test_correct_script_passes(tmp_path, monkeypatch):
    """A check script that explicitly adds the repo root to sys.path passes."""
    repo, base = _make_repo(tmp_path)

    (repo / "checks").mkdir()
    (repo / "checks" / "check_defect.py").write_text(
        "import os, sys\n"
        "sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))\n"
        "import mylib\n"
        "print(mylib.VALUE)\n"
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "add check")
    head = _git(repo, "rev-parse", "HEAD")

    run = tmp_path / "run"
    run.mkdir()
    wt = _FakeWorktree(path=str(repo), branch="test", base=base, head=head,
                       target=str(repo), run=str(run))

    from refactory_dsh import worktree
    monkeypatch.setattr(worktree, "recorded", lambda _run: wt)
    ctx = _Ctx(run, wt)

    from refactory_dsh.design_ops import _script_import_probe

    result = _script_import_probe(ctx)
    assert result is None


def test_root_level_script_is_not_probed(tmp_path, monkeypatch):
    """A script at the repo root has the repo root on sys.path; no probe needed."""
    repo, base = _make_repo(tmp_path)

    (repo / "check_defect.py").write_text(
        "import mylib\n"
        "print(mylib.VALUE)\n"
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "add check")
    head = _git(repo, "rev-parse", "HEAD")

    run = tmp_path / "run"
    run.mkdir()
    wt = _FakeWorktree(path=str(repo), branch="test", base=base, head=head,
                       target=str(repo), run=str(run))

    from refactory_dsh import worktree
    monkeypatch.setattr(worktree, "recorded", lambda _run: wt)
    ctx = _Ctx(run, wt)

    from refactory_dsh.design_ops import _script_import_probe

    result = _script_import_probe(ctx)
    assert result is None


def test_stdlib_imports_are_ignored(tmp_path, monkeypatch):
    """Imports of standard library modules are not flagged."""
    repo, base = _make_repo(tmp_path)

    (repo / "checks").mkdir()
    (repo / "checks" / "check_defect.py").write_text(
        "import os\n"
        "import json\n"
        "import sys\n"
        "print('ok')\n"
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "add check")
    head = _git(repo, "rev-parse", "HEAD")

    run = tmp_path / "run"
    run.mkdir()
    wt = _FakeWorktree(path=str(repo), branch="test", base=base, head=head,
                       target=str(repo), run=str(run))

    from refactory_dsh import worktree
    monkeypatch.setattr(worktree, "recorded", lambda _run: wt)
    ctx = _Ctx(run, wt)

    from refactory_dsh.design_ops import _script_import_probe

    result = _script_import_probe(ctx)
    assert result is None


def test_from_import_is_caught(tmp_path, monkeypatch):
    """``from mylib import VALUE`` is caught the same way as ``import mylib``."""
    repo, base = _make_repo(tmp_path)

    (repo / "checks").mkdir()
    (repo / "checks" / "check_defect.py").write_text(
        "from mylib import VALUE\n"
        "print(VALUE)\n"
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "add check")
    head = _git(repo, "rev-parse", "HEAD")

    run = tmp_path / "run"
    run.mkdir()
    wt = _FakeWorktree(path=str(repo), branch="test", base=base, head=head,
                       target=str(repo), run=str(run))

    from refactory_dsh import worktree
    monkeypatch.setattr(worktree, "recorded", lambda _run: wt)
    ctx = _Ctx(run, wt)

    from refactory_dsh.design_ops import _script_import_probe

    result = _script_import_probe(ctx)
    assert result is not None
    assert "checks/check_defect.py:1" in result
    assert "mylib" in result
