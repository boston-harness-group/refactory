"""C18 input protection for repository inputs: the protected copy stays a repository.

A create-mode smoke of a mode that takes a repository (a coding brief: write a test,
migrate an API, patch a defect) runs on a copy of it. Without ``.git`` the copy was a
plain folder, so the mode failed on it, and the build loop spent rounds working around
the copy (c1_1129_2130: "the target …/input-copies/knob-target is not a git repository").
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from refactory_dsh import input_guard, target_guard

_ID = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *_ID, *args], cwd=cwd, check=True, capture_output=True, text=True,
    ).stdout.strip()


def _repo(path: Path) -> Path:
    path.mkdir(parents=True)
    _git(path, "init", "-q", "-b", "main")
    (path / "money.py").write_text("def split(total, n):\n    return total / n\n")
    _git(path, "add", "-A")
    _git(path, "commit", "-q", "-m", "first")
    return path


def _inp(path: Path) -> input_guard.DeclaredInput:
    return input_guard.DeclaredInput(kind="knob", name="target", path=path.resolve())


def test_a_repository_input_is_copied_as_a_repository(tmp_path):
    repo = _repo(tmp_path / "repo")
    (repo / "money.py").write_text("def split(total, n):\n    return total // n\n")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    inputs = [_inp(repo)]
    input_guard.baseline(run_dir, inputs)
    knobs, _ = input_guard.copy(inputs, run_dir / "input-copies", run_dir=run_dir)
    copy = Path(knobs["target"])

    assert _git(copy, "rev-parse", "HEAD") == _git(repo, "rev-parse", "HEAD")
    assert _git(copy, "symbolic-ref", "--short", "HEAD") == "main"
    # The person's uncommitted change shows as a change in the copy too.
    assert _git(copy, "status", "--porcelain") == "M money.py"

    head = _git(repo, "rev-parse", "HEAD")
    _git(copy, "commit", "-q", "-am", "the mode commits in its copy")
    _git(repo, "status", "--porcelain")  # git rewrites .git/index: not damage
    assert _git(repo, "rev-parse", "HEAD") == head
    input_guard.check(run_dir, inputs)
    baseline = (run_dir / input_guard.BASELINE_FILE).read_text()
    assert "/.git/" not in baseline


def test_a_linked_worktree_input_gets_a_repository_of_its_own(tmp_path):
    repo = _repo(tmp_path / "repo")
    worktree = tmp_path / "wt"
    _git(repo, "worktree", "add", "-q", "-b", "feat", str(worktree))
    (worktree / "notes.txt").write_text("on feat\n")
    _git(worktree, "add", "-A")
    _git(worktree, "commit", "-q", "-m", "feat work")
    (worktree / "money.py").write_text("changed, not committed\n")
    feat = _git(repo, "rev-parse", "feat")
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    knobs, _ = input_guard.copy([_inp(worktree)], run_dir / "input-copies", run_dir=run_dir)
    copy = Path(knobs["target"])

    assert (copy / ".git").is_dir()
    assert _git(copy, "symbolic-ref", "--short", "HEAD") == "feat"
    assert _git(copy, "rev-parse", "HEAD") == feat
    assert _git(copy, "status", "--porcelain") == "M money.py"
    assert _git(copy, "remote") == ""  # nothing to push back into the person's checkout
    _git(copy, "commit", "-q", "-am", "the mode commits in its copy")
    assert _git(repo, "rev-parse", "feat") == feat
    assert _git(worktree, "status", "--porcelain") == "M money.py"
    assert not (run_dir / "input-copies" / "knob-target.git-clone").exists()


def test_a_worktree_git_cannot_read_is_copied_as_a_folder_with_a_warning(tmp_path, monkeypatch):
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "a.py").write_text("x = 1\n")
    (broken / ".git").write_text(f"gitdir: {tmp_path / 'gone' / 'worktrees' / 'broken'}\n")
    warned: list[str] = []
    monkeypatch.setattr(target_guard, "warn", warned.append)
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    knobs, _ = input_guard.copy([_inp(broken)], run_dir / "input-copies", run_dir=run_dir)
    copy = Path(knobs["target"])

    assert (copy / "a.py").read_text() == "x = 1\n"
    assert not (copy / ".git").exists()
    assert len(warned) == 1 and "linked git worktree" in warned[0]


@pytest.mark.parametrize(
    ("pointer", "inside"),
    [
        ("gitdir: ../.git/modules/lib", True),   # a submodule: points into the copy
        ("gitdir: ../../elsewhere/.git", False),  # relative, but out of the input
        ("ABSOLUTE", False),                      # absolute: points at the original
    ],
)
def test_only_a_git_pointer_that_stays_inside_the_input_is_copied(tmp_path, pointer, inside):
    root = tmp_path / "proj"
    (root / ".git" / "modules" / "lib").mkdir(parents=True)
    (root / "lib").mkdir()
    if pointer == "ABSOLUTE":
        pointer = f"gitdir: {root / '.git' / 'modules' / 'lib'}"
    (root / "lib" / ".git").write_text(pointer + "\n")
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    knobs, _ = input_guard.copy([_inp(root)], run_dir / "input-copies", run_dir=run_dir)

    assert (Path(knobs["target"]) / "lib" / ".git").exists() is inside
