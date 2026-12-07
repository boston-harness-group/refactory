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
    _git(path, "config", "gc.auto", "0")
    _git(path, "config", "maintenance.auto", "false")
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


def test_an_absolute_core_worktree_does_not_reach_the_original(tmp_path):
    repo = _repo(tmp_path / "repo")
    _git(repo, "config", "core.worktree", str(repo))
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    knobs, _ = input_guard.copy([_inp(repo)], run_dir / "input-copies", run_dir=run_dir)
    copy = Path(knobs["target"])
    _git(copy, "rm", "-q", "money.py")

    assert (repo / "money.py").exists()
    assert not (copy / "money.py").exists()
    assert _git(copy, "rev-parse", "--show-toplevel") == str(copy.resolve())


def test_the_persons_linked_worktrees_are_not_registered_in_the_copy(tmp_path):
    repo = _repo(tmp_path / "repo")
    worktree = tmp_path / "wt"
    _git(repo, "worktree", "add", "-q", "-b", "feat", str(worktree))
    pointer = (worktree / ".git").read_text()
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    knobs, _ = input_guard.copy([_inp(repo)], run_dir / "input-copies", run_dir=run_dir)
    copy = Path(knobs["target"])

    assert not (copy / ".git" / "worktrees").exists()
    subprocess.run(["git", "worktree", "repair", str(worktree)], cwd=copy,
                   capture_output=True, text=True)
    _git(copy, "checkout", "-q", "feat")  # not "already used by worktree"
    assert (worktree / ".git").read_text() == pointer


def test_a_lock_left_in_the_original_does_not_block_commits_in_the_copy(tmp_path):
    repo = _repo(tmp_path / "repo")
    (repo / ".git" / "index.lock").write_text("")
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    knobs, _ = input_guard.copy([_inp(repo)], run_dir / "input-copies", run_dir=run_dir)
    copy = Path(knobs["target"])
    (copy / "money.py").write_text("changed\n")
    _git(copy, "commit", "-q", "-am", "works")

    assert (repo / ".git" / "index.lock").exists()


def test_a_read_only_input_copies_writable_and_recopies(tmp_path):
    src = tmp_path / "fixture"
    (src / "pkg").mkdir(parents=True)
    (src / "pkg" / "m.py").write_text("x = 1\n")
    single = tmp_path / "report.txt"
    single.write_text("bug\n")
    for p in (src / "pkg" / "m.py", src / "pkg", src, single):
        p.chmod(0o555 if p.is_dir() else 0o444)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    inputs = [_inp(src), input_guard.DeclaredInput(kind="knob", name="report", path=single)]
    try:
        input_guard.baseline(run_dir, inputs)
        knobs, _ = input_guard.copy(inputs, run_dir / "input-copies", run_dir=run_dir)
        copy = Path(knobs["target"])
        (copy / "pkg" / "m.py").write_text("x = 2\n")
        (copy / "new.txt").write_text("the mode writes in its copy\n")
        Path(knobs["report"]).write_text("notes\n")
        _git(copy, "init", "-q")
        # The next attempt deletes and remakes the copies.
        input_guard.copy(inputs, run_dir / "input-copies", run_dir=run_dir)
        input_guard.check(run_dir, inputs)
        assert (src / "pkg" / "m.py").stat().st_mode & 0o222 == 0
    finally:
        for p in (src, src / "pkg"):
            p.chmod(0o755)


def test_a_failure_after_the_clone_leaves_no_repository_and_no_scratch(tmp_path, monkeypatch):
    repo = _repo(tmp_path / "repo")
    worktree = tmp_path / "wt"
    _git(repo, "worktree", "add", "-q", "-b", "feat", str(worktree))
    warned: list[str] = []
    monkeypatch.setattr(target_guard, "warn", warned.append)

    def refuse(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(input_guard.shutil, "move", refuse)
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    knobs, _ = input_guard.copy([_inp(worktree)], run_dir / "input-copies", run_dir=run_dir)
    copy = Path(knobs["target"])

    assert (copy / "money.py").exists()
    assert not (copy / ".git").exists()
    assert not (run_dir / "input-copies" / "knob-target.git-clone").exists()
    assert len(warned) == 1 and "disk full" in warned[0]


def test_a_failure_after_the_repository_is_in_place_removes_it(tmp_path, monkeypatch):
    repo = _repo(tmp_path / "repo")
    worktree = tmp_path / "wt"
    _git(repo, "worktree", "add", "-q", "-b", "feat", str(worktree))
    monkeypatch.setattr(target_guard, "warn", lambda _m: None)
    real_run = subprocess.run

    def run(args, *a, **k):
        if list(args)[:2] == ["git", "reset"]:
            raise subprocess.CalledProcessError(1, args)
        return real_run(args, *a, **k)

    monkeypatch.setattr(input_guard.subprocess, "run", run)
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    knobs, _ = input_guard.copy([_inp(worktree)], run_dir / "input-copies", run_dir=run_dir)

    assert not (Path(knobs["target"]) / ".git").exists()


def _read_only(path: Path) -> None:
    for p in sorted(path.rglob("*"), reverse=True) + [path]:
        if not p.is_symlink():
            p.chmod(p.stat().st_mode & ~0o222)


def _writable(path: Path) -> None:
    for p in [path, *path.rglob("*")]:
        if not p.is_symlink():
            p.chmod(p.stat().st_mode | 0o200)


def test_a_read_only_repository_with_core_worktree_cannot_reach_the_original(tmp_path):
    repo = _repo(tmp_path / "repo")
    _git(repo, "config", "core.worktree", str(repo))
    _read_only(repo)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    try:
        knobs, _ = input_guard.copy([_inp(repo)], run_dir / "input-copies", run_dir=run_dir)
        copy = Path(knobs["target"])
        _git(copy, "rm", "-q", "money.py")
        assert (repo / "money.py").exists()
    finally:
        _writable(repo)


def test_a_read_only_linked_worktree_still_gets_a_repository(tmp_path, monkeypatch):
    repo = _repo(tmp_path / "repo")
    worktree = tmp_path / "wt"
    _git(repo, "worktree", "add", "-q", "-b", "feat", str(worktree))
    _read_only(worktree)
    warned: list[str] = []
    monkeypatch.setattr(target_guard, "warn", warned.append)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    try:
        knobs, _ = input_guard.copy([_inp(worktree)], run_dir / "input-copies", run_dir=run_dir)
        assert _git(Path(knobs["target"]), "symbolic-ref", "--short", "HEAD") == "feat"
        assert warned == []
    finally:
        _writable(worktree)


def test_a_stale_ref_lock_is_not_copied(tmp_path):
    repo = _repo(tmp_path / "repo")
    (repo / ".git" / "refs" / "heads" / "main.lock").write_text("")
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    knobs, _ = input_guard.copy([_inp(repo)], run_dir / "input-copies", run_dir=run_dir)
    copy = Path(knobs["target"])
    (copy / "money.py").write_text("changed\n")
    _git(copy, "commit", "-q", "-am", "moves main")


def test_an_unclearable_core_worktree_stops_the_copy(tmp_path, monkeypatch):
    repo = _repo(tmp_path / "repo")
    real_run = subprocess.run

    def run(args, *a, **k):
        if "--unset-all" in list(args):
            return subprocess.CompletedProcess(args, 4, "", "could not lock config file")
        return real_run(args, *a, **k)

    monkeypatch.setattr(input_guard.subprocess, "run", run)
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    with pytest.raises(input_guard.InputCopyFailed, match="core.worktree"):
        input_guard.copy([_inp(repo)], run_dir / "input-copies", run_dir=run_dir)


def test_after_a_failed_read_only_copy_the_next_attempt_still_copies(tmp_path):
    src = tmp_path / "src"
    (src / "sub").mkdir(parents=True)
    (src / "sub" / "ok.txt").write_text("ok\n")
    secret = src / "zz-unreadable.txt"
    secret.write_text("x\n")
    secret.chmod(0)
    _read_only(src)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    dest = run_dir / "input-copies"
    try:
        with pytest.raises(input_guard.InputCopyFailed):
            input_guard.copy([_inp(src)], dest, run_dir=run_dir)
        secret.chmod(0o444)
        knobs, _ = input_guard.copy([_inp(src)], dest, run_dir=run_dir)
        assert (Path(knobs["target"]) / "sub" / "ok.txt").read_text() == "ok\n"
    finally:
        _writable(src)


# ── the copies are checked too (C33) ────────────────────────────────────────────────


def test_a_read_only_look_at_a_copied_repository_is_no_write(tmp_path):
    """`git status`, `git log` and `git diff` rewrite git's own index, never its state:
    a mode that only reads the repository it was handed has written nothing."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (_repo(tmp_path / "repo") / "money.py").write_text("changed\n")
    input_guard.copy([_inp(tmp_path / "repo")], run_dir / "input-copies", run_dir=run_dir)
    before = input_guard.snapshot_copies(run_dir / "input-copies")
    copy = run_dir / "input-copies" / "knob-target"
    for args in (("status", "--porcelain"), ("log", "--oneline"), ("diff",)):
        _git(copy, *args)
    assert input_guard.copy_changes(before, input_guard.snapshot_copies(
        run_dir / "input-copies")) == []


def test_every_kind_of_write_into_a_copy_is_named(tmp_path):
    """C1/D1: `git init` in a plain folder, a commit, a chmod, an edit, an added and a
    removed file each show, by their path in the copies."""
    copies = tmp_path / "input-copies"
    plain = copies / "knob-target"
    plain.mkdir(parents=True)
    (plain / "a.py").write_text("a = 1\n")
    (plain / "b.py").write_text("b = 1\n")
    repo = _repo(copies / "knob-repo")
    before = input_guard.snapshot_copies(copies)
    assert "knob-repo/.git" in before and "knob-repo/.git/HEAD" in before

    _git(plain, "init", "-q")
    changes = input_guard.copy_changes(before, input_guard.snapshot_copies(copies))
    assert "added: knob-target/.git (a repository was created)" in changes

    before = input_guard.snapshot_copies(copies)
    (repo / "money.py").write_text("def split(total, n):\n    return total // n\n")
    _git(repo, "commit", "-q", "-am", "the mode commits in its input")
    (plain / "a.py").chmod(0o755)
    (plain / "b.py").unlink()
    (plain / "c.py").write_text("c = 1\n")
    changes = input_guard.copy_changes(before, input_guard.snapshot_copies(copies))
    assert "modified: knob-repo/money.py" in changes
    assert any(change.startswith("modified: knob-repo/.git/refs/heads/main")
               for change in changes), changes
    assert any(change.startswith("permissions changed: knob-target/a.py") for change in changes)
    assert "removed: knob-target/b.py" in changes and "added: knob-target/c.py" in changes
    assert "never write into its inputs" in str(input_guard.InputCopyChanged(changes))


def test_the_caches_a_read_only_run_leaves_are_no_write(tmp_path):
    """pytest in the copy writes `__pycache__`, `*.pyc` and `.pytest_cache`; mypy and ruff
    their caches. None of them is a write into the input."""
    copies = tmp_path / "input-copies"
    (copies / "knob-repo" / "pkg").mkdir(parents=True)
    (copies / "knob-repo" / "pkg" / "m.py").write_text("x = 1\n")
    before = input_guard.snapshot_copies(copies)
    for cache in ("pkg/__pycache__/m.cpython-312.pyc", ".pytest_cache/v/cache/lastfailed",
                  ".mypy_cache/3.12/m.json", ".ruff_cache/0.5/x", "pkg/stray.pyc"):
        path = copies / "knob-repo" / cache
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("cache")
    assert input_guard.copy_changes(before, input_guard.snapshot_copies(copies)) == []
    (copies / "knob-repo" / "pkg" / "new.py").write_text("y = 2\n")
    assert input_guard.copy_changes(before, input_guard.snapshot_copies(copies)) == [
        "added: knob-repo/pkg/new.py"]
