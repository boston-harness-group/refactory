"""A plain folder as the target of a repository-changing run (C31).

`repo_change` snapshots a folder that no git repository holds into the run, branches
from the snapshot, and gives the change back as a patch and files; the person's folder
is only read. A folder inside a repository stays refused, and a real repository works
as before. fix_pack (`repo_change`'s example) and design (which delivers) are run end
to end: a fake model answers; the folders, git, the worktrees and the check are real.
"""

from __future__ import annotations

import json
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

from refactory_dsh import projects, registry, repo_change, target_guard, target_snapshot
from refactory_dsh.design import DesignMode
from refactory_dsh.paths import REPO_ROOT
from tests_support import (DESIGN_DOC_ANSWER, PITFALLS_ANSWER, RESEARCH_ANSWER, REVIEW_ANSWERS,
                           VERIFICATION_ANSWER, FakeModel, git, git_repo, render)

CHECK = 'python -c "from app import answer; assert answer() == 42, answer()"'
FIX = (f"===EDIT: app.py===\n{repo_change.SEARCH}\n    return 41\n{repo_change.DIVIDER}\n"
       f"    return 42\n{repo_change.REPLACE}\n===FILE: notes/added.txt===\nnew\n===DELETE: old.txt===\n")


def _listing(root: Path) -> dict[str, tuple[int, bytes | None]]:
    """Every entry under ``root`` with its permissions and bytes: what "untouched" means."""
    found: dict[str, tuple[int, bytes | None]] = {".": (stat.S_IMODE(root.lstat().st_mode), None)}
    for path in sorted(root.rglob("*")):
        mode = path.lstat().st_mode
        found[str(path.relative_to(root))] = (stat.S_IMODE(mode), path.read_bytes() if path.is_file() else None)
    return found


@pytest.fixture
def folder(tmp_path):
    """A person's plain folder, read-only all through, whose check fails by one."""
    root = tmp_path / "folder"
    (root / "pkg").mkdir(parents=True)
    (root / "app.py").write_text("def answer():\n    return 41\n")
    (root / "old.txt").write_text("to delete\n")
    (root / "pkg" / "data.bin").write_bytes(bytes(range(256)))
    for path in [*root.rglob("*"), root]:
        path.chmod(path.stat().st_mode & ~0o222)
    yield root
    for path in [root, *root.rglob("*")]:
        path.chmod(path.stat().st_mode | stat.S_IWUSR)


def _fix_pack(workdir: Path, target: Path, *emits: str):
    mode = registry.resolve(REPO_ROOT, "fix_pack/make_pass")[1]()
    return mode.run(workdir, model=FakeModel([*emits, VERIFICATION_ANSWER]),
                    task={"check": CHECK, "target": str(target)})


def test_a_plain_read_only_folder_is_changed_through_a_snapshot_and_left_as_it_was(folder, tmp_path):
    before = _listing(folder)
    result = _fix_pack(tmp_path / "run", folder, FIX)
    assert result.exit_ok, result.error
    assert _listing(folder) == before, "the person's folder is byte-identical, permissions too"
    assert not (folder / ".git").exists()

    payload = json.loads((tmp_path / "run" / "result.json").read_text())
    snapshot = (tmp_path / "run" / target_snapshot.SNAPSHOTS / "folder").resolve()
    assert (payload["target"], payload["snapshot_of"]) == (str(snapshot), str(folder.resolve()))
    assert result.facts["target_snapshot_of"] == str(folder.resolve())
    assert git(snapshot, "show", f"{payload['branch']}:app.py") == "def answer():\n    return 42"
    assert payload["base"] == git(snapshot, "rev-parse", "main")
    assert git(snapshot, "log", "-1", "--format=%an <%ae>", "main") == "Refactory <refactory@localhost>"
    # The guard watched the person's folder, so a step that wrote there would be refused.
    guarded = json.loads((tmp_path / "run" / target_guard.RECORD).read_text())
    assert guarded["root"] == str(folder.resolve())
    assert projects.load()["projects"] == [], "a snapshot is the run's scratch, no project"

    # The change comes back as files and a patch that applies to a fresh copy of the folder.
    files = Path(payload["result_files"])
    assert (files / "app.py").read_text() == "def answer():\n    return 42\n"
    assert (files / "notes" / "added.txt").read_text() == "new\n"
    assert payload["deleted"] == ["old.txt"] and not (files / "old.txt").exists()
    assert "git apply" in payload["apply"] and str(folder.resolve()) in payload["apply"]
    fresh = tmp_path / "fresh"
    shutil.copytree(folder, fresh)
    for path in [fresh, *fresh.rglob("*")]:
        path.chmod(path.stat().st_mode | stat.S_IWUSR)
    subprocess.run(["git", "apply", payload["patch"]], cwd=fresh, check=True, capture_output=True)
    assert (fresh / "app.py").read_text() == "def answer():\n    return 42\n"
    assert (fresh / "notes" / "added.txt").read_text() == "new\n" and not (fresh / "old.txt").exists()
    assert (fresh / "pkg" / "data.bin").read_bytes() == bytes(range(256))


def test_a_redo_of_prepare_keeps_the_snapshot_and_its_commit(tmp_path):
    """The run's base never moves: a file the person adds after prepare is not in a redo's snapshot."""
    root = tmp_path / "folder"
    root.mkdir()
    (root / "app.py").write_text("x = 1\n")
    run = tmp_path / "run"
    first = target_snapshot.snapshot(root, run)
    commit = git(first, "rev-parse", "HEAD")
    (root / "later.py").write_text("y = 2\n")
    again = target_snapshot.snapshot(root, run)
    assert (again, git(again, "rev-parse", "HEAD")) == (first, commit)
    assert git(again, "ls-files").splitlines() == ["app.py"]
    assert target_snapshot.snapshot_of(first) == root.resolve()


def test_a_nested_repository_and_the_run_folder_inside_the_target(tmp_path):
    """A nested repository's files are snapshotted as files; a run inside its target is not copied."""
    root = tmp_path / "folder"
    git_repo(root / "vendor" / "lib")
    (root / "app.py").write_text("x = 1\n")
    run = root / ".runs" / "run"
    run.mkdir(parents=True)
    (run / "big.log").write_text("the run's own\n")
    assert target_snapshot.is_plain_folder(root)
    snapshot = target_snapshot.snapshot(root, run)
    tracked = git(snapshot, "ls-files").splitlines()
    assert "vendor/lib/app.py" in tracked and "app.py" in tracked
    assert not any(path.startswith(".runs/") for path in tracked)
    assert (root / "vendor" / "lib" / ".git").is_dir()


def test_a_folder_inside_a_repository_is_still_refused(tmp_path):
    repo = git_repo(tmp_path / "repo")
    (repo / "sub").mkdir()
    (repo / "sub" / "app.py").write_text("def answer():\n    return 41\n")
    assert not target_snapshot.is_plain_folder(repo / "sub")
    with pytest.MonkeyPatch.context() as patch:
        # A repository git will not open from here is still a repository, not a plain folder.
        patch.setenv("GIT_CEILING_DIRECTORIES", str(repo))
        assert not target_snapshot.is_plain_folder(repo / "sub")
    result = _fix_pack(tmp_path / "run", repo / "sub", FIX)
    assert not result.exit_ok
    assert f"pass its root, {repo.resolve()}" in str(result.error)
    assert not (tmp_path / "run" / target_snapshot.SNAPSHOTS).exists()


def test_a_real_repository_works_as_before(tmp_path):
    repo = git_repo(tmp_path / "repo")
    (repo / "app.py").write_text("def answer():\n    return 41\n")
    (repo / "old.txt").write_text("to delete\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "off by one")
    head = git(repo, "rev-parse", "HEAD")
    result = _fix_pack(tmp_path / "run", repo, FIX)
    assert result.exit_ok, result.error
    payload = json.loads((tmp_path / "run" / "result.json").read_text())
    assert (payload["target"], payload["base"]) == (str(repo.resolve()), head)
    assert "snapshot_of" not in payload and "target_snapshot_of" not in result.facts
    assert not (tmp_path / "run" / target_snapshot.SNAPSHOTS).exists()
    assert not (tmp_path / "run" / target_snapshot.RESULT).exists()
    assert target_snapshot.snapshot_of(repo) is None
    guarded = json.loads((tmp_path / "run" / target_guard.RECORD).read_text())
    assert guarded["root"] == str(repo.resolve())


def test_a_base_with_a_plain_folder_is_refused(folder, tmp_path):
    mode = registry.resolve(REPO_ROOT, "fix_pack/make_pass")[1]()
    result = mode.run(tmp_path / "run", model=FakeModel([FIX, VERIFICATION_ANSWER]),
                      task={"check": CHECK, "target": str(folder), "base": "main"})
    assert not result.exit_ok
    assert "is a plain folder with no commits" in str(result.error)


@pytest.mark.usefixtures("fake_gh")
def test_design_on_a_plain_folder_opens_no_pull_request_and_returns_a_patch(fake_gh, tmp_path):
    """Logged in, a repository with a remote would get a pull request; a snapshot gets none."""
    (fake_gh / "login").write_text("someone\n")
    root = tmp_path / "folder"
    root.mkdir()
    (root / "README.md").write_text("a folder\n")
    root.chmod(0o555)
    before = _listing(root)
    try:
        answers = [RESEARCH_ANSWER, PITFALLS_ANSWER, "perspectives", "one plan", DESIGN_DOC_ANSWER,
                   render({"tool.py": "print('built')\n"}),
                   *REVIEW_ANSWERS[:3], VERIFICATION_ANSWER, REVIEW_ANSWERS[3]]
        result = DesignMode().run(tmp_path / "run", model=FakeModel(answers), verdicts={"gate_strategy": "proceed"},
                                  task={"name": "folder_tool", "brief": "a tool", "check": "python tool.py",
                                        "target": str(root)})
        assert result.exit_ok, result.error
        assert _listing(root) == before and not (root / ".git").exists()
    finally:
        root.chmod(0o755)
    plan = result.facts["delivery_plan"]
    assert plan["action"] == "none" and "plain folder" in plan["why"]
    report = json.loads((tmp_path / "run" / "design.json").read_text())
    assert report["delivery"]["status"] == "kept local" and "plain folder" in report["delivery"]["why"]
    assert report["delivery"]["finish"] == [
        f"cd {root.resolve()} && git apply {(tmp_path / 'run' / 'result' / 'changes.patch').resolve()}"]
    assert (Path(report["result_files"]) / "tool.py").read_text() == "print('built')\n"
    assert "+print('built')" in Path(report["patch"]).read_text()
    assert not [*fake_gh.rglob("*.pulls.json"), *fake_gh.rglob("*.git")], "nothing was pushed or opened"


def test_the_delivery_announced_up_front_for_a_plain_folder_is_no_pull_request(tmp_path):
    """An unattended design run says what it will deliver before it starts (`delivery.announce`)."""
    from refactory_dsh import delivery

    root = tmp_path / "folder"
    root.mkdir()
    planned = delivery.preview(target=str(root), name="x", base="", refine="", enabled=True)
    assert planned["action"] == "none" and "plain folder" in planned["summary"]
    assert not (root / ".git").exists()
