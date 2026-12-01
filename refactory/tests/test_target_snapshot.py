"""A plain folder as the target of a repository-changing run (C31).

`repo_change` snapshots a folder that no git repository holds into the run, branches
from the snapshot, and gives the change back as a patch and files; the person's folder
is only read. A folder inside a repository stays refused, and a real repository works
as before. fix_pack (`repo_change`'s example) and design (which delivers) are run end
to end: a fake model answers; the folders, git, the worktrees and the check are real.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

from refactory_dsh import projects, registry, repo_change, target_guard, target_snapshot, worktree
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
    (tmp_path / "outside.cfg").write_text("not the folder's\n")
    (root / "shared.cfg").symlink_to(tmp_path / "outside.cfg")
    for path in [*root.rglob("*"), root]:
        if not path.is_symlink():
            path.chmod(path.stat().st_mode & ~0o222)
    yield root
    for path in [root, *root.rglob("*")]:
        if not path.is_symlink():
            path.chmod(path.stat().st_mode | stat.S_IWUSR)


def _fix_pack(workdir: Path, target: Path, *emits: str, model: FakeModel | None = None, **task):
    mode = registry.resolve(REPO_ROOT, "fix_pack/make_pass")[1]()
    return mode.run(workdir, model=model or FakeModel([*emits, VERIFICATION_ANSWER]),
                    task={"check": CHECK, "target": str(target), **task})


def test_a_plain_read_only_folder_is_changed_through_a_snapshot_and_left_as_it_was(folder, tmp_path):
    before = _listing(folder)
    model = FakeModel([FIX, VERIFICATION_ANSWER])
    result = _fix_pack(tmp_path / "run", folder, model=model)
    assert result.exit_ok, result.error
    assert _listing(folder) == before, "the person's folder is byte-identical, permissions too"
    assert not (folder / ".git").exists()

    payload = json.loads((tmp_path / "run" / "result.json").read_text())
    snapshot = (tmp_path / "run" / target_snapshot.SNAPSHOTS / "folder").resolve()
    assert (payload["target"], payload["snapshot_of"]) == (str(snapshot), str(folder.resolve()))
    # The run's ops see only the snapshot: no fact names the person's folder.
    assert "target_snapshot_of" not in result.facts and result.facts["target"] == str(snapshot)
    assert str(folder.resolve()) not in model.prompts[0]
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
    # A link out of the folder is never followed: left out, and named to emit and in the report.
    assert payload["left_out_links"] == ["shared.cfg"] and "shared.cfg" in payload["apply"]
    assert [(e["what"], e["count"], e["paths"]) for e in payload["skipped"]] == [("link_out", 1, ["shared.cfg"])]
    assert not (snapshot / "shared.cfg").exists() and not (snapshot / "shared.cfg").is_symlink()
    assert "not in the snapshot: shared.cfg" in model.prompts[0]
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


def test_with_branch_in_target_a_real_repository_works_as_before(tmp_path):
    """The opt-in (C40): the run's branch and worktree are made in the repository itself."""
    repo = git_repo(tmp_path / "repo")
    (repo / "app.py").write_text("def answer():\n    return 41\n")
    (repo / "old.txt").write_text("to delete\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "off by one")
    head = git(repo, "rev-parse", "HEAD")
    result = _fix_pack(tmp_path / "run", repo, FIX, branch_in_target=True)
    assert result.exit_ok, result.error
    payload = json.loads((tmp_path / "run" / "result.json").read_text())
    assert (payload["target"], payload["base"]) == (str(repo.resolve()), head)
    assert git(repo, "branch", "--list", payload["branch"]).strip(), "the branch is in the repository"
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
                   *REVIEW_ANSWERS[:2], VERIFICATION_ANSWER, REVIEW_ANSWERS[2]]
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


def test_git_location_variables_never_point_the_snapshot_at_the_folder(tmp_path, monkeypatch):
    """Inside a git hook git sets GIT_DIR and GIT_INDEX_FILE; they must not reach the folder."""
    root = tmp_path / "folder"
    root.mkdir()
    (root / "app.py").write_text("x = 1\n")
    before = _listing(root)
    monkeypatch.setenv("GIT_DIR", str(root / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(root))
    monkeypatch.setenv("GIT_INDEX_FILE", str(root / "index"))
    assert target_snapshot.is_plain_folder(root)
    snapshot = target_snapshot.snapshot(root, tmp_path / "run")
    monkeypatch.delenv("GIT_DIR")
    monkeypatch.delenv("GIT_WORK_TREE")
    monkeypatch.delenv("GIT_INDEX_FILE")
    assert _listing(root) == before and not (root / ".git").exists()
    assert git(snapshot, "ls-files").splitlines() == ["app.py"]


def test_files_a_gitignore_names_are_in_the_snapshot(tmp_path):
    """A plain folder's .gitignore means nothing; a check may read what it names."""
    root = tmp_path / "folder"
    (root / "data").mkdir(parents=True)
    (root / ".gitignore").write_text("data/\n.env\n")
    (root / "data" / "input.csv").write_text("a,b\n1,2\n")
    (root / ".env").write_text("TOKEN=x\n")
    snapshot = target_snapshot.snapshot(root, tmp_path / "run")
    assert set(git(snapshot, "ls-files").splitlines()) == {".gitignore", ".env", "data/input.csv"}


def test_links_inside_the_folder_stay_links_and_links_out_of_it_are_left_out(tmp_path):
    root = tmp_path / "folder"
    (root / "conf").mkdir(parents=True)
    (root / "app.py").write_text("x = 1\n")
    (root / "conf" / "rel.py").symlink_to("../app.py")
    (root / "abs.py").symlink_to(root / "app.py")
    (root / "out.txt").symlink_to(tmp_path / "elsewhere.txt")
    (tmp_path / "elsewhere.txt").write_text("outside\n")
    (root / "dangling").symlink_to(root / "missing")
    snapshot = target_snapshot.snapshot(root, tmp_path / "run")
    for link in ("conf/rel.py", "abs.py"):
        assert (snapshot / link).is_symlink(), link
        assert not Path(os.readlink(snapshot / link)).is_absolute(), "never pointing back at the original"
        assert (snapshot / link).resolve() == (snapshot / "app.py").resolve()
    assert target_snapshot.left_out_links(snapshot) == ["dangling", "out.txt"]
    assert not (snapshot / "out.txt").is_symlink() and not (snapshot / "dangling").is_symlink()
    assert "dangling, out.txt" in target_snapshot.describe(root, snapshot)


def test_the_patch_and_files_carry_a_binary_change_a_mode_change_a_link_and_a_deletion(tmp_path):
    root = tmp_path / "folder"
    root.mkdir()
    (root / "data.bin").write_bytes(bytes(range(256)))
    (root / "run.sh").write_text("echo hi\n")
    (root / "target.txt").write_text("target\n")
    (root / "old.txt").write_text("old\n")
    run = tmp_path / "run"
    run.mkdir()
    snapshot = target_snapshot.snapshot(root, run)
    found = worktree.create(snapshot, "HEAD", "0123456789ab", run)
    work = Path(found.path)
    (work / "data.bin").write_bytes(bytes(reversed(range(256))) + b"\0more")
    (work / "run.sh").chmod(0o755)
    (work / "link.txt").symlink_to("target.txt")
    (work / "old.txt").unlink()
    git(work, "add", "-A")
    git(work, "commit", "-qm", "change", env={**os.environ, **worktree.COMMITTER})
    found = dataclasses.replace(found, head=git(work, "rev-parse", "HEAD"))

    fields = target_snapshot.write_result(found, run, root)
    files = Path(fields["result_files"])
    assert (files / "data.bin").read_bytes() == bytes(reversed(range(256))) + b"\0more"
    assert os.access(files / "run.sh", os.X_OK)
    assert (files / "link.txt").is_symlink() and os.readlink(files / "link.txt") == "target.txt"
    assert fields["deleted"] == ["old.txt"]
    fresh = tmp_path / "fresh"
    shutil.copytree(root, fresh, symlinks=True)
    subprocess.run(["git", "apply", fields["patch"]], cwd=fresh, check=True, capture_output=True)
    assert (fresh / "data.bin").read_bytes() == bytes(reversed(range(256))) + b"\0more"
    assert os.access(fresh / "run.sh", os.X_OK)
    assert (fresh / "link.txt").is_symlink() and os.readlink(fresh / "link.txt") == "target.txt"
    assert not (fresh / "old.txt").exists()


class _WritesTheFolder(FakeModel):
    """An emit that writes into the person's folder instead of emit.txt."""

    def __init__(self, answers: list[str], folder: Path) -> None:
        super().__init__(answers)
        self.folder = folder

    def complete(self, prompt: str, *, system: str = "", workdir: object = None, **workspace: object) -> str:
        answer = super().complete(prompt, system=system, workdir=workdir, **workspace)
        if "Make this check pass" in prompt:
            (self.folder / "app.py").write_text("def answer():\n    return 42\n")
        return answer


def test_a_step_that_writes_into_the_folder_is_refused_and_the_folder_put_back(tmp_path):
    root = tmp_path / "folder"
    root.mkdir()
    (root / "app.py").write_text("def answer():\n    return 41\n")
    result = _fix_pack(tmp_path / "run", root, model=_WritesTheFolder([FIX, VERIFICATION_ANSWER], root))
    assert result.exit_ok is False
    assert "changed while agent 'emit' ran" in (result.error or "")
    assert (root / "app.py").read_text() == "def answer():\n    return 41\n", "restored"
    assert sorted(path.name for path in root.iterdir()) == ["app.py"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any folder")
def test_a_folder_it_cannot_read_is_refused_in_words(tmp_path):
    root = tmp_path / "folder"
    root.mkdir()
    root.chmod(0)
    try:
        result = _fix_pack(tmp_path / "run", root, FIX)
    finally:
        root.chmod(0o755)
    assert result.exit_ok is False
    assert f"the target {root.resolve()} cannot be read" in (result.error or "")


@pytest.mark.parametrize("project_is_a_repository", [False, True])
def test_a_target_the_smoke_copied_into_the_run_is_snapshotted_whole(tmp_path, project_is_a_repository):
    """c2_m3_1130_0941: create's smoke copies the person's folder into its run
    (`input_guard.copy`), and the mode it built snapshots that copy. The copy is inside
    the run folder, which made every entry look like the run's own: the snapshot was
    empty. The run folder may also sit in a project that is a git repository."""
    from refactory_dsh import input_guard

    person = tmp_path / "person"
    (person / "shopkit").mkdir(parents=True)
    (person / "shopkit" / "legacy.py").write_text("OLD = True\n")
    (person / "app.py").write_text("def answer():\n    return 41\n")
    project = tmp_path / "project"
    if project_is_a_repository:
        git_repo(project)
    run = project / ".factory" / "runs" / "smoke"
    run.mkdir(parents=True)
    knobs, _ = input_guard.copy([input_guard.DeclaredInput("knob", "target", person)],
                                run / "input-copies", run_dir=run)
    copied = Path(knobs["target"])
    assert copied.is_relative_to(run) and (copied / "shopkit" / "legacy.py").is_file()
    assert target_snapshot.is_plain_folder(copied, run=run)

    result = _fix_pack(run, copied, FIX.replace("===DELETE: old.txt===\n", "===DELETE: shopkit/legacy.py===\n"))
    assert result.exit_ok, result.error
    snapshot = run / target_snapshot.SNAPSHOTS / copied.name
    assert set(git(snapshot, "ls-files").splitlines()) == {"app.py", "shopkit/legacy.py"}
    payload = json.loads((run / "result.json").read_text())
    assert payload["deleted"] == ["shopkit/legacy.py"]
    fresh = tmp_path / "fresh"
    shutil.copytree(person, fresh)
    subprocess.run(["git", "apply", payload["patch"]], cwd=fresh, check=True, capture_output=True)
    assert (fresh / "app.py").read_text() == "def answer():\n    return 42\n"
    assert (fresh / "notes" / "added.txt").read_text() == "new\n" and not (fresh / "shopkit" / "legacy.py").exists()


def test_an_input_inside_the_run_folder_is_copied_whole_and_one_holding_it_leaves_it_out(tmp_path):
    from refactory_dsh import input_guard

    run = tmp_path / "run"
    inside = run / "inputs" / "data"
    inside.mkdir(parents=True)
    (inside / "a.csv").write_text("1\n")
    (inside / "sub").mkdir()
    (inside / "sub" / "b.csv").write_text("2\n")
    input_guard.copy_folder(inside, tmp_path / "copy", run_dir=run)
    assert sorted(p.relative_to(tmp_path / "copy").as_posix() for p in (tmp_path / "copy").rglob("*.csv")) == [
        "a.csv", "sub/b.csv"]
    # Snapshotted inside the run, a link to its own file stays a link.
    (inside / "alias.csv").symlink_to("a.csv")
    snapshot = target_snapshot.snapshot(inside, run)
    assert (snapshot / "alias.csv").is_symlink() and target_snapshot.left_out_links(snapshot) == []
    (inside / "alias.csv").unlink()
    assert set(input_guard._hash_path(inside, run_dir=run)) == {str(inside / "a.csv"), str(inside / "sub" / "b.csv")}
    # The run inside its input is still left out.
    holder = tmp_path / "holder"
    (holder / "runs" / "r").mkdir(parents=True)
    (holder / "x.txt").write_text("x\n")
    (holder / "runs" / "r" / "own.txt").write_text("run's\n")
    input_guard.copy_folder(holder, tmp_path / "copy2", run_dir=holder / "runs" / "r")
    assert (tmp_path / "copy2" / "x.txt").is_file() and not (tmp_path / "copy2" / "runs" / "r").exists()


@pytest.mark.parametrize("input_holds_the_run", [False, True])
def test_a_link_into_the_run_folder_is_never_followed(tmp_path, input_holds_the_run):
    """A `latest-run` link in the person's folder points at the run, which holds the copy
    being written: followed, the copy would contain itself."""
    from refactory_dsh import input_guard

    project = tmp_path / "project"
    run = project / "run"
    run.mkdir(parents=True)
    (run / "own.txt").write_text("the run's\n")
    person = project if input_holds_the_run else tmp_path / "person"
    person.mkdir(exist_ok=True)
    (person / "app.py").write_text("x = 1\n")
    (person / "latest-run").symlink_to(run)

    knobs, _ = input_guard.copy([input_guard.DeclaredInput("knob", "target", person)],
                                run / "input-copies", run_dir=run)
    copied = Path(knobs["target"])
    assert (copied / "app.py").is_file() and not (copied / "latest-run").exists()
    assert not any(path.name == "own.txt" for path in copied.rglob("*"))
    assert not any("own.txt" in name for name in input_guard._hash_path(person, run_dir=run))

    snapshot = target_snapshot.snapshot(person, run)
    assert git(snapshot, "ls-files").splitlines() == ["app.py"]
    assert "latest-run" in target_snapshot.left_out_links(snapshot)


def test_a_repository_between_the_folder_and_the_run_or_at_the_run_is_not_plain(tmp_path):
    run = tmp_path / "run"
    (run / "x" / "inner").mkdir(parents=True)
    assert target_snapshot.is_plain_folder(run / "x" / "inner", run=run)
    git_repo(run / "x" / "nested")
    (run / "x" / "nested" / "sub").mkdir()
    assert not target_snapshot.is_plain_folder(run / "x" / "nested" / "sub", run=run)
    git_repo(tmp_path / "repo")
    (tmp_path / "repo" / "sub").mkdir()
    assert not target_snapshot.is_plain_folder(tmp_path / "repo" / "sub", run=tmp_path / "repo")


def test_the_runs_claim_evidence_survives_the_report_on_a_plain_folder(folder, tmp_path):
    """C56: a repo_change mode on a plain folder writes its patch and files under result/
    at report time, and keeps the rest: the claim's checks `outcomes.record_claim` wrote
    there earlier survive, for the package check to read."""
    from refactory_dsh import outcomes

    run = tmp_path / "run"
    outcomes.record_claim(run, outcomes.BEFORE, outcomes.ClaimRun(holds=True, detail="41"))
    result = _fix_pack(run, folder, FIX)
    assert result.exit_ok, result.error
    kept = run / outcomes.RESULT_DIR
    assert outcomes.read_claim(run, outcomes.BEFORE).detail == "41"
    assert (kept / target_snapshot.PATCH).is_file() and (kept / target_snapshot.FILES).is_dir()
    # A second report replaces the patch and the files, still keeping the evidence.
    payload = json.loads((run / "result.json").read_text())
    (Path(payload["result_files"]) / "stale.txt").write_text("from an earlier report\n")
    found = worktree.recorded(run)
    target_snapshot.write_result(found, run, folder)
    assert not (Path(payload["result_files"]) / "stale.txt").exists()
    assert outcomes.read_claim(run, outcomes.BEFORE).detail == "41"
