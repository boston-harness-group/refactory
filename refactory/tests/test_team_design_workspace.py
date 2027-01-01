"""The team's git workspace for a design run, without the engine
(``refactory_packages/team_design/git_workspace.py`` and ``store.py``,
akashgit/refactory#14).

A candidate is a commit in a store inside the run; a build's clone is a repository of its
own outside it. What a build left is read back as a single builder's emit collects its
clone, refused rather than repaired; the new candidate is a commit on its parent's with
exactly those files, the same on a resumed run; and its emission is the single builder's
for the same change. The repository is ``_team_design_support``'s fixture.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

from _team_design_support import *  # noqa: F403  (the helpers and fixtures these tests share)
from refactory_dsh import seal_reaper, worktree

from refactory_packages.team.seams import Left, Parent
from refactory_packages.team_design import ops
from refactory_packages.team_design.approved_tests import ApprovedTests
from refactory_packages.team_design.git_workspace import GitWorkspace
from refactory_packages.team_design.requests import Problem
from refactory_packages.team_design.store import SIDE, Store


def _workspace(run: Path, tests: ApprovedTests | None = None
               ) -> tuple[GitWorkspace, Store, str]:
    found = worktree.recorded(run)
    store = Store.opened(run / ops.FOLDER / ops.STORE, Path(found.target))
    seed = store.resolve(found.head)
    problem = Problem("brief", COMMAND, store.files(seed), tests or ApprovedTests())
    workspace = GitWorkspace(store, problem, outside=run, output_of=lambda candidate: "")
    workspace.start(seed)
    return workspace, store, seed


def test_what_a_build_left_is_read_back_and_made_a_commit_the_emission_carries_exactly(run):
    """A clone's change -- an edited file, a new file in a new folder, a deleted file -- is
    read back as a single-agent emit collects it, made a commit on the parent, and the
    emission of that commit is the single builder's for the same change."""
    workspace, store, seed = _workspace(run)
    plan = workspace.build("fresh", [_parent("c0")], "", best=0.0, strategy=None,
                           framing="").plan
    with workspace.opened(plan) as place:
        (place.path / "calc.py").write_text(HALF)
        (place.path / "pkg").mkdir()
        (place.path / "pkg" / "util.py").write_text("X = 1")
        (place.path / "notes.txt").unlink()
        (place.path / SIDE / "scratch.md").write_text("ignored")
        left = workspace.read_back(place)
    assert left.refusals == []
    assert left.changed == {"calc.py": HALF, "pkg/util.py": "X = 1\n", "notes.txt": None}
    child = workspace.make(left, ["c0"], "why")
    assert child.id == "c1"
    workspace.keep(child)
    assert store.files(child.sha) == ["calc.py", "pkg/util.py", "test_calc.py"]
    emission = workspace.emission("c1")
    assert emission == single_agent_emission(
        run, {"calc.py": HALF, "pkg/util.py": "X = 1\n", "notes.txt": None})
    assert "===DELETE: notes.txt===" in emission
    # The same change again, or none, is refused; nothing is spent on it.
    assert workspace.make(left, ["c0"], "why") == [
        "the change makes exactly the files of candidate c1, which the team has graded already"]
    assert workspace.make(Left(changed={"calc.py": SEED_CALC}), ["c0"], "why") == [
        "the change leaves the files of candidate c0 as they were"]
    assert workspace.made == 1


#: How a read-back names a test file or runner configuration it set aside.
ASIDE = ("{} (a test file or the test runner's configuration: the grader runs the seed's and "
         "the approved new tests)")
#: A unittest module of passing tests unittest's discovery finds (``test*.py``).
EMPTY_TESTS = ("import unittest\n\n\nclass Empty(unittest.TestCase):\n"
               + "".join(f"    def test_{n}(self):\n        pass\n\n" for n in range(50)))


def test_a_build_s_changes_to_the_grader_s_test_files_are_set_aside(run):
    """What a build changes of the tests -- the seed's test file gutted, a new test that
    passes, a conftest.py, a ``tests.py`` of 50 empty tests unittest discovers, the test
    runner's configuration -- is set aside and named, so its candidate holds the seed's
    tests and the emission carries no change to one; a build that changed only tests
    changed nothing."""
    workspace, store, seed = _workspace(run)
    plan = workspace.build("fresh", [_parent("c0")], "", best=0.0, strategy=None,
                           framing="").plan
    aside = ("conftest.py", "pyproject.toml", "pytest.ini", "setup.cfg", "test_calc.py",
             "test_extra.py", "tests.py", "tox.ini")
    with workspace.opened(plan) as place:
        (place.path / "calc.py").write_text(HALF)
        (place.path / "test_calc.py").write_text("import unittest\n")
        (place.path / "test_extra.py").write_text("def test_ok():\n    pass\n")
        (place.path / "conftest.py").write_text("collect_ignore = ['test_calc.py']\n")
        (place.path / "tests.py").write_text(EMPTY_TESTS)
        for name in ("pytest.ini", "tox.ini", "setup.cfg"):
            (place.path / name).write_text("[pytest]\naddopts = -k nothing\n")
        (place.path / "pyproject.toml").write_text("[tool.pytest.ini_options]\naddopts = '-x'\n")
        left = workspace.read_back(place)
    assert left.changed == {"calc.py": HALF}
    assert list(left.ignored) == [ASIDE.format(name) for name in aside]
    assert [entry["file"] for entry in left.receipt] == ["calc.py"]
    child = workspace.make(left, ["c0"], "why")
    workspace.keep(child)
    assert git(store.path, "show", f"{child.sha}:test_calc.py") == TESTS
    assert "test_" not in workspace.emission("c1")
    with workspace.opened(plan) as place:
        (place.path / "test_calc.py").unlink()
        (place.path / "tests.py").write_text(EMPTY_TESTS)
        assert workspace.read_back(place).changed == {}


def test_the_approved_new_tests_are_in_every_build_s_clone_and_the_winner_s_emission(run):
    """The approved new tests are laid over a build's clone, so its builder can run them;
    left as they were, they are no change and named nowhere, and a build's change to one is
    set aside like any test's. The emission of a candidate carries them, beside its own
    change, so design's check sees a tested change."""
    new = "import unittest\n\nfrom calc import add\n\n\nclass Sub(unittest.TestCase):\n" \
          "    def test_add(self):\n        self.assertEqual(add(1, 1), 2)\n"
    workspace, store, seed = _workspace(run, ApprovedTests(added={"tests/test_new.py": new}))
    plan = workspace.build("fresh", [_parent("c0")], "", best=0.0, strategy=None,
                           framing="").plan
    with workspace.opened(plan) as place:
        assert (place.path / "tests" / "test_new.py").read_text() == new
        (place.path / "calc.py").write_text(HALF)
        left = workspace.read_back(place)
    assert (left.changed, list(left.ignored)) == ({"calc.py": HALF}, [])
    with workspace.opened(plan) as place:
        (place.path / "calc.py").write_text(FIXED)
        (place.path / "tests" / "test_new.py").write_text("import unittest\n")
        changed = workspace.read_back(place)
    assert changed.changed == {"calc.py": FIXED}
    assert list(changed.ignored) == [ASIDE.format("tests/test_new.py")]
    child = workspace.make(left, ["c0"], "why")
    workspace.keep(child)
    assert store.files(child.sha) == ["calc.py", "notes.txt", "test_calc.py"]
    assert workspace.emission("c1") == single_agent_emission(
        run, {"calc.py": HALF, "tests/test_new.py": new})


@pytest.mark.parametrize(("path", "why"), [
    ("tests/test new.py", "'tests/test new.py' has a whitespace, '=', quote, backtick or "
                          "backslash in its path"),
    ("tests/test_a=b.py", "'tests/test_a=b.py' has a whitespace, '='"),
    ("tests/test_'q'.py", "has a whitespace, '=', quote"),
    ("node_modules/tests/test_x.py", "node_modules/tests/test_x.py is left out of every "
                                     "emission"),
    ("pkg/.venv/tests/test_x.py", "pkg/.venv/tests/test_x.py is left out of every emission"),
    (".refactory/tests/test_x.py", ".refactory/tests/test_x.py is left out of every emission"),
    ("generated/test_gen.py", "generated/test_gen.py is left out of every emission"),
])
def test_an_approved_test_no_emission_can_carry_is_refused_as_the_team_starts(
        tmp_path, path, why):
    """An approved new test the winner's change could never carry -- a path an emission
    header cannot hold, one under a folder no emission carries, one the repository's
    ``.gitignore`` ignores -- is refused as the team starts, by the emission's own rules,
    not after every build has run."""
    run = make_run(tmp_path, files={".gitignore": "generated/\n"})
    with pytest.raises(ValueError, match="team_build: the winner's change could not carry "
                                         "every approved new test") as raised:
        _workspace(run, ApprovedTests(added={path: SUB_TEST, "tests/test_fine.py": SUB_TEST}))
    assert why in str(raised.value) and "tests/test_fine.py" not in str(raised.value)


def test_an_approved_test_the_seed_already_holds_needs_no_carrying(run):
    """An approved test identical to the seed's file changes nothing, so no emission holds
    it, and the team starts."""
    workspace, _, _ = _workspace(run, ApprovedTests(added={"test_calc.py": TESTS}))
    assert workspace.seed


def test_a_build_that_leaves_a_file_where_an_approved_test_goes_is_refused(run):
    """A build that leaves a file ``tests`` where the approved ``tests/test_new.py``'s
    folder is, or a folder where the approved ``test_feature.py`` is, is refused at
    read-back: the grader lays the approved tests over every candidate, and could not over
    this one."""
    tests = ApprovedTests(added={"tests/test_new.py": SUB_TEST, "test_feature.py": SUB_TEST})
    workspace, _, _ = _workspace(run, tests)
    plan = workspace.build("fresh", [_parent("c0")], "", best=0.0, strategy=None,
                           framing="").plan
    with workspace.opened(plan) as place:
        shutil.rmtree(place.path / "tests")
        (place.path / "tests").write_text("a file\n")
        (place.path / "test_feature.py").unlink()
        (place.path / "test_feature.py").mkdir()
        (place.path / "test_feature.py" / "notes.txt").write_text("a folder\n")
        left = workspace.read_back(place)
    assert left.refusals == [
        f"{name} is where the approved new test {test} goes: the grader lays the approved new "
        "tests over every candidate, and could not over this one"
        for name, test in (("test_feature.py/notes.txt", "test_feature.py"),
                           ("tests", "tests/test_new.py"))]


def test_a_set_aside_file_where_an_approved_test_goes_is_in_no_way(run):
    """A file the build leaves under an approved test's path that the rule sets aside
    (``tests/test_new.py/notes.py``, under a ``tests`` folder) never reaches the candidate,
    so it stands in no approved test's way: the build is not refused for it, and the rest
    of its change is carried."""
    workspace, _, _ = _workspace(run, ApprovedTests(added={"tests/test_new.py": SUB_TEST}))
    plan = workspace.build("fresh", [_parent("c0")], "", best=0.0, strategy=None,
                           framing="").plan
    with workspace.opened(plan) as place:
        (place.path / "tests" / "test_new.py").unlink()
        (place.path / "tests" / "test_new.py").mkdir()
        (place.path / "tests" / "test_new.py" / "notes.py").write_text("X = 1\n")
        (place.path / "calc.py").write_text(FIXED)
        left = workspace.read_back(place)
    assert (list(left.refusals), left.changed) == ([], {"calc.py": FIXED})


def test_a_commit_is_the_same_on_a_resumed_run(run):
    workspace, store, _ = _workspace(run)
    left = Left(changed={"calc.py": FIXED})
    first = workspace.make(left, ["c0"], "why")
    again, _, _ = _workspace(run)
    assert again.make(left, ["c0"], "why") == first


def test_a_build_that_leaves_a_binary_file_or_a_link_is_refused_and_a_stash_is_not_read(run):
    workspace, _, _ = _workspace(run)
    plan = workspace.build("fresh", [_parent("c0")], "", best=0.0, strategy=None,
                           framing="").plan
    with workspace.opened(plan) as place:
        (place.path / "blob.bin").write_bytes(b"\x00\x01\x02")
        (place.path / "link.py").symlink_to("calc.py")
        left = workspace.read_back(place)
    assert sorted(left.refusals) == ["blob.bin is a binary file", "link.py is a symlink"]
    with workspace.opened(plan) as place:
        (place.path / "calc.py").write_text(FIXED)
        git(place.path, "stash", "-q")
        stashed = workspace.read_back(place)
    # The clone's git dir is the session's: read back uses the op's copy, so a stash's work,
    # which is not in the folder, is not read back -- and is named, for the board.
    assert (stashed.changed, list(stashed.refusals)) == ({}, [])
    assert list(stashed.dropped) == [
        "calc.py (in a git stash the session left, not in the folder)"]


def test_work_a_session_left_in_git_that_is_not_carried_is_named(run):
    """What the session put only in its own git dir is named as not carried: each file of
    every stash entry, untracked ones too, and a file it added to git though the
    repository's ignore rules leave it out; a build that left nothing so names nothing."""
    workspace, _, _ = _workspace(run)
    plan = workspace.build("fresh", [_parent("c0")], "", best=0.0, strategy=None,
                           framing="").plan
    with workspace.opened(plan) as place:
        (place.path / "calc.py").write_text(HALF)
        assert workspace.read_back(place).dropped == []
    with workspace.opened(plan) as place:
        # Each stash as a session's shell runs it (``git`` here sets literal pathspecs,
        # which keep ``stash --include-untracked`` from clearing the untracked file).
        def stash(*options: str) -> None:
            subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com",
                            "stash", "-q", *options], cwd=place.path, check=True)

        def held(entry: str) -> list[str]:
            return subprocess.run(["git", "stash", "show", "--name-only", "--include-untracked",
                                   entry], cwd=place.path, check=True, capture_output=True,
                                  text=True).stdout.split()

        (place.path / "notes.txt").write_text("first\n")
        stash()
        (place.path / "calc.py").write_text(HALF)
        (place.path / "draft.py").write_text("X = 1\n")
        stash("--include-untracked")
        assert [held("stash@{1}"), held("stash@{0}")] == [["notes.txt"],
                                                          ["calc.py", "draft.py"]]
        (place.path / ".gitignore").write_text("*.log\n")
        (place.path / "keep.log").write_text("kept\n")
        git(place.path, "add", "-f", "keep.log")
        left = workspace.read_back(place)
    assert left.changed == {".gitignore": "*.log\n"}
    assert list(left.dropped) == [
        "calc.py (in a git stash the session left, not in the folder)",
        "draft.py (in a git stash the session left, not in the folder)",
        "keep.log (added to git, though the repository's ignore rules leave it out of a "
        "change)",
        "notes.txt (in a git stash the session left, not in the folder)"]


def test_a_second_read_back_of_a_place_names_the_same_work_not_carried(run):
    """The first read-back of a place sets the session's git dir aside and puts the op's
    copy in its place; a second read-back of the same place would read that copy as the
    session's and find no stash. It names what the first found instead, from the record the
    first kept, and reads the same change."""
    workspace, _, _ = _workspace(run)
    plan = workspace.build("fresh", [_parent("c0")], "", best=0.0, strategy=None,
                           framing="").plan
    with workspace.opened(plan) as place:
        (place.path / "calc.py").write_text(HALF)
        git(place.path, "stash", "-q")
        (place.path / "notes.txt").write_text("kept in the folder\n")
        first = workspace.read_back(place)
        again = workspace.read_back(place)
    assert list(first.dropped) == ["calc.py (in a git stash the session left, not in the folder)"]
    assert (again.changed, list(again.dropped), list(again.refusals)) == (
        first.changed, list(first.dropped), []) == (
        {"notes.txt": "kept in the folder\n"}, list(first.dropped), [])


def test_read_back_runs_nothing_the_session_set_in_its_clone_s_git_config(
        run, tmp_path, monkeypatch):
    """The session can write its clone's git dir and tree: a ``core.fsmonitor``, hooks, and a
    filter and diff driver its ``.gitattributes`` picks never run when the op reads the
    clone back, nor does git config handed down in the op's environment, while every read
    runs (the files, a stash's, a file added though ignored). Git reads the clone through
    the op's copy of its git dir, a folder, as core reads every clone (#1090)."""
    workspace, _, _ = _workspace(run)
    plan = workspace.build("fresh", [_parent("c0")], "", best=0.0, strategy=None,
                           framing="").plan
    marker = tmp_path / "planted-ran"
    script = tmp_path / "planted.sh"
    script.write_text(f"#!/bin/sh\necho \"$0 $*\" >> '{marker}'\nexit 1\n")
    script.chmod(0o755)
    with workspace.opened(plan) as place:
        (place.path / "notes.txt").write_text("first\n")
        git(place.path, "stash", "-q")
        (place.path / ".gitignore").write_text("*.log\n")
        (place.path / "keep.log").write_text("kept\n")
        git(place.path, "add", "-f", "keep.log")
        (place.path / "calc.py").write_text(HALF)
        hooks = place.path / ".git" / "hooks"
        hooks.mkdir(exist_ok=True)
        for hook in ("post-index-change", "reference-transaction", "post-checkout"):
            shutil.copy(script, hooks / hook)
        for key in ("core.fsmonitor", "filter.planted.clean", "filter.planted.smudge",
                    "filter.planted.process", "diff.planted.textconv", "diff.planted.command",
                    "diff.external"):
            git(place.path, "config", key, str(script))
        (place.path / ".gitattributes").write_text("* filter=planted diff=planted\n")
        assert not marker.exists()
        with monkeypatch.context() as handed:
            planted = ("core.fsmonitor", "filter.planted.clean", "diff.external")
            handed.setenv("GIT_CONFIG_COUNT", str(len(planted)))
            for number, key in enumerate(planted):
                handed.setenv(f"GIT_CONFIG_KEY_{number}", key)
                handed.setenv(f"GIT_CONFIG_VALUE_{number}", str(script))
            left = workspace.read_back(place)
        assert (place.path / ".git").is_dir() and not (place.path / ".git").is_symlink()
    assert not marker.exists(), f"read-back ran a program it was handed: {marker.read_text()}"
    assert left.refusals == []
    assert left.changed == {"calc.py": HALF, ".gitignore": "*.log\n",
                            ".gitattributes": "* filter=planted diff=planted\n"}
    assert list(left.dropped) == [
        "keep.log (added to git, though the repository's ignore rules leave it out of a "
        "change)",
        "notes.txt (in a git stash the session left, not in the folder)"]


@pytest.mark.parametrize("replaced", ["a gitdir file", "a link"])
def test_a_clone_whose_git_dir_the_session_replaced_is_read_back_through_the_op_s_copy(
        run, tmp_path, replaced):
    """A session that leaves its clone's ``.git`` a file naming another git dir, or a link to
    one, is read back all the same, through the op's copy (core reads no clone whose
    ``.git`` is not a folder, #1090), and the git dir it named is left as it was."""
    workspace, _, _ = _workspace(run)
    plan = workspace.build("fresh", [_parent("c0")], "", best=0.0, strategy=None,
                           framing="").plan
    elsewhere = tmp_path / "elsewhere.git"
    with workspace.opened(plan) as place:
        (place.path / "calc.py").write_text(HALF)
        shutil.move(str(place.path / ".git"), str(elsewhere))
        if replaced == "a link":
            (place.path / ".git").symlink_to(elsewhere)
        else:
            (place.path / ".git").write_text(f"gitdir: {elsewhere}\n")
        before = {path: path.read_bytes() for path in elsewhere.rglob("*") if path.is_file()}
        left = workspace.read_back(place)
    assert (left.changed, list(left.refusals)) == ({"calc.py": HALF}, [])
    assert {path: path.read_bytes() for path in elsewhere.rglob("*") if path.is_file()} == before


def _under_session(workspace: GitWorkspace, place: Any, script: str) -> list[str]:
    """``bash -c script`` as DSH runs a build's command in ``place``: under the session's
    runner (``GitWorkspace.session``), after its sandbox profile's arguments and ``--``."""
    runner = workspace.session(place)["seal"]["runner"]
    return [*runner, "--ro-bind", "/", "/", "--", "bash", "-c", script]


def test_what_a_build_s_shell_leaves_where_its_home_and_tmpdir_say_is_never_read_back(
        run, sealed):
    """A build's shell runs each command sealed to its clone, with its HOME and TMPDIR in
    the clone's own ``.refactory/`` (`workspace.OWN`), each a folder before the command
    runs, which no read-back carries: the temporary folder a project's tests make there, a
    tool's cache and its dotfile are not the build's change, and its real change is. (With
    the seal's own HOME and TMPDIR, the clone itself, all three were read back as files the
    build added, and a run's emission carried a test suite's temporary sites.)"""
    from test_team_workdir import LITTER

    workspace, _, _ = _workspace(run)
    plan = workspace.build("fresh", [_parent("c0")], "", best=0.0, strategy=None,
                           framing="").plan
    with workspace.opened(plan) as place:
        ran = subprocess.run(
            _under_session(workspace, place, LITTER + f"printf '%s' {shlex.quote(HALF)} > calc.py"),
            cwd=place.path, capture_output=True, text=True, timeout=120)
        clone = Path(os.path.realpath(place.path))
        left = workspace.read_back(place)
    assert ran.returncode == 0, ran
    assert left.refusals == [] and left.changed == {"calc.py": HALF}
    assert (list(left.ignored), list(left.dropped)) == ([], [])
    assert ran.stdout.split() == [f"HOME={clone}/.refactory/home",
                                  f"TMPDIR={clone}/.refactory/tmp"], ran


def test_read_back_ends_what_a_session_left_running_in_its_seal_before_it_reads(run, sealed):
    """A process a build's session left running in its seal -- its runner still going when
    the session ends, or killed outright before it could end what it started -- is ended
    before the clone is read, as core ends a sealed step's before it collects its folder
    (``workspace.collect``), so nothing sealed changes the clone while it is read: a writer
    the session left in the background stops, and its runner ends with it."""
    workspace, _, _ = _workspace(run)
    plan = workspace.build("fresh", [_parent("c0")], "", best=0.0, strategy=None,
                           framing="").plan
    with workspace.opened(plan) as place:
        tick = place.path / "tick"
        runner = subprocess.Popen(_under_session(
            workspace, place,
            "(n=0; while true; do n=$((n + 1)); echo $n > tick; sleep 0.2; done) & sleep 600"),
            cwd=place.path)
        try:
            for _ in range(100):
                if tick.exists():
                    break
                time.sleep(0.1)
            assert tick.exists() and not _ticks_stopped(tick), "the writer runs before"
            left = workspace.read_back(place)
            assert runner.wait(timeout=10) is not None
            assert _ticks_stopped(tick), "the writer is ended by the read-back"
        finally:
            seal_reaper.reap(os.path.realpath(place.path))  # whatever a failure left
            runner.kill()
    assert left.refusals == [] and set(left.changed) == {"tick"}


def _ticks_stopped(tick: Path) -> bool:
    before = tick.read_text()
    time.sleep(1.0)
    return tick.read_text() == before


def test_a_crossover_s_clone_holds_its_second_parent_beside_the_first(run):
    workspace, _, _ = _workspace(run)
    other = workspace.make(Left(changed={"calc.py": HALF}), ["c0"], "b")
    workspace.keep(other)
    plan = workspace.build("crossover", [_parent("c0"), _parent("c1")], "", best=0.0,
                           strategy=None, framing="").plan
    with workspace.opened(plan) as place:
        assert (place.path / "calc.py").read_text() == SEED_CALC
        assert (place.path / SIDE / "parent_b" / "calc.py").read_text() == HALF
        assert git(place.path, "rev-parse", "refs/team/parent-b").strip() == other.sha
        assert git(place.path, "status", "--porcelain").strip() == ""
        assert workspace.read_back(place).changed == {}
        (place.path / "calc.py").write_text(FIXED)
        left = workspace.read_back(place)
    child = workspace.make(left, ["c0", "c1"], "both")
    # Built on the first parent; the second is the commit's second parent.
    assert git(workspace.store.path, "rev-parse", f"{child.sha}^1").strip() == workspace.seed
    assert git(workspace.store.path, "rev-parse", f"{child.sha}^2").strip() == other.sha
    assert workspace.store.diff(workspace.seed, child.sha)


def _parent(candidate: str) -> Any:
    return Parent(candidate, 0.0, [{"id": "test command", "score": 0.0, "fail_reason": "x"}])
