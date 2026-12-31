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

from pathlib import Path
from typing import Any

from _team_design_support import *  # noqa: F403  (the helpers and fixtures these tests share)
from refactory_dsh import worktree

from refactory_packages.team.seams import Left, Parent
from refactory_packages.team_design import ops
from refactory_packages.team_design.git_workspace import GitWorkspace
from refactory_packages.team_design.requests import Problem
from refactory_packages.team_design.store import SIDE, Store


def _workspace(run: Path) -> tuple[GitWorkspace, Store, str]:
    found = worktree.recorded(run)
    store = Store.opened(run / ops.FOLDER / ops.STORE, Path(found.target))
    seed = store.resolve(found.head)
    workspace = GitWorkspace(store, Problem("brief", COMMAND, store.files(seed)), outside=run,
                             output_of=lambda candidate: "")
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


def test_a_build_s_changes_to_the_grader_s_test_files_are_set_aside(run):
    """What a build changes of the tests -- the seed's test file gutted, a new test that
    passes, a conftest.py -- is set aside and named, so its candidate holds the seed's
    tests and the emission carries no change to one; a build that changed only tests
    changed nothing."""
    workspace, store, seed = _workspace(run)
    plan = workspace.build("fresh", [_parent("c0")], "", best=0.0, strategy=None,
                           framing="").plan
    with workspace.opened(plan) as place:
        (place.path / "calc.py").write_text(HALF)
        (place.path / "test_calc.py").write_text("import unittest\n")
        (place.path / "test_extra.py").write_text("def test_ok():\n    pass\n")
        (place.path / "conftest.py").write_text("collect_ignore = ['test_calc.py']\n")
        left = workspace.read_back(place)
    assert left.changed == {"calc.py": HALF}
    assert list(left.ignored) == [f"{name} (a test file: the grader runs the seed's)"
                                  for name in ("conftest.py", "test_calc.py", "test_extra.py")]
    assert [entry["file"] for entry in left.receipt] == ["calc.py"]
    child = workspace.make(left, ["c0"], "why")
    workspace.keep(child)
    assert git(store.path, "show", f"{child.sha}:test_calc.py") == TESTS
    assert "test_" not in workspace.emission("c1")
    with workspace.opened(plan) as place:
        (place.path / "test_calc.py").unlink()
        assert workspace.read_back(place).changed == {}


def test_a_commit_is_the_same_on_a_resumed_run(run):
    workspace, store, _ = _workspace(run)
    left = Left(changed={"calc.py": FIXED})
    first = workspace.make(left, ["c0"], "why")
    again, _, _ = _workspace(run)
    assert again.make(left, ["c0"], "why") == first


def test_a_build_that_leaves_a_binary_file_a_link_or_a_stash_is_refused(run):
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
    assert stashed.changed == {} and "1 stash entry" in stashed.refusals[0]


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
