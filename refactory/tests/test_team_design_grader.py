"""The team's test-command grader for a design run, without the engine
(``refactory_packages/team_design/grader.py``, akashgit/refactory#14).

Each candidate is graded by the run's test command run sealed in a fresh clone of it,
scored by its pass fraction; the train side is that score, the command's summary and
output; the selection side is the test score first, and with a rubric the pairwise judge
breaks a tie at the top. The repository is ``_team_design_support``'s fixture, the test
command real, the judge scripted.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from _team_design_support import *  # noqa: F403  (the helpers and fixtures these tests share)
from refactory_dsh import worktree
from refactory_dsh.strategy_trace import TraceRecorder

from refactory_packages.team.seams import Left, Refused
from refactory_packages.team_design.git_workspace import GitWorkspace
from refactory_packages.team_design.grader import NO_CHANGE, TIE_WEIGHT, CommandGrader
from refactory_packages.team_design.requests import Problem
from refactory_packages.team_design.store import Store


def _setup(run: Path, *, rubric: str = "", command: str = COMMAND, model=None):
    found = worktree.recorded(run)
    store = Store.opened(run / "team_build" / "store.git", Path(found.target))
    seed = store.resolve(found.head)
    workspace: GitWorkspace
    grader = CommandGrader(store, command, folder=run / "checks", outside=run,
                           timeout_s=lambda: 60, change_of=lambda c: workspace.change(c),
                           rubric=rubric, model=model, context="the brief",
                           trace=TraceRecorder(run / "trace.jsonl"))
    workspace = GitWorkspace(store, Problem("the brief", command, store.files(seed)),
                             outside=run, output_of=grader.output)
    return workspace, grader, workspace.start(seed)


def _child(workspace: GitWorkspace, text: str):
    child = workspace.make(Left(changed={"calc.py": text}), ["c0"], "why")
    return child


def test_a_candidate_s_test_score_is_its_pass_fraction_and_its_output_the_train_side(run,
                                                                                    sealed):
    workspace, grader, seed = _setup(run)
    graded = grader.start(seed)
    assert (graded.train, graded.score, grader.current) == (0.0, 0.0, "c0")
    assert "FAILED (failures=2)" in grader.output("c0")
    summary = grader.records("c0")[0]
    assert summary["id"] == "test command" and summary["score"] == 0.0
    assert summary["fail_reason"].startswith("unittest: 0 passed, 2 failed")

    half = _child(workspace, HALF)
    verdict = grader.judge(half)
    workspace.keep(half)
    assert (verdict.train, verdict.incumbent, verdict.accepted, verdict.best) == (
        0.5, 0.0, True, True)
    assert grader.train_score("c1") == 0.5 and grader.scores == {"c0": 0.0, "c1": 0.5}
    assert "Ran 2 tests" in grader.output("c1")


def test_without_a_rubric_a_tie_is_no_better(run, sealed):
    workspace, grader, seed = _setup(run)
    grader.start(seed)
    for text in (FIXED, FIXED + "\n# again\n"):
        child = _child(workspace, text)
        verdict = grader.judge(child)
        workspace.keep(child)
    assert (verdict.train, verdict.accepted) == (1.0, False)
    assert grader.best == "c1" and grader.rounds == 0


def test_with_a_rubric_the_judge_breaks_a_tie_and_never_a_higher_test_score(run, sealed):
    """The judge ranks a child that ties the best test score among those at it: its
    preference moves the selection score by less than any test-score difference, so it
    orders the tied, and an unjudged candidate scores its test score."""
    model = Scripted(lambda task, clone: None)
    workspace, grader, seed = _setup(run, rubric=RUBRIC, model=model)
    grader.start(seed)
    plain = _child(workspace, FIXED)
    assert grader.judge(plain).accepted
    workspace.keep(plain)
    assert grader.scores["c1"] == 1.0 and model.calls == [], "nothing tied: no judge"

    tidy = _child(workspace, f"{FIXED}{TIDY}\n")
    verdict = grader.judge(tidy)
    workspace.keep(tidy)
    assert verdict.accepted and verdict.best and verdict.train == 1.0
    assert grader.scores["c2"] == pytest.approx(1.0 + TIE_WEIGHT / 2)
    assert grader.scores["c1"] == pytest.approx(1.0 - TIE_WEIGHT / 2)
    assert [c["key"] for c in model.calls] == [("judge_val", 0, 0, 0), ("judge_val", 0, 0, 1)]

    worse = _child(workspace, f"{HALF}{TIDY}\n")
    assert not grader.judge(worse).accepted, "a judge never lifts a lower test score"
    assert len(model.calls) == 2


def test_a_seed_that_passes_is_never_the_winner_and_never_judged(tmp_path, sealed):
    """The seed passes: a build that passes too is eligible and accepted, with no judge
    call (the seed is never ranked); a second one ties it and the judge ranks the two
    builds; a build that fails is never eligible. The winner is a build, the best may be
    the seed."""
    run = make_run(tmp_path, calc=FIXED)
    model = Scripted(lambda task, clone: None)
    workspace, grader, seed = _setup(run, rubric=RUBRIC, model=model)
    assert grader.start(seed).train == 1.0 and grader.winner is None
    plain = _child(workspace, FIXED + "\n# plain\n")
    verdict = grader.judge(plain)
    workspace.keep(plain)
    assert (verdict.accepted, verdict.best, model.calls) == (True, True, [])
    assert (grader.winner, grader.best, grader.current) == ("c1", "c0", "c1")

    tidy = _child(workspace, f"{FIXED}{TIDY}\n")
    assert grader.judge(tidy).accepted
    workspace.keep(tidy)
    assert grader.winner == "c2" and len(model.calls) == 2
    assert all("Candidate" in c["prompt"] and NO_CHANGE not in c["prompt"]
               for c in model.calls), "the seed is never shown to the judge"

    broken = _child(workspace, SEED_CALC)
    assert not grader.judge(broken).accepted and not grader.eligible("c3")
    assert not grader.eligible("c0") and grader.winner == "c2"


def test_a_command_the_seal_cannot_run_is_refused(run, sealed, monkeypatch):
    workspace, grader, seed = _setup(run)
    grader.start(seed)
    from refactory_dsh import seal

    def broken(folder):
        raise seal.SealError("no seal for this folder")

    monkeypatch.setattr(seal, "runner_command", broken)
    with pytest.raises(Refused, match="could not run on candidate c1: no seal for this folder"):
        grader.judge(_child(workspace, FIXED))
