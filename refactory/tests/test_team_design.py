"""The team builds a design run's first attempt (``refactory_packages/team_design``,
akashgit/refactory#14).

The ``team_build`` op runs the team engine over a git workspace -- each candidate a commit
in a store inside the run, each build a clone of its own outside it -- and a grader that
runs the run's test command sealed in a clone of each candidate, and writes the winner's
change into ``emit.txt`` in the single builder's own format. Here the repository is a
fixture (``_team_design_support``: a calculator whose tests fail), the test command is
real (``python3 -m unittest``, run sealed), and the model is scripted: a build session
edits its clone as a builder's shell would, and the judge prefers what the rubric asks of
it. No model is called. Each test fails when the behaviour it names is reverted.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from _team_design_support import *  # noqa: F403  (the helpers and fixtures these tests share)
from refactory_dsh import repo_change, seal, worktree
from refactory_dsh.budgets import BudgetExhausted
from refactory_dsh.create_ops import parse_emission
from refactory_dsh.front_end import APPROVAL
from refactory_dsh.nn.executor.context import RunContext
from refactory_dsh.steering import Ledger

from refactory_packages.team import sealed_shell
from refactory_packages.team.engine import IDLE_BUILDS
from refactory_packages.team_design import gate_ops, ops
from refactory_packages.team_design.store import SIDE, Store


def _ctx(run: Path, **knobs: Any) -> RunContext:
    ctx = RunContext(run, knobs={"team_agents": 1, "team_builds": 2, **knobs})
    ctx.node_id = "team_build"
    ctx._declared = ops.WRITES
    return ctx


def _decisions(run: Path) -> list[dict[str, Any]]:
    lines = (run / ops.FOLDER / ops.TRACE).read_text().splitlines()
    return [entry for entry in map(json.loads, lines) if entry["type"] == "decision"]




def test_a_team_of_two_builds_and_writes_the_winner_s_change_in_the_single_builder_s_format(
        run, sealed):
    """Two agents, two builds graded by the real test command run sealed: the seed scores
    0 (both tests fail), the first build 1 and is the winner, and ``emit.txt`` is byte for
    byte what a single builder's emit writes for the same change -- which materialise reads
    back as the winner's files."""
    model = Scripted(fix_all)
    facts = ops.run(_ctx(run, team_agents=2), model)

    result = facts["team_build"]
    assert (result["seed_test"], result["test"], result["graded"]) == (0.0, 1.0, 2)
    winner = result["winner"]
    store = Store(run / ops.FOLDER / ops.STORE)
    text = worktree.git(store.path, "show", f"{result['commit']}:calc.py")
    emitted = (run / repo_change.EMIT_FILE).read_text()
    assert emitted == single_agent_emission(run, {"calc.py": text})
    found = worktree.recorded(run)
    files, deletes, _, _ = repo_change.apply_emission(emitted, found, run)
    assert files == {Path("calc.py"): text} and tuple(deletes) == ()
    assert text.startswith(FIXED) and winner in {"c1", "c2"}
    assert facts["emit"].startswith(f"team: candidate {winner} (test score 1 ")
    seed = next(d for d in _decisions(run) if d["step_type"] == "seed")
    assert (seed["candidate"], seed["train"]) == ("c0", 0.0)
    judged = [d for d in _decisions(run) if d["step_type"] == "judged"]
    assert sorted(d["child"] for d in judged) == ["c1", "c2"]
    assert {call["key"][0] for call in model.calls} >= {"research", "strategize", "build"}
    # Two agents worked: a decision names each.
    assert {d["agent"] for d in _decisions(run) if "task" in d} == {1, 2}


def test_every_build_runs_sealed_in_a_clone_outside_the_run_with_no_path_into_it(run, sealed):
    """A build session's keywords seal it to its clone (the runner for the clone, the
    shell its one tool, confined, a clone's working tree its answer); the clone is in the
    system's temporary folder, not the run's nor the target's; nothing in it names the run;
    and a command under its runner reads the clone but not the run's state file."""
    seen: list[dict[str, Any]] = []
    state = run / ops.FOLDER / ops.STATE

    def write(task: int, clone: Path) -> None:
        session = next(c["session"] for c in model.calls if c["key"] == ("build", task, 0, 0))
        runner = session["seal"]["runner"]
        inside = subprocess.run([*runner, "--", "/bin/sh", "-c", "cat calc.py"], cwd=clone,
                                capture_output=True, text=True, timeout=60)
        outside = subprocess.run([*runner, "--", "/bin/sh", "-c", f"cat '{state}'"], cwd=clone,
                                 capture_output=True, text=True, timeout=60)
        held = [p for p in clone.rglob("*") if p.is_file()
                and str(run) in p.read_bytes().decode("utf-8", "replace")]
        seen.append({"session": session, "clone": clone, "inside": inside, "outside": outside,
                     "runner": sealed_shell.runner(clone),
                     "held": held, "state_exists": state.is_file(),
                     "side": sorted(p.name for p in (clone / SIDE).iterdir())})
        fix_all(task, clone)

    model = Scripted(write)
    ops.run(_ctx(run, team_builds=1), model)

    assert len(seen) == 1
    only = seen[0]
    session, clone = only["session"], only["clone"]
    assert session["confine"] is True and session["clone"] is True
    assert session["seal"]["tools"] == list(seal.SEALED_TOOLS)
    assert session["seal"]["runner"] == only["runner"]
    assert session["cwd"] == clone and not clone.exists(), "the clone is removed after"
    assert not clone.is_relative_to(run.resolve())
    assert not clone.is_relative_to(Path(worktree.recorded(run).target).resolve())
    assert only["held"] == [], "no file of the clone names the run"
    assert only["side"] == ["TASK.md", "test-output.txt"]
    assert only["inside"].returncode == 0 and only["inside"].stdout == SEED_CALC
    assert only["state_exists"] and only["outside"].returncode != 0
    assert "c0" not in only["outside"].stdout


def test_a_judge_with_a_hidden_rubric_breaks_a_tie_and_its_rubric_and_verdicts_reach_no_build(
        run, sealed):
    """Two builds both pass every test; the second also says ``TIDY``, which the scripted
    judge prefers by the rubric. The tie at the top is the judge's to break, on the
    held-out judge route, so the second wins. The rubric is in no build or stage prompt
    and nowhere in the trace (its digest is), and no request shows a judge's verdict."""

    def write(task: int, clone: Path) -> None:
        tidy = f"\n{TIDY}\n" if task == 6 else ""
        (clone / "calc.py").write_text(f"{FIXED}{tidy}\n# built by task {task}\n")

    (run / "team").mkdir()
    (run / ops.GRADER).write_text(json.dumps({"command": COMMAND, "rubric": RUBRIC}))
    model = Scripted(write)
    facts = ops.run(_ctx(run), model)

    judged = {d["child"]: d for d in _decisions(run) if d["step_type"] == "judged"}
    assert (judged["c1"]["train"], judged["c2"]["train"]) == (1.0, 1.0)
    assert judged["c1"]["accepted"] and judged["c2"]["accepted"], "the judge broke the tie"
    assert facts["team_build"]["winner"] == "c2" and facts["team_build"]["judged"] == 1
    assert TIDY in (run / repo_change.EMIT_FILE).read_text()
    judge_calls = [c for c in model.calls if c["key"][0] == "judge_val"]
    assert len(judge_calls) == 2 and all(RUBRIC in c["prompt"] for c in judge_calls)
    for call in model.calls:
        if call["key"][0] != "judge_val":
            assert RUBRIC not in call["prompt"] and REASON not in call["prompt"]
            assert "judge" not in call["prompt"].lower()
    trace = (run / ops.FOLDER / ops.TRACE).read_text()
    assert RUBRIC not in trace and "hidden rubric, sha256" in trace
    ranking = next(d for d in _decisions(run) if d["step_type"] == "judge_val_ranking")
    assert ranking["order"] == ["c2", "c1"] and ranking["hidden"] is True


def test_without_a_rubric_a_tie_is_not_broken_and_the_first_to_pass_wins(run, sealed):
    model = Scripted(lambda task, clone: (clone / "calc.py").write_text(
        f"{FIXED}{TIDY if task == 6 else ''}\n# task {task}\n"))
    facts = ops.run(_ctx(run), model)
    judged = {d["child"]: d["accepted"] for d in _decisions(run) if d["step_type"] == "judged"}
    assert judged == {"c1": True, "c2": False}
    assert facts["team_build"]["winner"] == "c1" and facts["team_build"]["judged"] == 0
    assert not [c for c in model.calls if c["key"][0] == "judge_val"]


def test_a_seed_that_passes_is_beaten_by_the_first_build_that_passes_and_ties_stop_the_team(
        tmp_path, sealed):
    """The seed already passes its tests, so no build can score above it; the grader has a
    rubric. The seed is never the winner: the first build that still passes is, when the
    judge ranks none above it; and since every later build only ties it, the grader
    accepts none of them, and ``IDLE_BUILDS`` such builds in a row stop the team short of
    its cap."""
    run = make_run(tmp_path, calc=FIXED)
    (run / "team").mkdir()
    (run / ops.GRADER).write_text(json.dumps({"command": COMMAND, "rubric": RUBRIC}))
    model = Scripted(fix_all)
    facts = ops.run(_ctx(run, team_builds=6), model)

    judged = {d["child"]: d["accepted"] for d in _decisions(run) if d["step_type"] == "judged"}
    assert judged == {"c1": True, "c2": False, "c3": False, "c4": False}
    result = facts["team_build"]
    assert (result["winner"], result["seed_test"], result["test"]) == ("c1", 1.0, 1.0)
    assert result["stopped_by"] == f"no better candidate in {IDLE_BUILDS} builds in a row"
    assert "# built by task" in (run / repo_change.EMIT_FILE).read_text()


def test_the_approved_new_tests_grade_every_build_and_ride_in_the_winner_s_emission(
        tmp_path, sealed):
    """The design step's new tests (``team/tests/``) are laid over every graded tree: a
    seed that passes its own tests fails them, a build that meets the brief passes them and
    wins, and ``emit.txt`` carries them beside its change. Each builder's clone holds them
    and its request names them; the op's inputs record them."""
    run = make_run(tmp_path, calc=FIXED)
    (run / ops.NEW_TESTS).mkdir(parents=True)
    (run / ops.NEW_TESTS / "test_sub.py").write_text(SUB_TEST)
    seen: list[str] = []

    def write(task: int, clone: Path) -> None:
        seen.append((clone / "test_sub.py").read_text())
        (clone / "calc.py").write_text(f"{FIXED}{SUB}# task {task}\n")

    model = Scripted(write)
    facts = ops.run(_ctx(run), model)
    result = facts["team_build"]
    assert result["seed_test"] < 1.0 and result["test"] == 1.0
    files, deletes = parse_emission((run / repo_change.EMIT_FILE).read_text())
    assert files["test_sub.py"] == SUB_TEST and SUB in files["calc.py"] and not deletes
    assert seen and set(seen) == {SUB_TEST}
    assert all("test_sub.py" in prompt for prompt in model.prompts("build"))
    inputs = json.loads((run / ops.FOLDER / ops.INPUTS).read_text())
    assert inputs["new_tests"] == ["test_sub.py"] and inputs["new_tests_sha256"]


def test_a_seed_that_passes_with_no_rubric_and_no_new_test_is_refused_before_any_model_call(
        tmp_path, sealed):
    """The seed passes its tests and the grader has neither a rubric nor an approved new
    test: no build could do better, and the first that still passes -- one that only edits
    a README -- would win, so the op refuses before any model is asked, saying why and what
    gives the team an aim. New tests the seed passes too are no aim either."""
    run = make_run(tmp_path, calc=FIXED)
    model = Scripted(lambda task, clone: (clone / "README.md").write_text("Better.\n"))
    with pytest.raises(ValueError, match=r"the team has nothing to aim at: the seed already "
                                         r"passes every test the grader runs \(unittest: 2 of 2 "
                                         r"tests passed, 0 failed\), and there is no approved new "
                                         r"test, and the grader has no rubric"):
        ops.run(_ctx(run), model)
    (run / ops.NEW_TESTS).mkdir(parents=True)
    (run / ops.NEW_TESTS / "test_more.py").write_text(TESTS.replace("Calc", "More"))
    with pytest.raises(ValueError, match="even with the approved new tests laid over it"):
        ops.run(_ctx(run), model)
    assert model.calls == [] and not (run / repo_change.EMIT_FILE).exists()


def test_a_build_whose_run_names_other_tests_is_refused_on_the_board_and_the_team_goes_on(
        run, sealed):
    """The first build pads the run with passing tests in a package's ``__init__.py``: it
    is refused, the reason on the board for later builds, and the search goes on to a build
    that fixes the calculator, which wins."""
    builds: list[int] = []
    padding = ("import unittest\n\n\nclass Extra(unittest.TestCase):\n"
               + "".join(f"    def test_{n}(self):\n        pass\n\n" for n in range(5)))

    def write(task: int, clone: Path) -> None:
        builds.append(task)
        if len(builds) == 1:
            (clone / "extra").mkdir()
            (clone / "extra" / "__init__.py").write_text(padding)
        else:
            fix_all(task, clone)

    model = Scripted(write)
    facts = ops.run(_ctx(run, team_builds=1), model)
    [refused] = [d for d in _decisions(run) if d["step_type"] == "refused"]
    assert ("its test run named 5 tests outside the seed's and the approved ones"
            in refused["reasons"][0])
    assert facts["team_build"]["test"] == 1.0 and facts["team_build"]["graded"] == 1
    later = [prompt for prompt in model.prompts("build")[1:] + model.prompts("review")
             if "tests outside the seed's and the approved ones" in prompt]
    assert later, "the refusal is on the board later requests show"


def test_a_build_that_leaves_a_file_where_an_approved_test_goes_is_refused_and_the_team_goes_on(
        run, sealed):
    """The first build turns the approved tests' folder into a file: that build is refused,
    and the search goes on to a build that writes ``sub``, which wins."""
    (run / ops.NEW_TESTS / "tests").mkdir(parents=True)
    (run / ops.NEW_TESTS / "tests" / "__init__.py").write_text("")
    (run / ops.NEW_TESTS / "tests" / "test_sub.py").write_text(SUB_TEST)
    builds: list[int] = []

    def write(task: int, clone: Path) -> None:
        builds.append(task)
        if len(builds) == 1:
            shutil.rmtree(clone / "tests")
            (clone / "tests").write_text("not a folder\n")
        else:
            (clone / "calc.py").write_text(FIXED + SUB)

    facts = ops.run(_ctx(run, team_builds=1), Scripted(write))
    [refused] = [d for d in _decisions(run) if d["step_type"] == "refused"]
    assert "tests is where the approved new test tests/__init__.py goes" in refused["reasons"][0]
    assert facts["team_build"]["test"] == 1.0


def test_team_files_changed_since_the_gate_showed_them_are_refused_before_any_model_call(
        run, sealed):
    """The strategy gate's card records what it showed of the team's files
    (``team/approved.json``, among the gate's reads, so the person's verdict is bound to
    it): an approved new test changed after it, or that record gone once the gate has
    answered, stops the op before any model is asked."""
    (run / ops.NEW_TESTS).mkdir(parents=True)
    (run / ops.NEW_TESTS / "test_sub.py").write_text(SUB_TEST)
    gate_ops.show_team(RunContext(run))
    assert json.loads((run / ops.APPROVED).read_text())["new_tests_sha256"]
    (run / ops.NEW_TESTS / "test_sub.py").write_text(SUB_TEST.replace("2)", "3)"))
    model = Scripted(lambda task, clone: None)
    with pytest.raises(ValueError, match=r"team_build: the approved new tests \(team/tests/\) "
                                         r"changed since the strategy gate showed them"):
        ops.run(_ctx(run), model)
    (run / ops.APPROVED).unlink()
    Ledger(run).verdict(APPROVAL, "approve", approval=True)
    with pytest.raises(ValueError, match=r"the strategy gate has answered, but its record of "
                                         r"the team's files it showed \(team/approved.json\) "
                                         r"is gone"):
        ops.run(_ctx(run), model)
    assert model.calls == []


def test_work_a_build_left_in_a_git_stash_is_on_the_board_and_in_the_op_s_summary(run, sealed):
    """A build that stashes its work leaves nothing in its folder, so it builds nothing; the
    stashed file is named in its decision and in a board note later requests show, and the
    op's summary counts it."""
    builds: list[int] = []

    def write(task: int, clone: Path) -> None:
        builds.append(task)
        fix_all(task, clone)
        if len(builds) == 1:
            subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com",
                            "stash", "-q"], cwd=clone, check=True)

    model = Scripted(write)
    facts = ops.run(_ctx(run, team_builds=1), model)
    named = "calc.py (in a git stash the session left, not in the folder)"
    [failed] = [d for d in _decisions(run) if d.get("dropped")]
    assert failed["step_type"] == "build_unchanged" and failed["dropped"] == [named]
    assert facts["team_build"]["not_carried"] == 1
    assert facts["emit"].endswith("; 1 file the builds left not carried (stashed, or ignored "
                                  "by git: see the board)")
    later = [prompt for prompt in model.prompts("build")[1:] + model.prompts("review")
             if "work not carried" in prompt]
    assert later and f"1 file not carried: {named}" in later[0]


def test_a_person_s_steering_reaches_the_board_as_a_note_a_later_request_shows(run, sealed):
    """A constraint the person adds to the run's intent ledger while the team works goes
    on the board as a steering note at the next task boundary, and the next request's
    board view shows it; every request carries the ledger itself too."""
    Ledger.seed(run, "Make add and mul work.")

    def before(key: tuple, count: int) -> None:
        if key[0] == "research":
            Ledger(run).note("constraint", "Keep calc.py free of imports.")

    model = Scripted(fix_all, before=before)
    ops.run(_ctx(run, team_builds=1), model)

    research = model.prompts("research")
    assert "[steering]" not in research[0]
    later = model.prompts("strategize")[0]
    assert "[steering] The person said (constraint): Keep calc.py free of imports." in later
    assert "What the user has said" in later and "Keep calc.py free of imports." in later
    steering = [d for d in _decisions(run) if d["step_type"] == "steering"]
    assert [(d["kind"], d["source"], d["landed"]) for d in steering] == [
        ("constraint", "user-relayed", ["n2"])]


def test_requests_show_train_evidence_the_test_command_s_own_output(run, sealed):
    """What a stage and a build are shown of a candidate's grading is the test command's
    own output and the failing tests it names -- the train side -- with the command and
    the brief."""
    model = Scripted(fix_all)
    ops.run(_ctx(run, team_builds=1), model)
    research = model.prompts("research")[0]
    assert "Brief: Make add and mul in calc.py add and multiply." in research
    assert COMMAND in research and "FAILED (failures=2)" in research
    assert ("always with the seed's own test files and test runner configuration (files named "
            "test*.py") in research
    assert "output counts" not in research and "vitest's" not in research, (
        "no request says which lines of the output the grader counts")
    assert "test_add (test_calc.Calc.test_add)" in research or "test_add" in research
    build = model.prompts("build")[0]
    assert "train score 0" in build and "AssertionError: 0 != 5" in build
    assert "git " not in build and "`git" not in build and "stash" not in build, (
        "a sealed shell may not run git, so no build is told to")
    build_call = next(c for c in model.calls if c["key"][0] == "build")
    assert build_call["system"].startswith("You are one agent in a team of agents changing")


def test_a_budget_stop_ends_the_op_with_the_best_so_far(run, sealed):
    """The shared budget runs out on a call after the first build was graded: the search
    ends at once, and the op writes the best candidate so far."""
    def before(key: tuple, count: int) -> None:
        graded = run / ops.FOLDER / ops.CHECKS / "c1.txt"
        if graded.is_file():
            raise BudgetExhausted("token budget exhausted")

    model = Scripted(fix_all, before=before)
    facts = ops.run(_ctx(run, team_builds=4), model)
    assert facts["team_build"]["winner"] == "c1"
    assert facts["team_build"]["stopped_by"] == "token budget exhausted"
    assert (run / repo_change.EMIT_FILE).read_text().startswith("===FILE: calc.py===\n")
    stop = next(d for d in _decisions(run) if d["step_type"] == "stop")
    assert stop["reason"] == "token budget exhausted"


def test_a_budget_stop_before_any_build_beat_the_seed_goes_on_as_it_is(run, sealed):
    """With no winner, the stop goes on; and a run resumed after it ends on the same stop
    (the journal keeps it), asking nothing."""
    def before(key: tuple, count: int) -> None:
        raise BudgetExhausted("elapsed-time budget exhausted", limit="max_elapsed_s")

    with pytest.raises(BudgetExhausted, match="elapsed-time budget exhausted"):
        ops.run(_ctx(run), Scripted(fix_all, before=before))
    assert not (run / repo_change.EMIT_FILE).exists()
    again = Scripted(fix_all)
    with pytest.raises(BudgetExhausted, match="elapsed-time budget exhausted") as stopped:
        ops.run(_ctx(run), again)
    assert stopped.value.limit == "max_elapsed_s" and again.calls == []


def test_a_search_that_beats_no_seed_fails_saying_so(run, sealed):
    model = Scripted(lambda task, clone: (clone / "notes.txt").write_text(f"task {task}\n"))
    with pytest.raises(ValueError, match=r"no build beat the seed's tests \(test score 0.0: "
                                         r"unittest: 0 of 2 tests passed, 2 failed\), nor passed"):
        ops.run(_ctx(run), model)
    assert not (run / repo_change.EMIT_FILE).exists()


def test_a_run_resumed_after_its_search_only_writes_its_emission_again(run, sealed):
    first = Scripted(fix_all)
    ops.run(_ctx(run), first)
    emitted = (run / repo_change.EMIT_FILE).read_text()
    (run / repo_change.EMIT_FILE).unlink()

    again = Scripted(fix_all)
    facts = ops.run(_ctx(run), again)
    assert again.calls == [] and (run / repo_change.EMIT_FILE).read_text() == emitted
    assert facts["team_build"]["winner"] == "c1"
    assert [d["step_type"] for d in _decisions(run)].count("start") == 1


def test_a_run_killed_mid_search_resumes_from_its_state_file_naming_candidates_as_before(
        run, sealed):
    """Killed during its second build (after the first was graded and journaled), the op
    resumes from its state file: the build is chosen again as the same task, its candidate
    gets the next id, and nothing is graded twice."""
    class Killed(BaseException):
        pass

    def before(key: tuple, count: int) -> None:
        if key[:2] == ("build", 6):
            raise Killed()

    with pytest.raises(Killed):
        ops.run(_ctx(run), Scripted(fix_all, before=before))
    saved = json.loads((run / ops.FOLDER / ops.STATE).read_text())
    assert sorted(saved["grader"]["graded"]) == ["c0", "c1"]
    assert (saved["engine"]["task"], saved["workspace"]["made"]) == (5, 1)

    again = Scripted(fix_all)
    facts = ops.run(_ctx(run), again)
    assert [c["key"][:2] for c in again.calls][0] == ("build", 6)
    judged = [d["child"] for d in _decisions(run) if d["step_type"] == "judged"]
    assert judged == ["c1", "c2"] and facts["team_build"]["graded"] == 2


def test_a_later_visit_starts_afresh_with_an_earlier_one_s_trace_set_aside(run, sealed):
    """A state file for another key (the brief changed: a later visit, on a new attempt)
    is set aside with its trace and gradings, so the new team's trace numbers its tasks
    alone; each visit says what it ran with."""
    ops.run(_ctx(run, team_builds=1), Scripted(fix_all))
    first = _decisions(run)
    (run / "team").mkdir()
    (run / ops.BRIEF).write_text("Make add and mul work, and keep calc.py short.\n")
    ops.run(_ctx(run, team_builds=1), Scripted(fix_all))
    folder = run / ops.FOLDER
    earlier = folder / ops.EARLIER / "1"
    assert sorted(p.name for p in earlier.iterdir()) == [ops.CHECKS, ops.STATE, ops.TRACE]
    assert [d["step_type"] for d in _decisions(run)].count("start") == 1
    kept = [json.loads(line) for line in (earlier / ops.TRACE).read_text().splitlines()]
    assert [d for d in kept if d["type"] == "decision"] == first
    said = json.loads((folder / ops.INPUTS).read_text())
    assert (said["command"], said["knobs"]["team_builds"]) == (COMMAND, 1)


NOTE = "STEER-NOTE: keep calc.py free of imports."


def _killed_after_a_note(run: Path) -> None:
    """A team, approved at the strategy gate, whose first build makes a person add ``NOTE``
    to the run's ledger, killed during its second build, after the note is on its board."""
    class Killed(BaseException):
        pass

    def before(key: tuple, count: int) -> None:
        if key[:2] == ("build", 4):
            Ledger(run).note("constraint", NOTE)
        if key[:2] == ("build", 6):
            raise Killed()

    gate_ops.show_team(RunContext(run))
    Ledger(run).verdict(APPROVAL, "proceed", approval=True)
    with pytest.raises(Killed):
        ops.run(_ctx(run), Scripted(fix_all, before=before))
    assert any(d["step_type"] == "steering" for d in _decisions(run))


def test_an_earlier_team_still_running_on_the_journal_is_refused_by_its_process(run, sealed):
    """A dispatch of the op that a stop did not end still holds the journal's lock: the op
    dispatched again refuses before any model call, naming that process, and writes nothing
    beside it; once that process is gone, the lock is free."""
    _killed_after_a_note(run)
    folder = run / ops.FOLDER
    before = (folder / ops.STATE).read_text()
    holder = subprocess.Popen(
        [sys.executable, "-c",
         "import sys, time; from pathlib import Path; "
         "from refactory_packages.team_design import ops\n"
         "with ops.sole(Path(sys.argv[1])):\n    print('held', flush=True); time.sleep(600)",
         str(folder)], stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        model = Scripted(fix_all)
        with pytest.raises(ValueError, match=rf"process {holder.pid}, is still running and holds "
                                             rf"the team's journal \(team_build/\).*kill {holder.pid}"):
            ops.run(_ctx(run), model)
        assert model.calls == [] and (folder / ops.STATE).read_text() == before
    finally:
        holder.kill()
        holder.wait()
    with ops.sole(folder):
        assert (folder / ops.LOCK).read_text() == str(os.getpid())


@pytest.mark.parametrize("damage", ["unreadable", "another version", "does not load"])
def test_a_state_file_the_op_cannot_validate_is_set_aside_and_a_fresh_team_says_so(
        run, sealed, damage):
    """A state file that cannot be read, is another version's, or does not load back is
    never trusted: it is set aside with its trace and gradings, and a fresh team starts,
    saying on its output, its ``start`` decision and its facts where the earlier work is."""
    _killed_after_a_note(run)
    folder = run / ops.FOLDER
    state = folder / ops.STATE
    saved = json.loads(state.read_text())
    if damage == "unreadable":
        state.write_text("{not json")
    elif damage == "another version":
        state.write_text(json.dumps({**saved, "version": 99}))
    else:
        state.write_text(json.dumps({**saved, "engine": {**saved["engine"], "islands": "x"}}))
    damaged = state.read_text()
    facts = ops.run(_ctx(run), Scripted(fix_all))
    earlier = folder / ops.EARLIER / "1"
    assert (earlier / ops.STATE).read_text() == damaged
    said = facts["team_build"]["restarted"]
    assert said["set_aside"] == f"{ops.FOLDER}/{ops.EARLIER}/1" and said["why"]
    assert said["said"].startswith(f"the team's earlier work was set aside under "
                                   f"{ops.FOLDER}/{ops.EARLIER}/1 (")
    assert "; the team restarts (" in said["said"] and said["said"] in facts["emit"]
    [start] = [d for d in _decisions(run) if d["step_type"] == "start"]
    assert start["restarted"] == said


def test_a_team_that_restarts_puts_the_steering_said_to_the_earlier_one_on_its_boards(
        run, sealed):
    """What a person said to a team whose work was then set aside reaches the next team's
    builds as a steering note on its boards, read again from the run's ledger, where core
    keeps it, never from the set-aside board."""
    _killed_after_a_note(run)
    (run / ops.FOLDER / ops.STATE).write_text("{not json")
    again = Scripted(fix_all)
    ops.run(_ctx(run), again)
    landed = [d for d in _decisions(run) if d["step_type"] == "steering"]
    assert [d["kind"] for d in landed] == ["constraint"]
    builds = again.prompts("build")
    assert builds and all(f"The person said (constraint)" in prompt and NOTE in prompt
                          for prompt in builds)


def test_a_fresh_team_takes_what_was_said_before_its_approval_as_seen(run, sealed):
    """A first visit is as it was: what the ledger holds from before the strategy gate's
    approval is in every request, and on no board."""
    Ledger(run).note("constraint", NOTE)
    gate_ops.show_team(RunContext(run))
    Ledger(run).verdict(APPROVAL, "proceed", approval=True)
    ops.run(_ctx(run), Scripted(fix_all))
    assert not [d for d in _decisions(run) if d["step_type"] == "steering"]


def test_the_op_refuses_before_anything_is_spent(run, tmp_path):
    model = Scripted(fix_all)
    bare = tmp_path / "bare"
    bare.mkdir()
    with pytest.raises(ValueError, match="this run has none"):
        ops.run(_ctx(bare), model)
    with pytest.raises(ValueError, match="the team_agents knob is a whole number from 1 to 16"):
        ops.run(_ctx(run, team_agents=0), model)
    (run / "team").mkdir()
    (run / ops.GRADER).write_text(json.dumps({"command": "no-such-command-here"}))
    with pytest.raises(ValueError, match=r"cannot grade the team's builds: on the seed, the "
                                         r"shell could not find it \(it exited 127\)"):
        ops.run(_ctx(run), model)
    (run / ops.GRADER).unlink()
    (run / ops.NEW_TESTS).mkdir()
    (run / ops.NEW_TESTS / "calc.py").write_text(FIXED)
    with pytest.raises(ValueError, match=r"team/tests/: an approved new test is a test file, "
                                         r"and calc.py is not one"):
        ops.run(_ctx(run), model)
    (run / ops.NEW_TESTS / "calc.py").unlink()
    (run / ops.NEW_TESTS / "tests").mkdir()
    (run / ops.NEW_TESTS / "tests" / "test new.py").write_text(SUB_TEST)
    with pytest.raises(ValueError, match=r"the winner's change could not carry every approved "
                                         r"new test, so the team does not start: 'tests/test "
                                         r"new.py' has a whitespace"):
        ops.run(_ctx(run), model)
    (run / ops.NEW_TESTS / "tests" / "test new.py").unlink()
    (run / "brief.json").write_text(json.dumps({"name": "calc", "brief": "Do it."}))
    with pytest.raises(ValueError, match=r"runs a test command \(team/grader.json, or the "
                                         r"run's --check\)"):
        ops.run(_ctx(run), model)
    assert model.calls == []
