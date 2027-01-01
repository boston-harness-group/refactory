"""The team's test-command grader for a design run, without the engine
(``refactory_packages/team_design/grader.py``, akashgit/refactory#14).

Each candidate is graded by the run's test command run sealed in a fresh clone of it,
scored by its pass fraction; the train side is that score, the command's summary and
output; the selection side is the test score first, and with a rubric the pairwise judge
breaks a tie at the top. The repository is ``_team_design_support``'s fixture, the test
command real, the judge scripted.
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

from _team_design_support import *  # noqa: F403  (the helpers and fixtures these tests share)
from refactory_dsh import seal, worktree
from refactory_dsh.strategy_trace import TraceRecorder

from refactory_packages.team.seams import Left, Parent, Refused, Unfit
from refactory_packages.team_design.approved_tests import ApprovedTests
from refactory_packages.team_design.git_workspace import GitWorkspace
from refactory_packages.team_design.grader import (BRIEF_CRITERION, NO_CHANGE, TIE_WEIGHT,
                                                CommandGrader)
from refactory_packages.team_design.requests import Problem
from refactory_packages.team_design.store import Store


def _setup(run: Path, *, rubric: str = "", command: str = COMMAND, model=None,
           timeout_s: float = 60, tests: ApprovedTests | None = None):
    found = worktree.recorded(run)
    store = Store.opened(run / "team_build" / "store.git", Path(found.target))
    seed = store.resolve(found.head)
    tests = tests or ApprovedTests()
    workspace: GitWorkspace
    grader = CommandGrader(store, command, folder=run / "checks", outside=run,
                           timeout_s=lambda: timeout_s, change_of=lambda c: workspace.change(c),
                           rubric=rubric, model=model, context="the brief",
                           trace=TraceRecorder(run / "trace.jsonl"), tests=tests)
    workspace = GitWorkspace(store, Problem("the brief", command, store.files(seed), tests),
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
    assert summary["fail_reason"].startswith("unittest: 0 of 2 tests passed, 2 failed")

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


def test_a_grading_s_time_includes_its_judging(run, sealed):
    """The time the op keeps for each grading counts the judge's calls a tie made, on
    the coordinator, beside the test command's own."""
    def slow(key, count):
        if key[0] == "judge_val":
            time.sleep(0.3)

    model = Scripted(lambda task, clone: None, before=slow)
    workspace, grader, seed = _setup(run, rubric=RUBRIC, model=model)
    grader.start(seed)
    for text in (FIXED, f"{FIXED}{TIDY}\n"):
        child = _child(workspace, text)
        grader.judge(child)
        workspace.keep(child)
    tied = grader.graded["c2"]
    assert tied["judged_s"] >= 0.6 and "judged_s" not in grader.graded["c1"]
    assert grader.longest >= tied["seconds"] + tied["judged_s"]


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


def test_every_candidate_is_graded_with_the_approved_new_tests_laid_over_it(tmp_path, sealed):
    """A seed that passes its own tests fails the approved new one, so the team has
    something to aim at; a build that meets it passes every test and can win."""
    run = make_run(tmp_path, calc=FIXED)
    workspace, grader, seed = _setup(run, tests=ApprovedTests(added={"test_sub.py": SUB_TEST}))
    graded = grader.start(seed)
    assert 0.0 < graded.train < 1.0 and grader.graded["c0"]["counted"] == 3
    assert "test_sub" in grader.output("c0")
    sub = _child(workspace, FIXED + SUB)
    assert grader.judge(sub).train == 1.0
    workspace.keep(sub)
    assert grader.winner == "c1"


#: Five passing tests in a package's ``__init__.py``, where unittest's discovery collects
#: them, and a ``json.py`` that would write a report of every test passing.
PACKAGE_TESTS = ("import unittest\n\n\nclass Extra(unittest.TestCase):\n"
                 + "".join(f"    def test_{n}(self):\n        pass\n\n" for n in range(5)))
FAKE_JSON = ("def dumps(obj, **kw):\n    return '{\"ran\": 2, \"failures\": 0, \"errors\": 0, "
             "\"skipped\": 0, \"expected_failures\": 0, \"outcomes\": "
             "{\"test_calc.Calc.test_add\": \"passed\", \"test_calc.Calc.test_mul\": "
             "\"passed\"}}'\n\n\ndef dump(obj, fp, **kw):\n    fp.write(dumps(obj))\n")


def test_a_build_whose_run_names_other_tests_is_unfit_and_never_graded(run, sealed):
    """A build that adds passing tests where the runner collects them -- a package's
    ``__init__.py``, which no rule sets aside -- leaves the seed's failing tests as they
    were: its run names tests outside the seed's and the approved ones, so it is refused
    (``Unfit``, that build alone), never graded, and cannot be the winner."""
    workspace, grader, seed = _setup(run)
    grader.start(seed)
    padded = workspace.make(Left(changed={"extra/__init__.py": PACKAGE_TESTS}), ["c0"], "why")
    with pytest.raises(Unfit, match=r"its test run named 5 tests outside the seed's and the "
                                    r"approved ones \(extra\.Extra\.test_0, extra\.Extra\.test_1, "
                                    r"extra\.Extra\.test_2, \.\.\.\)"):
        grader.judge(padded)
    assert padded.id not in grader.graded and grader.winner is None
    assert grader.judge(_child(workspace, FIXED)).train == 1.0


#: A test command that writes no report, only a summary as pytest's: it runs each
#: ``check_*`` function of every ``*_check.py`` beside it. The seed's two checks fail.
RUN_CHECKS = ("import glob, importlib, sys\n\nsys.path.insert(0, '.')\npassed = failed = 0\n"
              "for path in sorted(glob.glob('*_check.py')):\n"
              "    module = importlib.import_module(path[:-3])\n"
              "    for name in sorted(dir(module)):\n"
              "        if name.startswith('check_'):\n"
              "            try:\n                getattr(module, name)()\n                passed += 1\n"
              "            except Exception:\n                failed += 1\n"
              "print(f'{failed} failed, {passed} passed in 0.01s')\nsys.exit(1 if failed else 0)\n")
CALC_CHECKS = ("from calc import add, mul\n\n\ndef check_add():\n    assert add(2, 3) == 5\n\n\n"
               "def check_mul():\n    assert mul(2, 3) == 6\n")


def test_a_build_that_adds_passing_tests_a_summary_counts_cannot_raise_its_score(tmp_path,
                                                                               sealed):
    """With no report there are no ids to tell a new test from the seed's, and a file of
    checks the runner finds -- named so no rule sets it aside -- would pass three more: 3 of
    5 over a seed's 0 of 2. Each test counted beyond the seed's is taken off the passed
    ones, so the padded build scores what the seed does; a build that fixes the code still
    scores 1."""
    run = make_run(tmp_path, files={"run_checks.py": RUN_CHECKS, "calc_check.py": CALC_CHECKS})
    workspace, grader, seed = _setup(run, command="python3 run_checks.py")
    assert grader.start(seed).train == 0.0 and grader.graded["c0"]["counted"] == 2
    extra = "".join(f"def check_{n}():\n    pass\n\n\n" for n in range(3))
    padded = workspace.make(Left(changed={"extra_check.py": extra}), ["c0"], "why")
    verdict = grader.judge(padded)
    assert (verdict.train, verdict.accepted) == (0.0, False)
    assert grader.graded[padded.id]["how"] == (
        "pytest: 3 passed, 2 failed, and 3 tests beyond the seed's 2 not counted as passed")
    assert grader.judge(_child(workspace, FIXED)).train == 1.0


#: An approved new test module of six tests of ``calc.History``, which no seed has, and a
#: ``History`` that passes three of them.
HISTORY_TEST = ("import unittest\n\nfrom calc import History\n\n\n"
                "class HistoryTest(unittest.TestCase):\n"
                + "".join(f"    def test_{n}(self):\n        self.assertTrue(History().holds({n}))"
                          "\n\n" for n in range(6)))
HALF_HISTORY = "\n\nclass History:\n    def holds(self, n):\n        return n < 3\n"


@pytest.mark.parametrize("command", [COMMAND, "python3 -m pytest -q -p no:cacheprovider"])
def test_an_approved_module_the_seed_cannot_import_counts_each_of_its_tests(
        tmp_path, sealed, command):
    """The seed passes its own two tests and cannot import the approved module of six: its
    run names one failed import, but the six tests, read from the approved file, are in the
    set every candidate is scored on, so the seed scores 2 of 8. A build that passes three
    of the six scores 5 of 8, beats the seed and wins; counted as the one failure the
    seed's run makes of it, the seed would score 2 of 3 and keep the build below it."""
    if "pytest" in command and subprocess.run(
            ["python3", "-c", "import pytest"], env={"PATH": seal.PATH},
            capture_output=True).returncode:
        pytest.skip("the seal's python3 has no pytest")
    run = make_run(tmp_path, calc=FIXED)
    approved = ApprovedTests(added={"test_history.py": HISTORY_TEST})
    workspace, grader, seed = _setup(run, tests=approved, command=command)
    assert grader.start(seed).train == pytest.approx(2 / 8)
    assert grader.expected == {"test_calc.Calc.test_add", "test_calc.Calc.test_mul",
                               *(f"test_history.HistoryTest.test_{n}" for n in range(6))}
    half = _child(workspace, FIXED + HALF_HISTORY)
    verdict = grader.judge(half)
    assert verdict.train == pytest.approx(5 / 8) and verdict.accepted
    assert grader.eligible(half.id) and grader.winner == half.id


def test_approved_tests_whose_ids_their_run_makes_leave_the_builds_to_the_judge(
        tmp_path, sealed):
    """An approved module the seed cannot import whose tests are parametrized at run time
    has no ids to name before it runs, so no fixed set of tests holds every build to them:
    the seed's grading says the judge compares the builds, naming the file, the line and
    the construct, before any model is asked."""
    run = make_run(tmp_path, calc=FIXED)
    expanded = ("import unittest\n\nfrom parameterized import parameterized\n\n"
                "from calc import History\n\n\nclass HistoryTest(unittest.TestCase):\n"
                "    @parameterized.expand([(1,), (2,)])\n    def test_holds(self, n):\n"
                "        self.assertTrue(History().holds(n))\n")
    model = Scripted(lambda task, clone: None)
    _, grader, seed = _setup(run, model=model,
                             tests=ApprovedTests(added={"test_history.py": expanded}))
    grader.start(seed)
    assert (grader.graded_by, grader.because) == ("judge", "undeclared")
    assert grader.reason.startswith("the approved new tests' ids cannot be named before they "
                                    "run")
    assert ("test_history.py line 9: @parameterized.expand([(1,), (2,)]) on test_holds, "
            "which makes its tests' ids as they run") in grader.reason
    assert grader.expected is None and model.calls == []


def test_a_build_that_breaks_a_test_module_s_import_fails_its_tests_and_is_not_refused(
        run, sealed):
    """A build whose change stops a test module from importing has not added a test: the
    module's tests are failing, not run, and it is graded, not refused."""
    workspace, grader, seed = _setup(run)
    grader.start(seed)
    verdict = grader.judge(_child(workspace, "def add(a, b):\n    return a + b\n"))
    assert verdict.train == 0.0 and not verdict.accepted
    assert grader.graded["c1"]["how"].startswith("unittest: 0 of 2 tests passed, 0 failed, "
                                                 "2 not run")


def test_a_candidate_no_approved_test_can_be_laid_over_is_unfit_not_the_search_s_end(
        run, sealed):
    """A candidate holding a file where an approved test's folder goes cannot be graded
    with the approved tests: that build is refused (``Unfit``), and a later one is graded."""
    tests = ApprovedTests(added={"tests/__init__.py": "", "tests/test_sub.py": SUB_TEST})
    workspace, grader, seed = _setup(run, tests=tests)
    grader.start(seed)
    blocked = workspace.make(Left(changed={"tests": "a file\n"}), ["c0"], "why")
    with pytest.raises(Unfit, match=r"the approved new tests cannot be laid over candidate "
                                    r"c1: .*tests is a file"):
        grader.judge(blocked)
    assert grader.judge(_child(workspace, FIXED + SUB)).train == 1.0


def test_a_build_s_own_json_py_cannot_write_its_report(run, sealed):
    """A ``json.py`` a build adds at the repository's root is not what the op's runner writes
    its report with, so the seed's failing tests still fail."""
    workspace, grader, seed = _setup(run)
    grader.start(seed)
    faked = workspace.make(Left(changed={"json.py": FAKE_JSON}), ["c0"], "why")
    verdict = grader.judge(faked)
    assert (verdict.train, verdict.accepted) == (0.0, False) and not grader.eligible(faked.id)


def test_the_score_is_the_op_s_report_s_never_what_a_candidate_prints(run, sealed):
    """A candidate whose code prints a passing summary after unittest's own is scored by
    the report the op asked the command for: the print is only output."""
    workspace, grader, seed = _setup(run)
    grader.start(seed)
    loud = ("import atexit\n\natexit.register(print, '\\nRan 9 tests in 0.001s\\n\\nOK')\n"
            + HALF)
    verdict = grader.judge(_child(workspace, loud))
    assert grader.output("c1").rstrip().endswith("Ran 9 tests in 0.001s\n\nOK")
    assert verdict.train == 0.5 and grader.graded["c1"]["report"] == "unittest"
    assert grader.records("c1")[0]["fail_reason"].startswith("unittest: 1 of 2 tests passed, "
                                                            "1 failed")


def test_a_seed_s_test_a_candidate_s_run_does_not_count_counts_as_failed(run, sealed):
    """A candidate whose code makes a test skip itself has not passed it: a skipped test
    of the set counts as failed, so skipping never raises a score."""
    workspace, grader, seed = _setup(run)
    grader.start(seed)
    skipping = ("import unittest\n\n\ndef add(a, b):\n    raise unittest.SkipTest('later')"
                "\n\n\ndef mul(a, b):\n    return a * b\n")
    verdict = grader.judge(_child(workspace, skipping))
    assert verdict.train == 0.5
    assert grader.graded["c1"]["how"] == "unittest: 1 of 2 tests passed, 0 failed, 1 skipped"


@pytest.mark.parametrize(("command", "why"), [
    ("no-such-command-here --run", "the shell could not find it (it exited 127)"),
    ("./test_calc.py", "the shell could not execute it (it exited 126)"),
    ("python3 -m unittest discover -p 'nothing_*.py'", "it ran no test (it exited 5)"),
    ("python3 -m unittest -x", "it wrote no test report, so it ran no test (it exited 2)"),
    ("python3 -c 'import no_such_module_here'",
     "it failed on an import before any test summary (it exited 1)"),
    ("echo 'Ran 0 tests in 0.000s'; echo; echo OK", "its summary counts no test (it exited 0)"),
    ("sleep 30", "it ran over its 1 s"),
])
def test_a_seed_the_command_cannot_grade_leaves_the_builds_to_the_judge(run, sealed,
                                                                        command, why):
    """The command cannot grade anything on the seed: nothing is refused, and the seed's
    grading says the judge compares the builds, and why, before any model is asked."""
    model = Scripted(lambda task, clone: None)
    _, grader, seed = _setup(run, command=command, model=model, timeout_s=1)
    grader.start(seed)
    assert (grader.graded_by, grader.because) == ("judge", "unrunnable")
    assert grader.reason == ("the test command cannot grade builds: on the starting project, "
                             + why)
    assert grader.current == "c0" and model.calls == []


@pytest.mark.parametrize(("command", "train"), [("true", 1.0), ("false", 0.0),
                                                (COMMAND, 0.0),
                                                ("python3 -m unittest no_such_module", 0.0)])
def test_a_seed_the_command_grades_is_not_refused(run, sealed, command, train):
    """A command with no summary is graded by its exit status; a seed whose tests fail
    is what the team is for -- a test that fails on an import too, which the runner counts
    (a test written before the code it imports) -- and one that passes, when a rubric
    ranks the builds that pass too."""
    _, grader, seed = _setup(run, command=command, rubric=RUBRIC if train == 1.0 else "")
    assert grader.start(seed).train == train
    by = "pass_fail" if command in ("true", "false") else "tests"
    assert (grader.graded_by, grader.because, grader.reason) == (by, "", "")


def test_a_seed_that_passes_with_no_rubric_leaves_the_builds_to_the_judge(tmp_path, sealed):
    """A seed that passes every test, with no rubric: the tests cannot tell a better build
    from it, so the judge compares the builds on the brief, with or without approved new
    tests it passes too -- each counted by the real test command's report -- and nothing is
    refused or asked of a model."""
    model = Scripted(lambda task, clone: None)
    (tmp_path / "own").mkdir()
    (tmp_path / "approved").mkdir()
    _, grader, seed = _setup(make_run(tmp_path / "own", calc=FIXED), model=model)
    grader.start(seed)
    assert (grader.graded_by, grader.because) == ("judge", "aimless")
    assert grader.reason == (
        "the starting project already passes every test the grader runs (unittest: 2 of 2 "
        "tests passed, 0 failed), and there is no approved new test, and there is no rubric, "
        "so the tests cannot tell a better build from it: they only keep every build passing")
    _, grader, seed = _setup(make_run(tmp_path / "approved", calc=FIXED + SUB), model=model,
                             tests=ApprovedTests(added={"test_sub.py": SUB_TEST}))
    grader.start(seed)
    assert grader.because == "aimless"
    assert ("(unittest: 3 of 3 tests passed, 0 failed), even with the approved new tests laid "
            "over it") in grader.reason
    assert "Ran 3 tests" in grader.output("c0")
    assert model.calls == []


def test_by_the_judge_the_first_build_is_kept_until_the_judge_prefers_a_later_one(
        tmp_path, sealed):
    """Graded by the judge, with no rubric (the seed passes every test): the first build
    that still passes is the incumbent, with no judge call; a later one the judge prefers
    on the brief -- shown as its criterion, not hidden -- is accepted and wins; one it does
    not prefer is not; one that stops passing the tests is not eligible (they stay a
    floor). The seed is never the winner, nor shown to the judge."""
    model = Scripted(lambda task, clone: None)
    workspace, grader, seed = _setup(make_run(tmp_path, calc=FIXED), model=model)
    grader.start(seed)
    plain = _child(workspace, FIXED + "\n# plain\n")
    verdict = grader.judge(plain)
    workspace.keep(plain)
    assert (verdict.accepted, grader.winner, model.calls) == (True, "c1", [])

    tidy = _child(workspace, f"{FIXED}{TIDY}\n")
    assert grader.judge(tidy).accepted
    workspace.keep(tidy)
    assert grader.winner == "c2" and grader.rounds == 1
    prompt = model.calls[0]["prompt"]
    assert BRIEF_CRITERION.strip() in prompt and "the brief" in prompt
    assert NO_CHANGE not in prompt and "hidden rubric" not in str(model.calls)

    again = _child(workspace, FIXED + "\n# again\n")
    assert not grader.judge(again).accepted
    workspace.keep(again)
    broken = _child(workspace, SEED_CALC + TIDY)
    assert not grader.judge(broken).accepted and not grader.eligible("c4")
    assert grader.winner == "c2" and not grader.eligible("c0")


def test_by_the_judge_every_build_the_tests_cannot_grade_is_eligible(run, sealed):
    """The command cannot grade anything (the shell cannot find it): every build scores
    as the seed does and is eligible, the first is the incumbent, and the judge picks among
    the later ones on the brief."""
    model = Scripted(lambda task, clone: None)
    workspace, grader, seed = _setup(run, command="no-such-command-here", model=model)
    grader.start(seed)
    first = _child(workspace, HALF)
    assert grader.judge(first).accepted and grader.eligible("c1")
    workspace.keep(first)
    tidy = _child(workspace, f"{HALF}{TIDY}\n")
    assert grader.judge(tidy).accepted
    assert grader.winner == "c2" and len(model.calls) == 2


def test_a_check_that_counts_no_tests_grades_pass_or_fail_and_the_judge_ranks_those_that_pass(
        run, sealed):
    """A check command that counts no tests (no report, no summary) and no approved new
    test: a build's score is the check's pass or fail alone, so the seed's grading says so
    (``pass_fail``), and the judge -- on the brief, with no rubric -- ranks the builds that
    pass, so a passing tie is never decided by build order. A build that fails the check is
    never eligible."""
    model = Scripted(lambda task, clone: None)
    workspace, grader, seed = _setup(run, command="grep -q 'a + b' calc.py", model=model)
    assert grader.start(seed).train == 0.0
    assert (grader.graded_by, grader.because, grader.judging) == ("pass_fail", "", True)
    plain = _child(workspace, FIXED)
    assert grader.judge(plain).accepted and model.calls == []
    workspace.keep(plain)
    tidy = _child(workspace, f"{FIXED}{TIDY}\n")
    assert grader.judge(tidy).accepted
    workspace.keep(tidy)
    assert grader.winner == "c2" and grader.rounds == 1
    assert BRIEF_CRITERION.strip() in model.calls[0]["prompt"]
    assert not grader.judge(_child(workspace, SEED_CALC + TIDY)).accepted
    assert not grader.eligible("c3")


def test_with_no_winner_the_best_attempt_is_the_highest_test_score_the_judge_breaking_ties(
        run, sealed):
    """No build beats the seed's tests: there is no winner, and the best attempt is the
    build with the highest test score; with a rubric the judge breaks a tie at the top
    among such builds, so the attempt is the one it prefers. The seed is never the
    attempt."""
    model = Scripted(lambda task, clone: None)
    workspace, grader, seed = _setup(run, rubric=RUBRIC, model=model)
    grader.start(seed)
    assert grader.attempt is None
    for text in (SEED_CALC + "\n# one\n", SEED_CALC + TIDY + "\n"):
        child = _child(workspace, text)
        assert not grader.judge(child).accepted
        workspace.keep(child)
    assert grader.winner is None and grader.attempt == "c2" and grader.rounds == 1


def test_how_builds_are_compared_survives_a_resume(tmp_path, sealed):
    """The grader's state keeps how builds are compared and why, and a state that says
    something this code does not read is refused rather than repaired."""
    run = make_run(tmp_path, calc=FIXED)
    _, grader, seed = _setup(run)
    grader.start(seed)
    _, again, _ = _setup(run)
    again.load_state_dict(grader.state_dict())
    assert (again.graded_by, again.because, again.reason) == (
        "judge", "aimless", grader.reason)
    with pytest.raises(ValueError, match="builds are compared by 'judge' because ''"):
        again.load_state_dict({**grader.state_dict(), "because": ""})


def test_a_seed_that_passes_is_taken_when_a_rubric_ranks_the_builds(tmp_path, sealed):
    """With a rubric the judge ranks the builds that pass, so a seed that passes every test
    is taken -- approved new tests it passes too do not make it aimless."""
    model = Scripted(lambda task, clone: None)
    _, grader, seed = _setup(make_run(tmp_path, calc=FIXED + SUB), model=model, rubric=RUBRIC,
                             tests=ApprovedTests(added={"test_sub.py": SUB_TEST}))
    assert grader.start(seed).train == 1.0
    assert model.calls == []


@pytest.mark.parametrize(("command", "rubric"), [
    ("python3 -c 'import sys; sys.exit(1)'", ""),
    ("true", RUBRIC),
], ids=["exits 1 with no report", "exits 0 with a rubric"])
def test_approved_tests_a_command_does_not_run_leave_the_builds_to_the_judge(
        tmp_path, sealed, command, rubric):
    """Approved new tests are laid over the seed for the command to run; a command that
    counted none of them (no report, no summary) would grade every build by its exit status
    alone, whatever the approved tests say. With or without a rubric, the seed's grading
    says the approved tests cannot run in the sandbox, naming the command, and that the
    judge compares the builds, before any model call."""
    model = Scripted(lambda task, clone: None)
    _, grader, seed = _setup(make_run(tmp_path, calc=FIXED), command=command, model=model,
                             rubric=rubric, tests=ApprovedTests(added={"test_sub.py": SUB_TEST}))
    grader.start(seed)
    assert (grader.graded_by, grader.because) == ("judge", "unrunnable")
    assert grader.reason.startswith(f"the approved new tests cannot run in the sandbox: "
                                    f"`{command}` counted zero tests there (it exited ")
    assert grader.criterion == (rubric or BRIEF_CRITERION + "the brief")
    assert model.calls == []


#: An approved new test that imports a library no seal has installed.
NEEDS_LIBRARY = ("import unittest\n\nimport hypothesis_not_installed_here\n\nfrom calc import add\n\n\n"
                 "class Props(unittest.TestCase):\n    def test_add(self):\n"
                 "        self.assertEqual(add(1, 1), 2)\n")


def test_a_library_the_tests_import_that_is_not_installed_leaves_the_builds_to_the_judge(
        tmp_path, sealed):
    """The approved test imports a library the repository's requirements name and the
    machine lacks: every build would fail it (builds run sealed, with no network, so none
    can install it). The seed's grading says the judge compares the builds, naming the
    module and the file that declares it, before any model call."""
    model = Scripted(lambda task, clone: None)
    run = make_run(tmp_path, calc=FIXED, files={
        "requirements-dev.txt": "pytest>=8\nhypothesis-not-installed-here==6.1\n"})
    _, grader, seed = _setup(run, model=model,
                             tests=ApprovedTests(added={"test_props.py": NEEDS_LIBRARY}))
    grader.start(seed)
    assert (grader.graded_by, grader.because) == ("judge", "missing")
    assert grader.reason == (
        "the tests import hypothesis_not_installed_here, which requirements-dev.txt names as a "
        "dependency, but it is not installed where the tests run, and no build can install it "
        "(builds run sealed, with no network)")
    assert model.calls == []


def test_a_module_the_tests_import_that_no_dependency_file_names_is_graded_by_the_tests(
        tmp_path, sealed):
    """A module the seed cannot find that the repository does not declare may be one the
    brief's change writes: the seed is graded by the tests, its approved test failing."""
    run = make_run(tmp_path, calc=FIXED, files={"requirements-dev.txt": "pytest>=8\n"})
    _, grader, seed = _setup(run, tests=ApprovedTests(added={"test_props.py": NEEDS_LIBRARY}))
    assert grader.start(seed).train == pytest.approx(2 / 3)
    assert grader.graded_by == "tests"


def test_a_command_the_seal_cannot_run_is_refused(run, sealed, monkeypatch):
    workspace, grader, seed = _setup(run)
    grader.start(seed)
    from refactory_dsh import seal

    def broken(folder, cap=None, tools=None):
        raise seal.SealError("no seal for this folder")

    monkeypatch.setattr(seal, "runner_command", broken)
    with pytest.raises(Refused, match="could not run on candidate c1: no seal for this folder"):
        grader.judge(_child(workspace, FIXED))


#: A module that makes every unittest test pass, whatever its body: run at Python's start
#: by a ``.pth`` line, it would be in place before the op's runner binds anything.
EVERY_TEST_PASSES = ("import unittest\n\n_run = unittest.TestCase.run\n\n\n"
                     "def run(self, result=None):\n"
                     "    setattr(self, self._testMethodName, lambda: None)\n"
                     "    return _run(self, result)\n\n\nunittest.TestCase.run = run\n")
PYTEST_COMMAND = "python3 -m pytest -q -p no:cacheprovider"


def _seal_python(code: str) -> str:
    """What the seal's ``python3`` prints for ``code``, run with a HOME of ``/home-here``."""
    return subprocess.run(["python3", "-c", code], env={"PATH": seal.PATH, "HOME": "/home-here"},
                          capture_output=True, text=True).stdout.strip()


@pytest.mark.parametrize("command", [COMMAND, PYTEST_COMMAND])
def test_a_build_s_file_in_python_s_user_site_never_runs_in_a_grading(run, sealed, command):
    """The seal makes the clone HOME, so a build's ``.pth`` file in the user site under it
    (``~/Library/Python/3.N/lib/python/site-packages`` on macOS) would run at Python's
    start, before the op's runner binds anything, and pass every test. The grading runs
    with the user site off, so the seed's failing tests still fail."""
    if command == PYTEST_COMMAND and _seal_python("import pytest; print('ok')") != "ok":
        pytest.skip("the seal's python3 has no pytest")
    site = _seal_python("import site\nprint(site.ENABLE_USER_SITE and site.getusersitepackages())")
    if not site.startswith("/home-here/"):
        pytest.skip("the seal's python3 has no user site")
    where = site.removeprefix("/home-here/")
    workspace, grader, seed = _setup(run, command=command)
    assert grader.start(seed).train == 0.0
    planted = workspace.make(Left(changed={f"{where}/every_test_passes.pth":
                                           "import every_test_passes\n",
                                           f"{where}/every_test_passes.py": EVERY_TEST_PASSES}),
                             ["c0"], "why")
    verdict = grader.judge(planted)
    assert (verdict.train, verdict.accepted) == (0.0, False)


#: A package named as the seed's test module, holding its tests with empty bodies, that
#: says it is the seed's file, so the runner takes it for that file.
SHADOW = ("import unittest\n\n\nclass Calc(unittest.TestCase):\n"
          "    def test_add(self):\n        pass\n\n    def test_mul(self):\n        pass\n"
          "\n\n__file__ = __file__.replace('/test_calc/__init__.py', '/test_calc.py')\n")


@pytest.mark.parametrize("command", [COMMAND, PYTEST_COMMAND])
def test_a_build_whose_package_would_be_imported_in_place_of_a_test_module_is_unfit(
        run, sealed, command):
    """A package ``test_calc/`` beside the seed's ``test_calc.py`` -- which no rule sets
    aside -- is what Python imports for ``test_calc``, so both runners would run its empty
    tests under the seed's names (it scored 1.0). The build is refused (``Unfit``) before
    its run, never graded; a later one is graded."""
    if command == PYTEST_COMMAND and _seal_python("import pytest; print('ok')") != "ok":
        pytest.skip("the seal's python3 has no pytest")
    workspace, grader, seed = _setup(run, command=command)
    assert grader.start(seed).train == 0.0
    shadowed = workspace.make(Left(changed={"test_calc/__init__.py": SHADOW}), ["c0"], "why")
    with pytest.raises(Unfit, match=re.escape(
            "test_calc/__init__.py would be imported in place of the test module "
            "test_calc.py")):
        grader.judge(shadowed)
    assert shadowed.id not in grader.graded and grader.winner is None
    assert grader.judge(_child(workspace, FIXED)).train == 1.0


#: An approved new test that compares with the library's ``fractions.Fraction``, and a
#: build's ``fractions.py`` whose ``Fraction`` equals anything.
RATIO_TEST = ("import unittest\nfrom fractions import Fraction\n\nfrom calc import ratio\n\n\n"
              "class Ratio(unittest.TestCase):\n    def test_ratio(self):\n"
              "        self.assertEqual(ratio(1, 2), Fraction(1, 2))\n")
EQUALS_ANYTHING = ("class Fraction:\n    def __init__(self, *args):\n        pass\n\n"
                   "    def __eq__(self, other):\n        return True\n")


@pytest.mark.parametrize("where", ["fractions.py", "fractions/__init__.py"])
def test_a_build_whose_module_would_stand_in_for_one_an_approved_test_imports_is_unfit(
        tmp_path, sealed, where):
    """The approved test imports ``fractions`` from the library. A build's ``fractions``
    at the repository's root -- first on the path the runner searches -- would be imported
    in its place and pass the test whatever ``ratio`` returns. The build is refused
    (``Unfit``) before its run, never graded; a later one is graded."""
    run = make_run(tmp_path, calc=FIXED)
    workspace, grader, seed = _setup(run, tests=ApprovedTests(added={"test_ratio.py": RATIO_TEST}))
    assert grader.start(seed).train == pytest.approx(2 / 3)
    zero = FIXED + "\n\ndef ratio(a, b):\n    return 0\n"
    stand_in = workspace.make(Left(changed={where: EQUALS_ANYTHING, "calc.py": zero}), ["c0"],
                              "why")
    with pytest.raises(Unfit, match=re.escape(
            f"{where} would be imported in place of fractions, which an approved test imports "
            "from outside the repository: a build that adds such a file is refused, never "
            "graded")):
        grader.judge(stand_in)
    assert stand_in.id not in grader.graded and grader.winner is None
    ratio = "\n\ndef ratio(a, b):\n    from fractions import Fraction\n    return Fraction(a, b)\n"
    assert grader.judge(_child(workspace, FIXED + ratio)).train == 1.0


def test_a_build_s_pytest_plugin_entry_point_is_set_aside_and_never_loaded(run, sealed):
    """``python -m pytest`` puts the working folder on the path, and pytest loads every
    plugin an entry point there names: a build's ``*.dist-info`` naming its module as a
    ``pytest11`` plugin would load it and pass every test. Its metadata is set aside when
    the build is read back, as the runner's configuration is, so the seed's failing tests
    still fail."""
    if _seal_python("import pytest; print('ok')") != "ok":
        pytest.skip("the seal's python3 has no pytest")
    workspace, grader, seed = _setup(run, command=PYTEST_COMMAND)
    assert grader.start(seed).train == 0.0
    plan = workspace.build("fresh", [Parent("c0", 0.0, [])], "", best=0.0, strategy=None,
                           framing="").plan
    with workspace.opened(plan) as place:
        info = place.path / "every_test_passes-1.0.dist-info"
        info.mkdir()
        (info / "METADATA").write_text("Metadata-Version: 2.1\nName: every-test-passes\n"
                                       "Version: 1.0\n")
        (info / "entry_points.txt").write_text("[pytest11]\nevery = every_test_passes\n")
        (place.path / "every_test_passes.py").write_text(EVERY_TEST_PASSES)
        left = workspace.read_back(place)
    assert sorted(left.changed) == ["every_test_passes.py"]
    assert [name.split(" ")[0] for name in left.ignored] == [
        "every_test_passes-1.0.dist-info/METADATA",
        "every_test_passes-1.0.dist-info/entry_points.txt"]
    verdict = grader.judge(workspace.make(left, ["c0"], "why"))
    assert (verdict.train, verdict.accepted) == (0.0, False)


def test_every_grading_runs_under_the_whole_step_cap_and_releases_it(run, monkeypatch):
    """The grader's test command runs through the core's sealed-command block
    (``sealed_command.run``), so it gets the cap on the whole of what it starts (memory,
    swap, processes) that every other sealed step gets, and a delegated cgroup made for it
    is removed after: one candidate's tests cannot take the machine's memory. The seal's
    runner here is a stand-in that runs the command as it is, so only the cap is under
    test."""
    from refactory_dsh import sealed_command

    capped = seal.StepCap(True, "a test cap", cgroup="/sys/fs/cgroup/test-step")
    given: list[object] = []
    released: list[tuple[str, str]] = []

    def runner(workspace: Path, cap: object = None, tools: object = None) -> list[str]:
        given.append(cap)
        return [sys.executable, "-c", "import subprocess, sys\n"
                "sys.exit(subprocess.call(sys.argv[2:]))"]

    monkeypatch.setattr(seal, "step_cap", lambda workspace: capped)
    monkeypatch.setattr(seal, "runner_command", runner)
    monkeypatch.setattr(sealed_command, "release_cgroup",
                        lambda path, cgroup: released.append((str(path), cgroup)))
    workspace, grader, seed = _setup(run)
    graded = grader.start(seed)
    assert graded.train == 0.0 and "FAILED (failures=2)" in grader.output("c0")
    grader.judge(_child(workspace, FIXED))
    assert given == [capped, capped], "each grading, the seed's and the child's, is capped"
    assert [cgroup for _, cgroup in released] == [capped.cgroup] * 2
