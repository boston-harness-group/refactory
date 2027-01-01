"""A test command's score (``refactory_packages/team_design/pass_fraction.py``,
akashgit/refactory#14).

The team's grader scores a design run's candidate by the fraction of the seed's tests that
pass: counted by the command's report or, for a command that writes none, by the final
summary its output ends with (an earlier one counts nothing); over as many tests as the
seed's run counted, a test beyond them taken off the passed ones; a non-zero exit with every counted test passing counted as one
more failure; and, for the seed, the exit status deciding when nothing is counted.
"""

from __future__ import annotations

import pytest

from refactory_packages.team_design.pass_fraction import counted, score

PYTEST = "tests/test_a.py ..F.\n=========== 1 failed, 3 passed, 2 skipped in 0.12s ===========\n"
PYTEST_Q = "....FE\n2 failed, 4 passed, 1 error, 1 warning in 1.03s\n"
UNITTEST = ("F.\n" + "=" * 70 + "\nFAIL: test_mul (test_calc.Calc.test_mul)\n" + "-" * 70
            + "\nAssertionError: 0 != 6\n\n" + "-" * 70
            + "\nRan 4 tests in 0.001s\n\nFAILED (failures=1, errors=1, skipped=1)\n")
VITEST = " Test Files  1 failed | 1 passed (2)\n      Tests  2 failed | 5 passed (7)\n"
JEST = "Tests:       1 failed, 3 passed, 4 total\nSnapshots:   0 total\n"
NODE = "# tests 6\n# suites 0\n# pass 5\n# fail 1\n# cancelled 0\n"
CARGO = "test result: FAILED. 3 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out\n"


@pytest.mark.parametrize(("output", "passed", "failed", "runner"), [
    (PYTEST, 3, 1, "pytest"),
    (PYTEST_Q, 4, 3, "pytest"),
    (UNITTEST, 1, 2, "unittest"),
    ("..\n" + "-" * 70 + "\nRan 2 tests in 0.000s\n\nOK\n", 2, 0, "unittest"),
    (VITEST, 5, 2, "vitest"),
    (JEST, 3, 1, "jest"),
    (NODE, 5, 1, "node"),
    ("ℹ tests 3\nℹ pass 3\nℹ fail 0\n", 3, 0, "node"),
    (CARGO, 3, 1, "cargo"),
    ("\x1b[32m3 passed\x1b[0m in 0.40s\n", 3, 0, "pytest"),
    ("no tests ran in 0.01s\n", 0, 0, "pytest"),
])
def test_each_runner_s_summary_is_counted(output, passed, failed, runner):
    found = counted(output)
    assert found is not None
    assert (found.passed, found.failed, found.runners) == (passed, failed, (runner,))


def test_only_the_final_summary_counts_and_the_score_is_passed_over_counted():
    """A summary printed before the last one -- by a candidate's own code, say -- counts
    nothing."""
    fake = "Ran 99 tests in 0.001s\n\nOK\n"
    found = counted(fake + PYTEST)
    assert (found.passed, found.failed, found.runners) == (3, 1, ("pytest",))
    assert counted(PYTEST + VITEST).runners == ("vitest",)
    value, how = score(counted(PYTEST + VITEST), 1)
    assert value == pytest.approx(5 / 7)
    assert how == "vitest: 5 passed, 2 failed"


def test_a_candidate_is_never_scored_over_fewer_tests_than_the_seed_s():
    """A seed's test the candidate's run did not count -- skipped, never collected --
    counts as failed; a candidate that counts none scores 0 whatever its exit."""
    value, how = score(counted(PYTEST), 1, floor=8)
    assert value == pytest.approx(3 / 8)
    assert how == "pytest: 3 passed, 1 failed, and 4 of the seed's tests not counted"
    assert score(counted("built ok\n"), 0, floor=8) == (
        0.0, "no test counted (the seed's run counted 8); the command exited 0")
    # Two tests beyond the seed's two are taken off the passed ones
    # (``test_each_test_counted_beyond_the_seed_s_is_taken_off_the_passed_ones``).
    assert score(counted(PYTEST), 1, floor=2)[0] == pytest.approx(1 / 2)


def test_each_test_counted_beyond_the_seed_s_is_taken_off_the_passed_ones():
    """With no ids a new test cannot be told from the seed's: a build that adds four tests
    that always pass, where the runner finds them and no rule sets them aside, would score
    7 of 8 over a seed's 3 of 4. Over the seed's count it scores what the seed does; a test
    of its own that fails lowers its score."""
    padded = counted("tests/test_a.py ..F.....\n=== 1 failed, 7 passed in 0.12s ===\n")
    value, how = score(padded, 1, floor=4)
    assert value == pytest.approx(3 / 4)
    assert how == ("pytest: 7 passed, 1 failed, and 4 tests beyond the seed's 4 not counted "
                   "as passed")
    assert score(counted("=== 2 failed, 3 passed in 0.1s ===\n"), 1, floor=4)[0] == (
        pytest.approx(2 / 4))
    assert score(counted(PYTEST), 1, floor=4) == score(counted(PYTEST), 1)

def test_a_command_asked_for_a_report_that_wrote_none_scores_zero():
    assert score(None, 0, reported=True) == (0.0, "the command wrote no test report; it "
                                                  "exited 0")


def test_a_failing_exit_with_every_counted_test_passing_counts_one_more_failure():
    """A coverage floor, or a second suite that crashed before its summary: never 1."""
    output = "5 passed in 0.2s\nFAIL Required test coverage of 90% not reached\n"
    assert score(counted(output), 0) == (1.0, "pytest: 5 passed, 0 failed")
    value, how = score(counted(output), 1)
    assert value == pytest.approx(5 / 6)
    assert how == "pytest: 5 passed, 0 failed, and the command exited 1"


@pytest.mark.parametrize(("output", "code", "expected"), [
    ("built ok\n", 0, 1.0),
    ("Traceback (most recent call last):\nImportError: no module\n", 1, 0.0),
    ("no tests ran in 0.01s\n", 5, 0.0),
    ("0 passed in 0.01s\n", 0, 1.0),
])
def test_with_no_test_counted_the_exit_status_decides(output, code, expected):
    value, how = score(counted(output), code)
    assert value == expected
    assert how == f"no test counted; the command exited {code}"


def test_a_command_that_ran_over_its_time_scores_zero():
    assert score(counted(PYTEST), None) == (0.0, "the command ran over its time")
    assert score(counted("3 passed in 0.1s"), 0, timed_out=True)[0] == 0.0
