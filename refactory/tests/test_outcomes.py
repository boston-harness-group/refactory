"""`refactory_dsh.outcomes`: a test or script that failed told from one that crashed (C41).

c1_m4, d2_m3 and d1_m5 built tools that counted a crashing test (a ``NameError`` on fixed
code, an exit 1 from a crash) as a reproduced bug. Each classification is run for real,
on a small pytest project written here.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

from refactory_dsh import activity, outcomes
from refactory_dsh.outcomes import run_script, run_tests


def _project(tmp_path: Path, **files: str) -> Path:
    root = tmp_path / "repo"
    root.mkdir(parents=True)
    for name, text in files.items():
        (root / name).write_text(text)
    return root


def _only(outcome: outcomes.TestOutcome) -> outcomes.TestCase:
    [test] = outcome.tests
    return test


def test_an_assertion_is_a_failure_for_the_right_reason(tmp_path):
    repo = _project(tmp_path, **{"test_bug.py": "def test_bug():\n    assert 1 == 2\n"})
    outcome = run_tests(["test_bug.py"], cwd=repo)
    test = _only(outcome)
    assert (test.outcome, test.error_type) == ("failed", "AssertionError")
    assert outcome.failed_for_the_right_reason and not outcome.all_passed
    assert outcome.crashed == [] and outcome.returncode == 1
    assert "failed for the right reason" in outcome.summary


def test_pytest_fail_and_an_explicit_assertion_error_are_failures(tmp_path):
    repo = _project(tmp_path, **{"test_f.py": (
        "import pytest\n\ndef test_fail():\n    pytest.fail('boom')\n\n"
        "def test_raise():\n    raise AssertionError('explicit')\n")})
    outcome = run_tests(["test_f.py"], cwd=repo)
    assert [(t.outcome, t.error_type) for t in outcome.tests] == [
        ("failed", "Failed"), ("failed", "AssertionError")]
    assert outcome.failed_for_the_right_reason


def test_a_name_error_in_a_test_body_is_a_crash(tmp_path):
    """d2_m3: a NameError on fixed code counted as "defect caught"."""
    repo = _project(tmp_path, **{"test_n.py": "def test_n():\n    undefined_name\n"})
    outcome = run_tests(["test_n.py"], cwd=repo)
    test = _only(outcome)
    assert (test.outcome, test.error_type) == ("crashed", "NameError")
    assert not outcome.failed_for_the_right_reason and not outcome.all_passed
    assert outcome.crashed[0]["type"] == "NameError"
    assert "crashed" in outcome.summary and "NameError" in outcome.summary


def test_one_crash_beside_a_real_failure_is_not_the_right_reason(tmp_path):
    repo = _project(tmp_path, **{"test_m.py": (
        "def test_real():\n    assert 0\n\ndef test_crash():\n    raise ValueError('x')\n")})
    outcome = run_tests(["test_m.py"], cwd=repo)
    assert len(outcome.failed) == 1 and [c["type"] for c in outcome.crashed] == ["ValueError"]
    assert not outcome.failed_for_the_right_reason


def test_an_import_error_at_collection_is_a_crash(tmp_path):
    repo = _project(tmp_path, **{"test_i.py": "import no_such_module\n\ndef test_i():\n    pass\n"})
    outcome = run_tests(["test_i.py"], cwd=repo)
    assert not outcome.failed_for_the_right_reason and not outcome.all_passed
    types = {c["type"] for c in outcome.crashed}
    assert "PytestExit2" in types and outcome.failed == []
    assert any(t.outcome == "crashed" for t in outcome.tests)


def test_a_syntax_error_is_a_crash(tmp_path):
    repo = _project(tmp_path, **{"test_s.py": "def test_s(:\n    pass\n"})
    outcome = run_tests(["test_s.py"], cwd=repo)
    assert outcome.crashed and not outcome.failed_for_the_right_reason
    assert outcome.returncode == 2


def test_a_fixture_error_is_a_crash(tmp_path):
    repo = _project(tmp_path, **{"test_x.py": (
        "import pytest\n\n@pytest.fixture\ndef broken():\n    raise RuntimeError('setup')\n\n"
        "def test_x(broken):\n    assert False\n")})
    outcome = run_tests(["test_x.py"], cwd=repo)
    test = _only(outcome)
    assert (test.outcome, test.error_type) == ("crashed", "RuntimeError")
    assert not outcome.failed_for_the_right_reason


def test_no_tests_is_a_crash(tmp_path):
    repo = _project(tmp_path, **{"test_none.py": "x = 1\n"})
    outcome = run_tests(["test_none.py"], cwd=repo)
    assert outcome.tests == [] and outcome.returncode == 5
    assert [c["type"] for c in outcome.crashed] == ["PytestExit5"]
    assert not outcome.all_passed and not outcome.failed_for_the_right_reason


def test_an_xfail_and_a_skip_are_neither_failures_nor_crashes(tmp_path):
    repo = _project(tmp_path, **{"test_k.py": (
        "import pytest\n\n@pytest.mark.xfail\ndef test_x():\n    assert False\n\n"
        "def test_skip():\n    pytest.skip('later')\n\ndef test_ok():\n    assert True\n")})
    outcome = run_tests(["test_k.py"], cwd=repo)
    assert [t.outcome for t in outcome.tests] == ["xfailed", "skipped", "passed"]
    assert outcome.all_passed and not outcome.failed and not outcome.crashed
    only_skips = _project(tmp_path / "s", **{"test_s.py": (
        "import pytest\n\ndef test_skip():\n    pytest.skip('later')\n")})
    skipped = run_tests(["test_s.py"], cwd=only_skips)
    assert not skipped.all_passed and not skipped.failed_for_the_right_reason


def test_every_test_passing(tmp_path):
    repo = _project(tmp_path, **{"test_p.py": "def test_a():\n    pass\n\ndef test_b():\n    pass\n"})
    outcome = run_tests(["test_p.py"], cwd=repo)
    assert outcome.all_passed and outcome.summary.startswith("2 passed; every test passed")


def test_pytest_missing_is_a_crash(tmp_path):
    """An interpreter without pytest writes no report: a crash, never a verdict."""
    repo = _project(tmp_path, **{"test_p.py": "def test_a():\n    assert 0\n"})
    bare = tmp_path / "bare-python"
    bare.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I -S "$@"\n')
    bare.chmod(0o755)
    outcome = run_tests(["test_p.py"], cwd=repo, python=str(bare))
    assert [c["type"] for c in outcome.crashed] == ["NoReport"]
    assert "pytest" in outcome.crashed[0]["message"]
    assert not outcome.failed_for_the_right_reason


def test_a_hung_test_is_stopped_for_inactivity_and_is_a_crash(tmp_path):
    repo = _project(tmp_path, **{"test_h.py": "import time\n\ndef test_h():\n    time.sleep(60)\n"})
    started = time.monotonic()
    outcome = run_tests(["test_h.py"], cwd=repo, inactivity_s=3)
    assert time.monotonic() - started < 30
    assert outcome.stopped == "inactivity"
    assert [c["type"] for c in outcome.crashed] == ["Stopped"]
    assert not outcome.failed_for_the_right_reason and not outcome.all_passed


def test_a_test_that_keeps_writing_is_not_stopped(tmp_path):
    """The limit is on silence, not on time: a test that prints as it works runs past it."""
    repo = _project(tmp_path, **{"test_w.py": (
        "import sys, time\n\ndef test_w():\n    for _ in range(6):\n"
        "        sys.stderr.write('.'); sys.stderr.flush(); time.sleep(1)\n")})
    outcome = run_tests(["test_w.py", "-s"], cwd=repo, inactivity_s=3)
    assert outcome.stopped == "" and outcome.all_passed, outcome.summary


def test_output_marks_a_watched_run_as_working(tmp_path, monkeypatch):
    watch = tmp_path / "watch"
    monkeypatch.setenv(activity.WATCH_ENV, str(watch))
    monkeypatch.setattr(activity, "_last_mark", [float("-inf")])
    repo = _project(tmp_path, **{"test_p.py": "def test_a():\n    pass\n"})
    run_tests(["test_p.py"], cwd=repo)
    assert (watch / activity.MARK).is_file()


def test_an_unreadable_report_is_a_crash(tmp_path, monkeypatch):
    repo = _project(tmp_path, **{"test_p.py": "def test_a():\n    pass\n"})
    real = outcomes._read_report

    def garbled(report):
        report.write_text("<testsuites><testcase")
        return real(report)

    monkeypatch.setattr(outcomes, "_read_report", garbled)
    outcome = run_tests(["test_p.py"], cwd=repo)
    assert [c["type"] for c in outcome.crashed] == ["BadReport"]
    assert not outcome.all_passed


# ── run_script ─────────────────────────────────────────────────────────────────────


def test_a_script_that_exits_1_on_purpose_is_not_a_crash(tmp_path):
    outcome = run_script([sys.executable, "-c", "import sys; print('not reproduced'); sys.exit(1)"],
                         cwd=tmp_path)
    assert (outcome.returncode, outcome.crashed, outcome.failed_on_purpose) == (1, False, True)
    assert "not reproduced" in outcome.stdout


def test_a_script_that_crashes_is_told_from_one_that_fails(tmp_path):
    """d1_m5: "a crashing reproducer exits 1, same as fixed"."""
    outcome = run_script([sys.executable, "-c", "undefined_name"], cwd=tmp_path)
    assert (outcome.returncode, outcome.crashed, outcome.failed_on_purpose) == (1, True, False)
    assert outcome.error_type == "NameError" and "undefined_name" in outcome.message
    assert outcome.summary.startswith("crashed (exit 1): NameError")


def test_a_shell_command_and_a_clean_exit(tmp_path):
    ok = run_script("echo done", cwd=tmp_path)
    assert (ok.returncode, ok.crashed, ok.failed_on_purpose) == (0, False, False)
    assert ok.stdout.strip() == "done"


def test_a_system_exit_with_a_message_is_on_purpose(tmp_path):
    outcome = run_script([sys.executable, "-c", "import sys; sys.exit('bad input')"], cwd=tmp_path)
    assert (outcome.returncode, outcome.crashed) == (1, False)


def test_a_hung_script_is_stopped_for_inactivity(tmp_path):
    started = time.monotonic()
    outcome = run_script([sys.executable, "-c", "import time; time.sleep(60)"], cwd=tmp_path,
                         inactivity_s=2)
    assert time.monotonic() - started < 30
    assert outcome.stopped == "inactivity" and outcome.crashed


def test_a_command_that_cannot_start_is_a_crash_not_an_exception(tmp_path):
    outcome = run_script(["/no/such/program"], cwd=tmp_path)
    assert outcome.returncode is None and outcome.crashed
    assert outcome.error_type == "FileNotFoundError" and not outcome.failed_on_purpose


def test_env_is_added_to_the_environment(tmp_path):
    outcome = run_script([sys.executable, "-c", "import os; print(os.environ['PROBE'], "
                          "'PATH' in os.environ)"], cwd=tmp_path, env={"PROBE": "seen"})
    assert outcome.stdout.split() == ["seen", "True"]
    assert os.environ.get("PROBE") is None


def test_a_failure_is_classified_whatever_traceback_style_is_asked_for(tmp_path):
    """``--tb=no`` leaves the report no traceback: the message alone still says it was an
    assertion, and a crash still reads as one."""
    repo = _project(tmp_path, **{"test_t.py": (
        "def test_real():\n    assert 1 == 2\n\ndef test_crash():\n    undefined_name\n")})
    outcome = run_tests(["test_t.py", "--tb=no"], cwd=repo)
    assert [(t.outcome, t.error_type) for t in outcome.tests] == [
        ("failed", "AssertionError"), ("crashed", "NameError")]


@pytest.mark.parametrize("name", ["create", "edit", "create_fast", "edit_fast"])
def test_every_builder_is_told_to_use_it_and_every_reviewer_to_flag_a_hand_rolled_verdict(name):
    """The builders' rules (`BUILT_TOOL_RULES`, shared by create, edit and their fast
    variants) show the helper, and only attributes it has; the reviewers' half flags a
    verdict taken from an exit code or parsed output."""
    import re

    from refactory_dsh import build_loop, fast
    from refactory_dsh.create import BUILT_TOOL_REVIEW, BUILT_TOOL_RULES, CreateMode
    from refactory_dsh.edit import EditMode

    mode_class = {"create": CreateMode, "edit": EditMode, "create_fast": fast.CreateFastMode,
                  "edit_fast": fast.EditFastMode}[name]
    nodes = mode_class().build().nodes
    assert "from refactory_dsh.outcomes import run_tests, run_script" in nodes["emit"].prompt_template
    example = BUILT_TOOL_RULES.split("```python\n", 1)[1].split("```", 1)[0]
    named = [attribute for line in example.splitlines() if "#" in line
             for attribute in re.findall(r"\.(\w+)", line.split("#", 1)[1])]
    assert named
    for attribute in named:
        assert hasattr(outcomes.TestOutcome, attribute) or hasattr(
            outcomes.ScriptOutcome, attribute), attribute
    assert "refactory_dsh.outcomes" in BUILT_TOOL_REVIEW
    reviewers = build_loop.REVIEWERS if not name.endswith("_fast") else ("focused_qa",)
    for reviewer in reviewers:
        assert "not from `refactory_dsh.outcomes`, is a finding" in nodes[reviewer].prompt_template
