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
from refactory_dsh.outcomes import _strip_pytest_prefix, run_script, run_tests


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
    # The collection error is the file's own entry (pytest goes on past it).
    assert [(t.nodeid, t.outcome, t.error_type) for t in outcome.tests] == [
        ("test_i.py", "crashed", "ModuleNotFoundError")]
    assert outcome.failed == [] and outcome.returncode == 1


def test_a_syntax_error_is_a_crash(tmp_path):
    repo = _project(tmp_path, **{"test_s.py": "def test_s(:\n    pass\n"})
    outcome = run_tests(["test_s.py"], cwd=repo)
    assert not outcome.failed_for_the_right_reason
    assert [(t.nodeid, t.outcome, t.error_type) for t in outcome.tests] == [
        ("test_s.py", "crashed", "SyntaxError")]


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
    assert outcome.all_passed and outcome.summary == "2 passed; every judged test passed"
    assert [t.nodeid for t in outcome.tests] == ["test_p.py::test_a", "test_p.py::test_b"]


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

# ── C41 review: judged tests, node ids, script crashes, cleanup ─────────────────────


def _tests_folder(tmp_path: Path) -> Path:
    """A test writer's repository: an old failing test, a new passing one, and a file that
    does not collect."""
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "tests/test_old.py").write_text(
        "def test_old():\n    assert 0\n\nclass TestKept:\n    def test_m(self):\n        pass\n")
    (repo / "tests/test_new.py").write_text("def test_new():\n    pass\n")
    (repo / "tests/test_broken.py").write_text("import no_such_module\n")
    return repo


def test_only_the_judged_test_counts(tmp_path):
    """The test-writer case: an old failing test does not make the new passing one a
    caught bug. Only the judged test counts; the others are reported."""
    repo = _tests_folder(tmp_path)
    everything = run_tests(["tests"], cwd=repo)
    assert not everything.all_passed and not everything.failed_for_the_right_reason
    outcome = run_tests(["tests"], cwd=repo, judge=["tests/test_new.py::test_new"])
    assert outcome.all_passed and not outcome.failed_for_the_right_reason
    assert outcome.crashed == []
    assert sorted(t.nodeid for t in outcome.not_judged) == [
        "tests/test_broken.py", "tests/test_old.py::TestKept::test_m",
        "tests/test_old.py::test_old"]
    assert outcome.summary.endswith("every judged test passed; 3 other test(s) not judged")
    old = run_tests(["tests"], cwd=repo, judge=["tests/test_old.py::test_old"])
    assert old.failed_for_the_right_reason


def test_a_judged_file_or_folder_and_an_absolute_path(tmp_path):
    repo = _tests_folder(tmp_path)
    by_file = run_tests(["tests"], cwd=repo, judge=["tests/test_old.py"])
    assert [t.nodeid for t in by_file.failed] == ["tests/test_old.py::test_old"]
    assert by_file.failed_for_the_right_reason
    absolute = run_tests(["tests"], cwd=repo, judge=[str(repo / "tests/test_new.py")])
    assert absolute.all_passed
    folder = run_tests(["tests"], cwd=repo, judge=["tests"])
    assert not folder.all_passed and folder.crashed[0]["test"] == "tests/test_broken.py"


def test_a_judged_test_that_was_not_collected_is_a_crash(tmp_path):
    repo = _tests_folder(tmp_path)
    outcome = run_tests(["tests"], cwd=repo, judge=["tests/test_new.py::test_gone"])
    assert outcome.crashed == [{"test": "tests/test_new.py::test_gone", "type": "NotCollected",
                                "message": "no test by this name was collected"}]
    assert not outcome.all_passed and not outcome.failed_for_the_right_reason
    broken = run_tests(["tests"], cwd=repo, judge=["tests/test_broken.py"])
    assert [c["type"] for c in broken.crashed] == ["ModuleNotFoundError"]


def test_a_mixed_pass_and_fail_is_not_all_passed(tmp_path):
    repo = _project(tmp_path, **{"test_m.py": "def test_a():\n    pass\n\ndef test_b():\n    assert 0\n"})
    outcome = run_tests(["test_m.py"], cwd=repo)
    assert not outcome.all_passed and outcome.failed_for_the_right_reason
    assert outcome.summary == ("1 passed, 1 failed; failed for the right reason (an "
                               "assertion), nothing crashed")


def test_a_crash_summary_names_the_test_and_the_exception(tmp_path):
    repo = _project(tmp_path, **{"test_n.py": "def test_n():\n    undefined_name\n"})
    outcome = run_tests(["test_n.py"], cwd=repo)
    assert outcome.summary == ("1 crashed; crashed: test_n.py::test_n: NameError: NameError: "
                               "name 'undefined_name' is not defined")


def test_a_strict_xfail_that_passes_is_an_unexpected_pass_failure(tmp_path):
    repo = _project(tmp_path, **{"test_x.py": (
        "import pytest\n\n@pytest.mark.xfail(strict=True)\ndef test_x():\n    pass\n")})
    test = _only(run_tests(["test_x.py"], cwd=repo))
    assert (test.outcome, test.error_type) == ("failed", "UnexpectedPass")


@pytest.mark.parametrize("args, kind", [(["--no-such-option"], "PytestExit4")])
def test_pytest_s_own_exits_are_crashes(tmp_path, args, kind):
    repo = _project(tmp_path, **{"test_p.py": "def test_a():\n    pass\n"})
    outcome = run_tests(["test_p.py", *args], cwd=repo)
    assert kind in [c["type"] for c in outcome.crashed] and not outcome.all_passed


def test_a_signal_kill_of_pytest_is_a_crash(tmp_path):
    repo = _project(tmp_path, **{"test_k.py": "import os, signal\n\ndef test_k():\n"
                                              "    os.kill(os.getpid(), signal.SIGKILL)\n"})
    outcome = run_tests(["test_k.py"], cwd=repo)
    assert outcome.returncode == -9
    assert {c["type"] for c in outcome.crashed} >= {"Signal"}


def test_an_exit_1_with_no_test_in_the_report_is_a_crash(tmp_path):
    """A runner that writes an empty report and exits 1 says nothing about any test."""
    repo = _project(tmp_path, **{"test_p.py": "def test_a():\n    pass\n"})
    fake = tmp_path / "fake-python"
    fake.write_text('#!/bin/sh\nfor a in "$@"; do case "$a" in --junitxml=*) '
                    'printf "<testsuites/>" > "${a#--junitxml=}";; esac; done\nexit 1\n')
    fake.chmod(0o755)
    outcome = run_tests(["test_p.py"], cwd=repo, python=str(fake))
    assert [c["type"] for c in outcome.crashed] == ["Exit1"]


@pytest.mark.parametrize("code, kind", [
    ("raise ValueError('x')", "ValueError"),
    ("import json\nraise json.JSONDecodeError('bad', '', 0)", "JSONDecodeError"),
    ("try:\n    1/0\nexcept ZeroDivisionError:\n    raise KeyError('k')", "KeyError"),
    ("raise ExceptionGroup('boom', [ValueError('inner')])", "ExceptionGroup"),
    ("def f(:\n    pass", "SyntaxError"),
    ("if True:\nprint(1)", "IndentationError"),
])
def test_every_kind_of_python_crash_is_a_crash(tmp_path, code, kind):
    script = tmp_path / "s.py"
    script.write_text(code + "\n")
    outcome = run_script([sys.executable, str(script)], cwd=tmp_path)
    assert outcome.crashed and not outcome.failed_on_purpose
    assert outcome.error_type == kind, outcome.stderr


@pytest.mark.parametrize("argv, kind", [
    ([sys.executable, "missing.py"], "CannotStart"),
    ([sys.executable, "-m", "no_such_mod"], "CannotStart"),
    (["sh", "-c", "kill -11 $$"], "Signal"),
    (["sh", "-c", "kill -9 $$"], "Signal"),
    (["sh", "-c", "exit 126"], "Exit126"),
    ("no_such_command_anywhere", "Exit127"),
])
def test_a_script_python_cannot_start_or_a_signal_is_a_crash(tmp_path, argv, kind):
    outcome = run_script(argv, cwd=tmp_path)
    assert outcome.crashed and not outcome.failed_on_purpose, outcome
    assert outcome.error_type == kind


def test_a_traceback_on_a_clean_exit_is_not_a_crash(tmp_path):
    outcome = run_script([sys.executable, "-c", (
        "import traceback\ntry:\n    1/0\nexcept ZeroDivisionError:\n"
        "    traceback.print_exc()\n")], cwd=tmp_path)
    assert outcome.returncode == 0 and not outcome.crashed and "ZeroDivisionError" in outcome.stderr


def test_a_crash_after_a_flood_of_output_is_still_seen(tmp_path):
    """The outcome keeps each stream's end, where the traceback is."""
    outcome = run_script([sys.executable, "-c", (
        "import sys\nsys.stderr.write('x' * 2_000_000 + '\\n')\nraise ValueError('at the end')")],
        cwd=tmp_path)
    assert outcome.crashed and (outcome.error_type, outcome.message) == ("ValueError", "at the end")
    assert len(outcome.stderr.encode()) <= outcomes.TAIL_BYTES + 4
    assert outcome.stderr.rstrip().endswith("ValueError: at the end")


def test_a_run_that_ignores_sigterm_is_killed(tmp_path):
    started = time.monotonic()
    outcome = run_script([sys.executable, "-c", (
        "import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\ntime.sleep(60)")],
        cwd=tmp_path, inactivity_s=2)
    assert outcome.stopped == "inactivity" and time.monotonic() - started < 20


def test_a_background_child_holding_the_output_is_stopped(tmp_path):
    """The script exits at once but leaves a child holding its output: the run ends soon
    after, and the child is gone."""
    pid_file = tmp_path / "child.pid"
    started = time.monotonic()
    outcome = run_script(f"sleep 60 & echo $! > {pid_file}; exit 0", cwd=tmp_path)
    assert outcome.returncode == 0 and time.monotonic() - started < 20
    child = int(pid_file.read_text())
    time.sleep(0.5)
    with pytest.raises(ProcessLookupError):
        os.kill(child, 0)


def test_too_much_output_is_stopped_at_the_platform_s_limit(tmp_path, monkeypatch):
    from refactory_dsh import sandbox

    monkeypatch.setattr(sandbox, "OUTPUT_LIMIT_BYTES", 200_000)
    outcome = run_script([sys.executable, "-c", "while True:\n    print('x' * 1000)"],
                         cwd=tmp_path)
    assert outcome.stopped == "output_limit" and outcome.crashed


def test_an_interrupted_run_stops_what_it_started(tmp_path, monkeypatch):
    """A run interrupted while it waits (KeyboardInterrupt, a stop) stops its command."""
    pid_file = tmp_path / "pid"
    real_sleep = time.sleep
    calls = {"n": 0}

    def interrupted(seconds):
        calls["n"] += 1
        if calls["n"] > 5 and pid_file.exists() and "raised" not in calls:
            calls["raised"] = True  # once: the stop's own waits run as usual
            raise KeyboardInterrupt
        real_sleep(seconds)

    monkeypatch.setattr(outcomes.time, "sleep", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_script(f"echo $$ > {pid_file}; exec sleep 60", cwd=tmp_path)
    real_sleep(0.5)
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)


# ── C41 re-review: log lines, parametrized tests, judge paths ─────────────────────────


@pytest.mark.parametrize("logged", [
    "No module named 'plugins.optional'; running without it",
    "python3: can't open file 'cache.json', using defaults",
    "SyntaxError: the input file is not valid",
    'File "data.csv", line 3\nSyntaxError: bad row',
])
def test_a_script_that_logs_those_words_and_exits_on_purpose_is_not_a_crash(tmp_path, logged):
    script = tmp_path / "s.py"
    script.write_text(f"import sys\nprint('starting', file=sys.stderr)\n"
                      f"print({logged!r}, file=sys.stderr)\nsys.exit(1)\n")
    outcome = run_script([sys.executable, str(script)], cwd=tmp_path)
    assert (outcome.crashed, outcome.failed_on_purpose) == (False, True), outcome.stderr


def test_a_syntax_error_raised_while_running_is_caught_by_its_traceback(tmp_path):
    outcome = run_script([sys.executable, "-c", "compile('def f(:', 'x', 'exec')"], cwd=tmp_path)
    assert outcome.crashed and outcome.error_type == "SyntaxError"


def test_a_parametrized_test_is_judged_by_its_name_across_its_cases(tmp_path):
    repo = _project(tmp_path, **{"test_p.py": (
        "import pytest\n\n@pytest.mark.parametrize('x', [1, 2])\ndef test_new(x):\n"
        "    assert x == 1\n\ndef test_other():\n    assert 0\n")})
    outcome = run_tests(["test_p.py"], cwd=repo, judge=["test_p.py::test_new"])
    assert sorted(t.nodeid for t in outcome.tests if t.judged) == [
        "test_p.py::test_new[1]", "test_p.py::test_new[2]"]
    assert outcome.crashed == [] and outcome.failed_for_the_right_reason
    assert [t.nodeid for t in outcome.not_judged] == ["test_p.py::test_other"]
    one = run_tests(["test_p.py"], cwd=repo, judge=["test_p.py::test_new[1]"])
    assert one.all_passed


@pytest.mark.parametrize("entry", ["./tests/test_new.py", "tests//test_new.py",
                                   "tests/../tests/test_new.py", "./tests/test_new.py::test_new"])
def test_a_judged_path_is_normalised(tmp_path, entry):
    repo = _tests_folder(tmp_path)
    outcome = run_tests(["tests"], cwd=repo, judge=[entry])
    assert outcome.all_passed and outcome.crashed == [], outcome.summary
    assert [t.nodeid for t in outcome.tests if t.judged] == ["tests/test_new.py::test_new"]


def test_a_judged_dot_names_every_test(tmp_path):
    repo = _tests_folder(tmp_path)
    outcome = run_tests(["tests"], cwd=repo, judge=["."])
    assert outcome.not_judged == [] and not outcome.all_passed


def test_an_abnormal_pytest_exit_is_a_crash(tmp_path):
    repo = _project(tmp_path, **{"test_p.py": "def test_a():\n    pass\n"})
    fake = tmp_path / "fake-python"
    fake.write_text("#!/bin/sh\nexit 7\n")
    fake.chmod(0o755)
    outcome = run_tests(["test_p.py"], cwd=repo, python=str(fake))
    assert "Exit7" in [c["type"] for c in outcome.crashed]


# ── _strip_pytest_prefix: a full test command passed to run_tests (D1 wave 8) ───────


@pytest.mark.parametrize("args, expected", [
    # prefix at position 0
    (["python", "-m", "pytest", "tests/", "-v"], ["tests/", "-v"]),
    (["python3.11", "-m", "pytest", "tests/"], ["tests/"]),
    (["/usr/bin/python", "-m", "pytest", "tests/"], ["tests/"]),
    (["/venv/bin/python3", "-m", "pytest", "-x"], ["-x"]),
    (["python", "-m", "pytest"], []),
    # prefix after leading flags (D1's exact shape: [*QUIET, *shlex.split("python -m pytest tests/ -v")])
    (["-q", "--tb=no", "python", "-m", "pytest", "tests/", "-v"],
     ["-q", "--tb=no", "tests/", "-v"]),
    (["-p", "no:cacheprovider", "python3", "-m", "pytest", "tests/"],
     ["-p", "no:cacheprovider", "tests/"]),
    # bare pytest / py.test
    (["pytest", "tests/", "-v"], ["tests/", "-v"]),
    (["py.test", "tests/"], ["tests/"]),
    (["/usr/bin/pytest", "-x"], ["-x"]),
    (["-q", "pytest", "tests/"], ["-q", "tests/"]),
    # no prefix to strip
    (["tests/", "-v"], ["tests/", "-v"]),
    (["-p", "no:cacheprovider", "tests/"], ["-p", "no:cacheprovider", "tests/"]),
    (["python", "-v"], ["python", "-v"]),
    (["python", "-m", "unittest"], ["python", "-m", "unittest"]),
])
def test_strip_pytest_prefix_removes_python_m_pytest_and_nothing_else(args, expected):
    assert _strip_pytest_prefix(args) == expected


def test_a_full_test_command_passed_to_run_tests_still_works(tmp_path):
    """D1 wave 8: the builder passed the person's full test command to run_tests, causing
    pytest to treat 'python' as a path argument. run_tests now strips that prefix."""
    repo = _project(tmp_path, **{"test_a.py": "def test_a():\n    assert True\n"})
    outcome = run_tests(["python", "-m", "pytest", "test_a.py"], cwd=repo)
    assert outcome.all_passed, outcome.summary


def test_d1_exact_call_shape_quiet_flags_before_full_command(tmp_path):
    """D1's mode called run_tests([*QUIET, *shlex.split(test_cmd)]) where test_cmd was
    'python -m pytest tests/ -v'. The QUIET flags precede the python -m pytest triple."""
    import shlex
    QUIET = ["-q", "--tb=no"]
    test_cmd = "python -m pytest test_a.py -v"
    repo = _project(tmp_path, **{"test_a.py": "def test_a():\n    assert True\n"})
    outcome = run_tests([*QUIET, *shlex.split(test_cmd)], cwd=repo)
    assert outcome.all_passed, outcome.summary


# ── a target in another language: Java (Maven Surefire and Gradle reports, a JVM's exit) ──

_SUREFIRE = """<?xml version="1.0" encoding="UTF-8"?>
<testsuite name="com.example.calc.ReproTest" tests="{count}" errors="0" failures="0">
{cases}
</testsuite>
"""


def _java_case(name: str, tag: str = "", kind: str = "", message: str = "") -> str:
    inner = (f'<{tag} message="{message}" type="{kind}"><![CDATA[{kind}: {message}\n'
             f'\tat com.example.calc.ReproTest.{name}(ReproTest.java:10)\n]]></{tag}>' if tag else "")
    return f'  <testcase name="{name}" classname="com.example.calc.ReproTest" time="0.01">{inner}</testcase>'


def _java_report(tmp_path: Path, *cases: str) -> list:
    report = tmp_path / "TEST-com.example.calc.ReproTest.xml"
    report.write_text(_SUREFIRE.format(count=len(cases), cases="\n".join(cases)))
    return outcomes.read_report(report)


@pytest.mark.parametrize("kind", [
    "org.opentest4j.AssertionFailedError",     # JUnit 5
    "junit.framework.AssertionFailedError",    # JUnit 3 and 4's assertions
    "java.lang.AssertionError",                # a plain `assert`, Hamcrest, AssertJ
    "org.junit.ComparisonFailure", "junit.framework.ComparisonFailure",
    "org.opentest4j.MultipleFailuresError",
])
def test_a_java_assertion_failure_is_a_failure_for_the_right_reason(tmp_path, kind):
    """A Surefire report's message starts with JUnit's words ("expected: <5> ..."), which
    read as an exception named `expected`: a crash, so a real reproduction was refused.

    Mutation: drop the report's ``type`` from `_classify` → every case here is crashed."""
    [test] = _java_report(tmp_path, _java_case("addSums", "failure", kind,
                                               "expected: &lt;5&gt; but was: &lt;-1&gt;"))
    assert (test.nodeid, test.outcome) == ("com.example.calc.ReproTest::addSums", outcomes.FAILED)
    assert test.error_type == kind.rsplit(".", 1)[-1] and test.message == "expected: <5> but was: <-1>"
    assert "ReproTest.java:10" in test.details
    outcome = outcomes.TestOutcome(tests=[test])
    assert outcome.failed_for_the_right_reason and not outcome.crashed


def test_any_other_java_exception_is_a_crash_whichever_tag_reports_it(tmp_path):
    """Surefire reports an exception as an error; Gradle reports every exception as a
    failure, so the class decides, not the tag. A class named like an assertion error
    (a library's, a project's own) extends one and is a failure; a failure whose class
    is not named is no evidence of an assertion, and is a crash.

    Mutation: read a failure with an unusable ``type`` by its message → `noClass` fails
    for the right reason on the words "expected: <5>"."""
    tests = _java_report(
        tmp_path,
        _java_case("throwsInError", "error", "java.lang.IllegalStateException", "boom"),
        _java_case("throwsInFailure", "failure", "java.lang.NullPointerException", "it was null"),
        _java_case("ownSubclass", "failure", "com.example.MoneyAssertionError", "expected 5"),
        _java_case("assertionInName", "failure", "com.example.AssertionErrorHandlerBroke", "boom"),
        _java_case("noClass", "failure", "", "AssertionError: expected: &lt;5&gt;"),
        _java_case("notAClass", "failure", "failure", "assert 1 == 2"),
        _java_case("passes"))
    assert [(t.outcome, t.error_type) for t in tests] == [
        (outcomes.CRASHED, "IllegalStateException"), (outcomes.CRASHED, "NullPointerException"),
        (outcomes.FAILED, "MoneyAssertionError"), (outcomes.CRASHED, "AssertionErrorHandlerBroke"),
        (outcomes.CRASHED, "Unknown"), (outcomes.CRASHED, "Unknown"), (outcomes.PASSED, "")]
    assert tests[0].message == "boom"


def test_a_pytest_report_is_read_as_before_beside_a_java_one(tmp_path):
    """pytest names no exception class on a failure: its message decides, as it did. A
    Python exception called like JUnit's is not the JVM's and stays a crash."""
    repo = _project(tmp_path, **{"test_p.py": (
        "class AssertionFailedError(Exception):\n    pass\n\n"
        "def test_assert():\n    assert 1 == 2\n\n"
        "def test_named_like_junit():\n    raise AssertionFailedError('expected 5')\n")})
    outcome = run_tests(["test_p.py"], cwd=repo)
    assert [t.nodeid for t in outcome.failed] == ["test_p.py::test_assert"]
    assert [c["type"] for c in outcome.crashed] == ["AssertionFailedError"]


def test_a_java_program_s_exit_is_read_as_any_command_s(tmp_path):
    """`run_script` knows Python's crashes only: a JVM that ends on an exception exits 1
    like one that chose to, and is not called a crash here. A Java target's verdict comes
    from its build's test report (`read_report`)."""
    script = ("import sys\nprint('Exception in thread \"main\" java.lang.IllegalStateException: boom',"
              " file=sys.stderr)\nsys.exit(1)\n")
    outcome = run_script([sys.executable, "-c", script], cwd=tmp_path)
    assert (outcome.crashed, outcome.failed_on_purpose) == (False, True)


def test_the_claim_s_snapshot_leaves_out_a_build_s_output_and_keeps_code_named_like_it(tmp_path, monkeypatch):
    """``target`` beside a pom.xml, and ``build`` and ``.gradle`` beside a build.gradle,
    are a build's output; a Python package called ``build`` or ``target`` is code.

    Mutation: leave those names out wherever they are → ``src/build/x.py`` is lost."""
    monkeypatch.setenv("REFACTORY_HOME", str(tmp_path / "moved-home"))
    tree = tmp_path / "moved-home" / "worktrees" / "target-1" / "run-1"
    files = ["src/build/x.py", "pkg/target/__init__.py", "build/lib.py", ".gradle/notes.txt", "tests/test_a.py",
             "maven/pom.xml", "maven/src/A.java", "maven/target/classes/A.class",
             "gradle/build.gradle.kts", "gradle/src/B.java", "gradle/build/libs/b.jar", "gradle/.gradle/8.0/x.bin",
             "__pycache__/a.pyc"]
    for name in files:
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        (tree / name).write_text("x\n")
    outcomes.record_claim(tmp_path / "run", outcomes.BEFORE, outcomes.ClaimRun(
        holds=True, deterministic=True, invocation={"kind": "script", "cmd": ["build"], "cwd": str(tree)}))
    kept = tmp_path / "run" / "claim-baseline"
    assert sorted(path.relative_to(kept).as_posix() for path in kept.rglob("*") if path.is_file()) == sorted([
        "src/build/x.py", "pkg/target/__init__.py", "build/lib.py", ".gradle/notes.txt", "tests/test_a.py",
        "maven/pom.xml", "maven/src/A.java", "gradle/build.gradle.kts", "gradle/src/B.java"])


def test_a_worktree_under_a_moved_refactory_home_is_kept_at_claim_time(tmp_path, monkeypatch):
    """The claim's check is run again on the files it ran on: a snapshot of the worktree,
    taken when the claim is kept. With ``REFACTORY_HOME`` set the worktrees are not under
    ``~/.refactory``, and no snapshot was taken, so a file the mode added there (a new
    test a build runs by its class name, not its path) was missing from the re-run.

    Mutation: tell a worktree by the ``/.refactory/worktrees/`` path only → no snapshot."""
    monkeypatch.setenv("REFACTORY_HOME", str(tmp_path / "moved-home"))
    tree = tmp_path / "moved-home" / "worktrees" / "target-1" / "run-1"
    (tree / "src").mkdir(parents=True)
    (tree / "src" / "NewTest.java").write_text("class NewTest {}\n")
    outcomes.record_claim(tmp_path / "run", outcomes.BEFORE, outcomes.ClaimRun(
        holds=True, deterministic=True, invocation={"kind": "script", "cmd": ["build", "test"], "cwd": str(tree)}))
    assert (tmp_path / "run" / "claim-baseline" / "src" / "NewTest.java").is_file()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    assert not outcomes._in_worktrees(elsewhere)
    assert outcomes._in_worktrees("/home/someone/.refactory/worktrees/target-1/run-1")
