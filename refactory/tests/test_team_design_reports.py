"""What the team's grader counts a candidate's tests by, and which tests those are
(``refactory_packages/team_design/reports.py`` and ``approved_tests.py``,
akashgit/refactory#14).

A unittest or pytest command is asked for a report at a path the op chose, and the
report, never the command's output, counts the tests; any other command runs as it is.
The grader's test files are the paths it names, or the files named like tests, and
``conftest.py`` always.
"""

from __future__ import annotations

import shlex
import subprocess
import sys

import pytest

from refactory_packages.team_design import reports
from refactory_packages.team_design.approved_tests import ApprovedTests
from refactory_packages.team_design.pass_fraction import Counted

TESTS = ("import unittest\n\n\nclass T(unittest.TestCase):\n"
         "    def test_pass(self):\n        pass\n\n"
         "    def test_fail(self):\n        self.fail('no')\n\n"
         "    @unittest.skip('later')\n    def test_skip(self):\n        pass\n")


@pytest.mark.parametrize(("command", "kind"), [
    ("python3 -m unittest", "unittest"),
    ("python -m unittest discover -s tests -t . -q", "unittest"),
    ("/usr/bin/python3.12 -m unittest -v", "unittest"),
    ("pytest -q tests", "junit"),
    ("python3 -m pytest -x", "junit"),
    ("npm test", ""),
    ("python3 -m unittest && echo done", ""),
    ("python3 -m unittest > out.txt", ""),
    ("FOO=1 python3 -m unittest", ""),
    ("python3 -X dev -m unittest", ""),
    ("python3 -m unittest $ARGS", ""),
])
def test_a_command_is_asked_for_a_report_only_when_it_is_one_plain_python_test_run(
        command, kind, tmp_path):
    found = reports.asked(command, tmp_path / "report-1")
    assert found.kind == kind
    if kind == "junit":
        assert found.command == f"{command} --junitxml={tmp_path / 'report-1.xml'}"
    elif not kind:
        assert found.command == command and reports.read(found) is None


def test_the_unittest_runner_writes_its_counts_and_exits_as_python_m_unittest_does(tmp_path):
    """The op's runner is unittest's own main on the same arguments: its report counts
    what unittest ran, and it exits 1 on a failure and 5 when no test ran, as ``python -m
    unittest`` does."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "__init__.py").write_text("")
    (tmp_path / "tests" / "test_t.py").write_text(TESTS)
    python = shlex.quote(sys.executable)
    found = reports.asked(f"{python} -m unittest discover -s tests -t . -q",
                          tmp_path / "side" / "report-1")
    (tmp_path / "side").mkdir()
    done = subprocess.run(["/bin/sh", "-c", found.command], cwd=tmp_path, capture_output=True,
                          text=True, timeout=120)
    assert done.returncode == 1, done.stderr
    assert reports.read(found) == Counted(1, 1, ("unittest",))
    assert "Ran 3 tests" in done.stderr

    empty = reports.asked(f"{python} -m unittest discover -s nowhere -t .",
                          tmp_path / "side" / "report-2")
    (tmp_path / "nowhere").mkdir()
    (tmp_path / "nowhere" / "__init__.py").write_text("")
    done = subprocess.run(["/bin/sh", "-c", empty.command], cwd=tmp_path, capture_output=True,
                          text=True, timeout=120)
    assert done.returncode == 5 and reports.read(empty) == Counted(0, 0, ("unittest",))


def test_a_junit_report_is_summed_over_its_suites_and_a_bad_one_counts_nothing(tmp_path):
    found = reports.asked("pytest -q", tmp_path / "report")
    found.path.write_text(
        '<?xml version="1.0"?><testsuites><testsuite name="a" tests="5" failures="1" '
        'errors="1" skipped="1"/><testsuite name="b" tests="2" failures="0" errors="0" '
        'skipped="0"/></testsuites>')
    assert reports.read(found) == Counted(4, 2, ("pytest",))
    found.path.write_text("<testsuites><testsuite tests=")
    assert reports.read(found) is None
    found.path.unlink()
    assert reports.read(found) is None
    unittest = reports.asked("python3 -m unittest", tmp_path / "report")
    unittest.path.write_text('{"ran": 3, "failures": "1"}')
    assert reports.read(unittest) is None


@pytest.mark.parametrize(("path", "named", "inside"), [
    ("tests/test_calc.py", (), True),
    ("pkg/tests/data/fixture.json", (), True),
    ("test_calc.py", (), True),
    ("pkg/calc_test.py", (), True),
    ("web/app.test.ts", (), True),
    ("web/app.spec.js", (), True),
    ("deep/conftest.py", (), True),
    ("calc.py", (), False),
    ("testing.md", (), False),
    ("src/contest.py", (), False),
    ("checks/test_calc.py", ("checks/",), True),
    ("tests/test_calc.py", ("checks",), False),
    ("conftest.py", ("checks",), True),
    ("checks", ("./checks/",), True),
])
def test_the_grader_s_test_files_are_the_paths_it_names_or_files_named_like_tests(
        path, named, inside):
    assert (path in ApprovedTests(named)) is inside


@pytest.mark.parametrize("named", ["/etc/passwd", "../outside", "a/../../b", ""])
def test_a_test_path_outside_the_repository_is_refused(named):
    with pytest.raises(ValueError, match="a test path is a path inside the repository"):
        ApprovedTests([named])


def test_the_rule_reads_as_a_phrase():
    assert ApprovedTests().describe().startswith("files under a folder named test, tests")
    assert ApprovedTests(["checks/", "t.py"]).describe() == "checks, t.py, and any conftest.py"
