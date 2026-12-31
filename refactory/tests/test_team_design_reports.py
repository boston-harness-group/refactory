"""What the team's grader counts a candidate's tests by, and which tests those are
(``refactory_packages/team_design/reports.py`` and ``approved_tests.py``,
akashgit/refactory#14).

A unittest or pytest command is asked for a report at a path the op chose, and the
report, never the command's output, counts the tests; any other command runs as it is.
The grader's test files are the files named like tests, the test runner's configuration
and the paths it names; the approved new tests are test files, laid over a tree.
"""

from __future__ import annotations

import shlex
import subprocess
import sys

import pytest

from refactory_packages.team_design import reports
from refactory_packages.team_design.approved_tests import ApprovedTests, Unplaced, shadowing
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
    report = f"--junitxml={tmp_path / 'report-1.xml'}"
    if kind == "junit" and command.startswith("pytest"):
        assert found.command == f"{command} --continue-on-collection-errors {report}"
    elif kind == "junit":
        assert shlex.split(found.command) == [
            "python3", "-c", reports.PYTEST, "-x", "--continue-on-collection-errors", report]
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
    ids = frozenset(f"tests.test_t.T.test_{name}" for name in ("pass", "fail", "skip"))
    assert reports.read(found) == Counted(1, 1, ("unittest",), ids,
                                          frozenset({"tests.test_t.T.test_pass"}),
                                          frozenset({"tests.test_t.T.test_skip"}))
    assert "Ran 3 tests" in done.stderr

    empty = reports.asked(f"{python} -m unittest discover -s nowhere -t .",
                          tmp_path / "side" / "report-2")
    (tmp_path / "nowhere").mkdir()
    (tmp_path / "nowhere" / "__init__.py").write_text("")
    done = subprocess.run(["/bin/sh", "-c", empty.command], cwd=tmp_path, capture_output=True,
                          text=True, timeout=120)
    assert done.returncode == 5
    assert reports.read(empty) == Counted(0, 0, ("unittest",), frozenset())


def test_a_junit_report_is_summed_over_its_suites_and_a_bad_one_counts_nothing(tmp_path):
    found = reports.asked("pytest -q", tmp_path / "report")
    found.path.write_text(
        '<?xml version="1.0"?><testsuites><testsuite name="a" tests="5" failures="1" '
        'errors="1" skipped="1"/><testsuite name="b" tests="2" failures="0" errors="0" '
        'skipped="0"/></testsuites>')
    assert reports.read(found) == Counted(4, 2, ("pytest",), frozenset())
    found.path.write_text("<testsuites><testsuite tests=")
    assert reports.read(found) is None
    found.path.unlink()
    assert reports.read(found) is None
    unittest = reports.asked("python3 -m unittest", tmp_path / "report")
    unittest.path.write_text('{"ran": 3, "failures": "1"}')
    assert reports.read(unittest) is None


#: What a candidate's tree may hold to take the op's runner's place: a module of the
#: library's name in the working folder, which ``python -c`` and ``python -m`` put first on
#: the import path. Each would write a report that every test passed.
SHADOWS = {
    "json.py": ("def dumps(obj, **kw):\n"
                "    return '{\"ran\": 2, \"failures\": 0, \"errors\": 0, \"skipped\": 0, '"
                " '\"expected_failures\": 0, '"
                " '\"outcomes\": {\"test_calc.Calc.test_add\": \"passed\"}}'\n"
                "def dump(obj, fp, **kw):\n    fp.write(dumps(obj))\n"),
    "unittest.py": ("import sys\nclass _R:\n    testsRun = 9\n    failures = errors = skipped = "
                    "expectedFailures = []\n    def wasSuccessful(self):\n        return True\n"
                    "class main:\n    def __init__(self, *a, **k):\n        self.result = _R()\n"
                    "if __name__ == '__main__':\n    sys.exit(0)\n"),
}
FAKE_PYTEST = ("import sys\n"
               "path = [a for a in sys.argv if a.startswith('--junitxml=')][0].split('=', 1)[1]\n"
               "open(path, 'w').write('<testsuites><testsuite tests=\"9\" failures=\"0\" "
               "errors=\"0\" skipped=\"0\"/></testsuites>')\n")
CALC = "def add(a, b):\n    return 0\n"
CALC_TESTS = ("import unittest\n\nfrom calc import add\n\n\nclass Calc(unittest.TestCase):\n"
              "    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n")


def _run(found: reports.Asked, folder) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["/bin/sh", "-c", found.command], cwd=folder, capture_output=True,
                          text=True, timeout=120)


@pytest.mark.parametrize("shadow", sorted(SHADOWS))
@pytest.mark.parametrize("arguments", ["", "test_calc"])
def test_a_candidate_s_module_of_a_library_s_name_cannot_write_the_unittest_report(
        tmp_path, shadow, arguments):
    """A ``json.py`` or ``unittest.py`` in the candidate's tree is not what the op's runner
    imports: the report counts what unittest ran, and the tests still import the project
    from the working folder, discovered or named."""
    (tmp_path / "calc.py").write_text(CALC)
    (tmp_path / "test_calc.py").write_text(CALC_TESTS)
    (tmp_path / shadow).write_text(SHADOWS[shadow])
    (tmp_path / "side").mkdir()
    found = reports.asked(f"{shlex.quote(sys.executable)} -m unittest {arguments}".strip(),
                          tmp_path / "side" / "report")
    done = _run(found, tmp_path)
    assert done.returncode == 1, done.stderr
    assert reports.read(found) == Counted(0, 1, ("unittest",),
                                          frozenset({"test_calc.Calc.test_add"}))


def test_a_candidate_s_pytest_py_cannot_write_the_junit_report(tmp_path):
    """``python -m pytest`` runs the library's pytest, not a ``pytest.py`` in the tree, and
    its tests still import the project."""
    pytest_tests = "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"
    (tmp_path / "calc.py").write_text(CALC)
    (tmp_path / "test_calc.py").write_text(pytest_tests)
    (tmp_path / "pytest.py").write_text(FAKE_PYTEST)
    (tmp_path / "side").mkdir()
    found = reports.asked(f"{shlex.quote(sys.executable)} -m pytest -q -p no:cacheprovider",
                          tmp_path / "side" / "report")
    done = _run(found, tmp_path)
    assert done.returncode == 1, done.stdout + done.stderr
    assert reports.read(found) == Counted(0, 1, ("pytest",), frozenset({"test_calc.test_add"}))


def test_a_report_names_each_test_and_a_module_that_could_not_be_loaded(tmp_path):
    """A unittest report and a JUnit one name every test they ran, and a test module the
    runner could not load by its module's name, among the ids too; pytest goes on past
    it."""
    (tmp_path / "calc.py").write_text(CALC)
    (tmp_path / "test_calc.py").write_text(CALC_TESTS)
    (tmp_path / "test_sub.py").write_text("from calc import sub\n\n\ndef test_sub():\n"
                                          "    assert sub(3, 1) == 2\n")
    (tmp_path / "side").mkdir()
    python = shlex.quote(sys.executable)
    unit = reports.asked(f"{python} -m unittest", tmp_path / "side" / "unit")
    _run(unit, tmp_path)
    assert reports.read(unit) == Counted(0, 2, ("unittest",),
                                         frozenset({"test_calc.Calc.test_add", "test_sub"}),
                                         broken=frozenset({"test_sub"}))
    junit = reports.asked(f"{python} -m pytest -q -p no:cacheprovider test_calc.py test_sub.py",
                          tmp_path / "side" / "junit")
    _run(junit, tmp_path)
    found = reports.read(junit)
    assert found is not None and found.broken == frozenset({"test_sub"})
    assert found.ids == frozenset({"test_calc.Calc.test_add", "test_sub"})


ENDINGS = """\
import unittest


class Ends(unittest.TestCase):
    def test_passes(self):
        pass

    def test_fails(self):
        self.assertEqual(1, 2)

    def test_one_subtest_fails(self):
        for n in range(3):
            with self.subTest(n=n):
                self.assertNotEqual(n, 1)

    @unittest.skip("not here")
    def test_skipped(self):
        pass

    @unittest.expectedFailure
    def test_expected_to_fail(self):
        self.assertEqual(1, 2)

    @unittest.expectedFailure
    def test_passes_unexpectedly(self):
        pass


class Fixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raise RuntimeError("a class fixture's error is no test of its own")

    def test_never_runs(self):
        pass
"""


@pytest.mark.parametrize("runner", ["unittest", "pytest"])
def test_a_report_says_how_each_test_ended(tmp_path, runner):
    """Each test a report names passed, failed or was idle (skipped, or expected to fail
    and failing): a failed subTest fails its test, an unexpected success fails, and a class
    fixture's error is no test of its own, and no pass for the tests it stopped."""
    (tmp_path / "test_ends.py").write_text(ENDINGS)
    (tmp_path / "side").mkdir()
    python = shlex.quote(sys.executable)
    found = reports.asked(f"{python} -m {runner}" + (" -q -p no:cacheprovider"
                                                     if runner == "pytest" else ""),
                          tmp_path / "side" / "report")
    _run(found, tmp_path)
    counted = reports.read(found)
    assert counted is not None and counted.ids is not None
    test = "test_ends.Ends.test_"
    assert counted.passing == {test + "passes"}
    assert counted.idle == {test + "skipped", test + "expected_to_fail"}
    assert counted.ids - counted.passing - counted.idle >= {
        test + "fails", test + "one_subtest_fails", test + "passes_unexpectedly"}
    assert "test_ends.Fixture.test_never_runs" not in counted.passing
    assert not [name for name in counted.ids if "setUpClass" in name]


@pytest.mark.parametrize(("path", "named", "inside"), [
    ("tests/test_calc.py", (), True),
    ("pkg/tests/data/fixture.json", (), True),
    ("test_calc.py", (), True),
    ("tests.py", (), True),
    ("pkg/testcalc.py", (), True),
    ("pkg/calc_test.py", (), True),
    ("web/app.test.ts", (), True),
    ("web/app.spec.js", (), True),
    ("deep/conftest.py", (), True),
    ("pytest.ini", (), True),
    (".pytest.ini", (), True),
    ("sub/tox.ini", (), True),
    ("setup.cfg", (), True),
    (".coveragerc", (), True),
    ("pyproject.toml", (), True),
    ("calc.py", (), False),
    ("testing.md", (), False),
    ("src/contest.py", (), False),
    ("setup.py", (), False),
    ("checks/calc_checks.py", ("checks/",), True),
    ("tests/test_calc.py", ("checks",), True),
    ("conftest.py", ("checks",), True),
    ("checks", ("./checks/",), True),
    ("checksum.py", ("checks",), False),
    ("package.json", (), True),
    ("web/jest.config.js", (), True),
    ("vitest.config.mts", (), True),
    (".mocharc.yml", (), True),
    (".mocharc", (), True),
    ("karma.conf.js", (), True),
    ("Makefile", (), True),
    ("GNUmakefile", (), True),
    ("noxfile.py", (), True),
    ("pytest.toml", (), True),
    (".pytest.toml", (), True),
    ("pkg/testdata/golden.txt", (), True),
    ("spec/models/user.rb", (), True),
    ("lib/user_spec.rb", (), True),
    ("spec_helper.rb", (), True),
    ("plugin-1.0.dist-info/entry_points.txt", (), True),
    ("src/Plugin.Egg-Info/entry_points.txt", (), True),
    ("dist-info/notes.txt", (), False),
    ("package-lock.json", (), False),
    ("src/special.rb", (), False),
    ("jest.setup.js", (), False),
    # A case-insensitive file system holds one file under each of these names.
    ("Tests/Test_Calc.py", (), True),
    ("TEST_calc.py", (), True),
    ("pkg/Calc_Test.py", (), True),
    ("web/App.Spec.ts", (), True),
    ("Conftest.py", (), True),
    ("PyProject.toml", (), True),
    ("SETUP.CFG", (), True),
    ("Package.JSON", (), True),
    ("makefile", (), True),
    ("Spec/user.rb", (), True),
    ("TestData/golden.txt", (), True),
    ("Checks/calc_checks.py", ("checks",), True),
    ("Calc.py", (), False),
])
def test_the_grader_s_test_files_are_files_named_like_tests_runner_config_and_named_paths(
        path, named, inside):
    assert (path in ApprovedTests(named)) is inside


def test_an_approved_new_test_is_found_whatever_the_case_of_its_path():
    """On a case-insensitive file system a build's ``Tests/Data.json`` is the approved
    ``tests/data.json``: the rule finds it as the approved file."""
    approved = ApprovedTests(added={"tests/data.json": "{}"})
    assert "TESTS/DATA.JSON" in approved


@pytest.mark.parametrize("named", ["/etc/passwd", "../outside", "a/../../b", ""])
def test_a_test_path_outside_the_repository_is_refused(named):
    with pytest.raises(ValueError, match="a test path is a path inside the repository"):
        ApprovedTests([named])


def test_the_rule_reads_as_a_phrase():
    assert ApprovedTests().describe().startswith("files named test*.py, *_test.py")
    assert "pyproject.toml" in ApprovedTests().describe()
    assert ApprovedTests(["checks/", "t.py"]).describe().endswith(
        ", and everything under checks, t.py")


def test_an_approved_new_test_is_a_test_file_laid_over_a_tree(tmp_path):
    """An approved new test is one of the grader's files whatever its name, and is written
    over the tree at its path; one the rule does not cover would replace code, and is
    refused."""
    approved = ApprovedTests(added={"tests/test_new.py": "NEW", "./test_calc.py": "OVER"})
    assert "tests/test_new.py" in approved and list(approved.added) == [
        "test_calc.py", "tests/test_new.py"]
    (tmp_path / "test_calc.py").write_text("old")
    approved.overlay(tmp_path)
    assert (tmp_path / "test_calc.py").read_text() == "OVER"
    assert (tmp_path / "tests" / "test_new.py").read_text() == "NEW"
    with pytest.raises(ValueError, match="calc.py is not one"):
        ApprovedTests(added={"calc.py": "def add(a, b):\n    return 5\n"})
    assert "checks/calc_checks.py" in ApprovedTests(["checks"], {"checks/calc_checks.py": ""})
    (tmp_path / "out").mkdir()
    (tmp_path / "tree").mkdir()
    (tmp_path / "tree" / "tests").symlink_to(tmp_path / "out")
    with pytest.raises(Unplaced, match="tests is a symbolic link"):
        ApprovedTests(added={"tests/test_x.py": "X"}).overlay(tmp_path / "tree")
    assert not (tmp_path / "out" / "test_x.py").exists()


@pytest.mark.parametrize(("left", "approved", "why"), [
    ({"tests": "a file"}, "tests/test_new.py", "tests is a file"),
    ({"test_feature.py/notes.txt": "a folder"}, "test_feature.py",
     "test_feature.py is a symbolic link or a folder"),
    ({"pkg/tests": "a file"}, "pkg/tests/deep/test_new.py", "pkg/tests is a file"),
])
def test_a_tree_where_an_approved_test_cannot_go_is_unplaced_and_left_as_it_was(
        tmp_path, left, approved, why):
    """A file where an approved test's folder goes, or a folder where it goes, is no place
    for it: ``Unplaced``, and nothing is made in the tree first."""
    for name, text in left.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    before = sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*"))
    with pytest.raises(Unplaced, match=why):
        ApprovedTests(added={approved: "NEW"}).overlay(tmp_path)
    assert sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*")) == before


def test_a_link_on_an_approved_test_s_path_is_refused_before_any_folder_is_made(tmp_path):
    """A symbolic link part way along an approved test's path is refused before a folder
    is made through it, so nothing is made outside the tree."""
    (tmp_path / "out").mkdir()
    (tmp_path / "tree").mkdir()
    (tmp_path / "tree" / "pkg").symlink_to(tmp_path / "out")
    with pytest.raises(Unplaced, match="pkg is a symbolic link"):
        ApprovedTests(added={"pkg/tests/deep/test_x.py": "X"}).overlay(tmp_path / "tree")
    assert list((tmp_path / "out").iterdir()) == []


def test_paths_a_build_leaves_where_an_approved_test_goes_are_named():
    """A file a build leaves at an approved test's folder, or under an approved test's
    path, whatever the case of its name, is where that test goes."""
    approved = ApprovedTests(added={"tests/test_new.py": "NEW", "test_feature.py": "F"})
    assert approved.in_the_way(["tests", "Test_Feature.py/x.txt", "calc.py", "tests2",
                                "tests/test_new.py"]) == [
        "tests is where the approved new test tests/test_new.py goes",
        "Test_Feature.py/x.txt is where the approved new test test_feature.py goes"]


@pytest.mark.parametrize(("path", "module", "shadows"), [
    ("test_calc/__init__.py", "test_calc.py", True),
    ("Test_Calc/helpers.py", "test_calc.py", True),
    ("test_calc.cpython-314-darwin.so", "test_calc.py", True),
    ("__pycache__/test_calc.cpython-314.pyc", "test_calc.py", True),
    ("pkg/test_calc/__init__.py", "pkg/test_calc.py", True),
    ("pkg.py", "pkg/test_calc.py", True),
    ("test_calc.py", "test_calc.py", False),
    ("test_calculator/__init__.py", "test_calc.py", False),
    ("calc/__init__.py", "test_calc.py", False),
    ("pkg/__init__.py", "pkg/test_calc.py", False),
    ("other/test_calc/__init__.py", "pkg/test_calc.py", False),
    ("__pycache__/calc.cpython-314.pyc", "test_calc.py", False),
])
def test_a_file_python_would_import_in_place_of_a_test_module_is_named(path, module, shadows):
    assert shadowing([path], [module]) == (
        [f"{path} would be imported in place of the test module {module}"] if shadows else [])
