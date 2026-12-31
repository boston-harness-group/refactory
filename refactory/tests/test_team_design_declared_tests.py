"""The tests an approved new test file declares, read from its source before it runs
(``refactory_packages/team_design/declared_tests.py``, akashgit/refactory#14).

The grader names an approved module the seed cannot import by the tests its file declares,
as its runner would name them; a file whose ids only its run makes is refused, naming the
file, the line and the construct.
"""

from __future__ import annotations

import shlex
import subprocess
import sys

import pytest

from refactory_packages.team_design import reports
from refactory_packages.team_design.declared_tests import Undeclared, declared, file_of

UNITTEST = """\
import unittest
from unittest import TestCase as Case

from calc import History


class Base(unittest.TestCase):
    def setUp(self):
        self.history = History()

    def test_empty(self):
        self.assertEqual(self.history.items, [])


class Adds(Base):
    def test_add(self):
        for n in range(3):
            with self.subTest(n=n):
                self.history.add(n)

    def helper(self):
        pass


class Plain(Case):
    async def test_async(self):
        pass


class NotACase:
    def test_never(self):
        pass


def test_function():
    pass


TEST_DATA = [1, 2]
"""

PYTEST = """\
import unittest

import pytest

from calc import History


def test_function():
    assert History()


async def test_async_function():
    pass


class TestHistory:
    def test_add(self):
        pass

    class TestNested:
        def test_inner(self):
            pass


class TestMore(TestHistory):
    def test_more(self):
        pass


class TestWithInit:
    def __init__(self):
        pass

    def test_never(self):
        pass


class TestOff:
    __test__ = False

    def test_never(self):
        pass


class Case(unittest.TestCase):
    def test_case(self):
        pass

    class TestInCase:
        def test_never(self):
            pass


@pytest.fixture
def history():
    return History()


test_data = [1, 2]
"""


def test_unittest_s_tests_are_its_test_case_classes_test_methods_inherited_too():
    assert declared("tests/test_history.py", UNITTEST, "unittest") == {
        "Base.test_empty", "Adds.test_empty", "Adds.test_add", "Plain.test_async"}


def test_pytest_s_tests_are_its_functions_and_its_test_classes_methods():
    assert declared("tests/test_history.py", PYTEST, "junit") == {
        "test_function", "test_async_function", "TestHistory.test_add",
        "TestHistory.TestNested.test_inner", "TestMore.test_add", "TestMore.test_more",
        "TestMore.TestNested.test_inner", "Case.test_case"}


@pytest.mark.parametrize(("kind", "source", "construct"), [
    ("junit", "import pytest\n\n\n@pytest.mark.parametrize('n', [1, 2])\ndef test_n(n):\n"
              "    pass\n",
     "line 4: @pytest.mark.parametrize('n', [1, 2]) on test_n, which makes its tests' ids"),
    ("junit", "import pytest\n\n\n@pytest.fixture(params=[1, 2])\ndef n(request):\n"
              "    return request.param\n\n\ndef test_n(n):\n    pass\n",
     "line 4: the fixture n has params"),
    ("junit", "def pytest_generate_tests(metafunc):\n    pass\n",
     "line 1: a pytest_generate_tests hook"),
    ("junit", "import unittest\n\n\nclass T(unittest.TestCase):\n    def test_n(self):\n"
              "        with self.subTest(n=1):\n            pass\n",
     "line 6: a subTest in test_n"),
    ("unittest", "def load_tests(loader, tests, pattern):\n    return tests\n",
     "line 1: a load_tests function"),
    ("unittest", "import sys\nimport unittest\n\nif sys.platform:\n"
                 "    class T(unittest.TestCase):\n        def test_n(self):\n"
                 "            pass\n",
     "line 5: class T is defined under a if statement"),
    ("junit", "def make():\n    return lambda: None\n\n\ntest_made = make()\n",
     "line 5: test_made is made by an assignment"),
    ("unittest", "import unittest\n\nT = type('T', (unittest.TestCase,), {})\n",
     "line 3: a class made by type()"),
    ("unittest", "from tests.base import Base\n\n\nclass HistoryTest(Base):\n    pass\n",
     "line 4: class HistoryTest derives from Base, which the file does not define"),
    ("unittest", "import unittest\n\n\nclass T(unittest.TestCase, metaclass=type):\n"
                 "    def test_n(self):\n        pass\n",
     "line 4: class T has a metaclass"),
    ("unittest", "def test(:\n", "does not parse"),
])
def test_ids_only_a_run_makes_are_refused_naming_the_file_line_and_construct(kind, source,
                                                                            construct):
    with pytest.raises(Undeclared) as raised:
        declared("tests/test_history.py", source, kind)
    assert str(raised.value).startswith("tests/test_history.py ")
    assert construct in str(raised.value)


#: A ``History`` that lets both files import.
HISTORY = ("class History:\n    def __init__(self):\n        self.items = []\n\n"
           "    def add(self, n):\n        self.items.append(n)\n")


@pytest.mark.parametrize(("kind", "source"), [("unittest", UNITTEST), ("junit", PYTEST)])
def test_the_reading_names_exactly_what_the_runner_names_once_the_module_loads(
        tmp_path, kind, source):
    """Once ``calc.History`` exists, the runner's own report names each test the reading
    names, and no other."""
    (tmp_path / "calc.py").write_text(HISTORY)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "__init__.py").write_text("")
    (tmp_path / "tests" / "test_history.py").write_text(source)
    (tmp_path / "side").mkdir()
    python = shlex.quote(sys.executable)
    command = (f"{python} -m unittest" if kind == "unittest" else
               f"{python} -m pytest -q -p no:cacheprovider tests")
    found = reports.asked(command, tmp_path / "side" / "report")
    subprocess.run(["/bin/sh", "-c", found.command], cwd=tmp_path, capture_output=True,
                   timeout=120)
    counted = reports.read(found)
    assert counted is not None and counted.ids is not None
    assert counted.ids == {f"tests.test_history.{test}"
                           for test in declared("tests/test_history.py", source, kind)}


def test_a_subtest_is_its_one_test_under_unittest():
    source = ("import unittest\n\n\nclass T(unittest.TestCase):\n    def test_n(self):\n"
              "        with self.subTest(n=1):\n            pass\n")
    assert declared("test_t.py", source, "unittest") == {"T.test_n"}


def test_a_module_a_run_names_is_the_approved_file_of_its_dotted_path():
    paths = ["tests/test_history.py", "tests/pkg/__init__.py", "tests/data.json",
             "other/test_history.py"]
    assert file_of("tests.test_history", paths) == "tests/test_history.py"
    assert file_of("tests.pkg", paths) == "tests/pkg/__init__.py"
    assert file_of("repo.other.test_history", paths) == "other/test_history.py"
    assert file_of("test_calc", paths) is None
    with pytest.raises(Undeclared, match="could be any of the approved tests "
                                         "other/test_history.py, tests/test_history.py"):
        file_of("test_history", paths)
