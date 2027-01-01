"""What the team's tests need that the machine lacks
(``refactory_packages/team_design/dependencies.py``).

A module the test run could not find (``No module named 'x'``) that the repository does
not hold and a dependency file of it names is a package to install, which no sealed build
can; one no dependency file names may be a module the brief's change writes.
"""

from __future__ import annotations

from refactory_packages.team_design import dependencies

FILES = {
    "requirements/dev.txt": "pytest>=8\nPyYAML==6.0\n",
    "pyproject.toml": '[project]\nname = "calc"\ndependencies = ["Hypothesis>=6", "numpy"]\n',
    "docs/notes.txt": "requests is not a dependency here\n",
}


def test_a_missing_module_a_dependency_file_names_is_found_with_that_file():
    output = ("ModuleNotFoundError: No module named 'yaml'\n"
              "ModuleNotFoundError: No module named 'hypothesis.strategies'\n"
              "ModuleNotFoundError: No module named 'requests'\n"
              "ModuleNotFoundError: No module named 'history'\n")
    paths = [*FILES, "calc.py", "test_calc.py"]
    assert dependencies.missing(output, paths, FILES.__getitem__) == [
        ("yaml", "requirements/dev.txt"), ("hypothesis", "pyproject.toml")]


def test_a_missing_module_the_repository_holds_is_not_a_dependency_to_install():
    output = "No module named 'numpy'\n"
    assert dependencies.missing(output, [*FILES, "numpy/__init__.py"], FILES.__getitem__) == []
    assert dependencies.missing("all 3 tests passed\n", list(FILES), FILES.__getitem__) == []
