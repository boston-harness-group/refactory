"""What the team's tests need that the machine lacks: a module the tests import that is not
installed where they run, and that the repository declares as a dependency.

The team's grader (``grader.py``) runs the test command sealed, with no network, so no
build can install a module: a test that imports a missing one fails for every build, and
the team spends its builds on a score none can raise. The seed's grading shows it, in
Python's own words (``No module named 'x'``). When the repository's dependency files
(``FILES``) name ``x`` -- so it is a package to install, not a module the brief's change is
to write -- the grader refuses the seed, naming it (``missing``). A missing module the
repository does not declare may be one the change writes, so it is not refused. This
module has one job: that reading.
"""

from __future__ import annotations

import re
from fnmatch import fnmatchcase
from pathlib import PurePosixPath
from typing import Callable, Iterable

#: Python's words for a module it could not find; the first name is the package to install.
NOT_FOUND = re.compile(r"No module named '([A-Za-z_][A-Za-z0-9_]*)[A-Za-z0-9_.]*'")
#: The repository's dependency files, by file name, wherever they are.
FILES = ("requirements*.txt", "requirements*.in", "pyproject.toml", "setup.cfg", "setup.py",
         "Pipfile", "environment.yml", "environment.yaml")
#: The folders whose ``*.txt`` files are requirement files (``requirements/dev.txt``).
REQUIREMENT_FOLDERS = ("requirements",)
#: Import names whose distribution is named otherwise.
DISTRIBUTIONS = {"yaml": "pyyaml", "sklearn": "scikit-learn", "PIL": "pillow",
                 "cv2": "opencv-python", "bs4": "beautifulsoup4",
                 "dateutil": "python-dateutil", "attr": "attrs", "jwt": "pyjwt",
                 "dotenv": "python-dotenv", "Crypto": "pycryptodome", "magic": "python-magic"}
#: How much of a dependency file is read, at most.
MOST_CHARS = 200_000
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def not_found(output: str) -> list[str]:
    """The top-level modules ``output`` says Python could not find, once each, in order."""
    return list(dict.fromkeys(match.group(1) for match in NOT_FOUND.finditer(output)))


def dependency_files(paths: Iterable[str]) -> list[str]:
    """Of ``paths`` (a tree's files), the dependency files (``FILES``), in order."""
    found = []
    for path in paths:
        pure = PurePosixPath(path)
        if any(fnmatchcase(pure.name.lower(), pattern.lower()) for pattern in FILES) or (
                pure.suffix == ".txt" and pure.parent.name.lower() in REQUIREMENT_FOLDERS):
            found.append(path)
    return found


def defined(module: str, paths: Iterable[str]) -> bool:
    """Whether the tree whose files are ``paths`` holds a module of that name: a file
    ``<module>.py`` or a folder ``<module>`` anywhere in it."""
    return any(part == module or part == f"{module}.py"
               for path in paths for part in PurePosixPath(path).parts)


def declared(module: str, files: dict[str, str]) -> str:
    """The first of ``files`` (each path to its text) that names ``module``'s distribution,
    whatever its case and separators; empty when none does."""
    wanted = _normal(DISTRIBUTIONS.get(module, module))
    for path, text in files.items():
        if any(_normal(token) == wanted for token in _TOKEN.findall(text[:MOST_CHARS])):
            return path
    return ""


def missing(output: str, paths: Iterable[str], read: Callable[[str], str]
            ) -> list[tuple[str, str]]:
    """Each module ``output`` says Python could not find that the tree (its files
    ``paths``, each read with ``read``) does not hold and a dependency file of it names,
    with that file: ``(module, file)``, in order."""
    names = not_found(output)
    if not names:
        return []
    paths = list(paths)
    files: dict[str, str] = {}
    for path in dependency_files(paths):
        try:
            files[path] = read(path)
        except (OSError, ValueError, UnicodeDecodeError):
            continue
    found = []
    for module in names:
        if defined(module, paths):
            continue
        where = declared(module, files)
        if where:
            found.append((module, where))
    return found


def _normal(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.lower())
