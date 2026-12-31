"""Which files of a repository are the team grader's tests: the files no build changes.

The team's grader (``grader.py``) scores every candidate by the seed's own tests. A build's
changes to them are set aside when its clone is read back (``GitWorkspace.read_back``), so
every candidate holds the seed's test files exactly: a build cannot raise its score by
deleting, editing or adding a test, and the emission carries no change to one. This module
has one job: which paths those are.

**The rule.** The paths the grader names (``tests`` in ``team/grader.json``), when it names
any: each a path from the repository's root, a file or a folder (everything under it).
Without them, any path under a folder named ``test``, ``tests`` or ``__tests__``, or a file
named like a test: ``test_*.py``, ``*_test.py``, ``*_test.go``, ``*.test.<ext>`` or
``*.spec.<ext>``. Either way, ``conftest.py`` wherever it is, which pytest runs before any
test.
"""

from __future__ import annotations

from fnmatch import fnmatchcase
from pathlib import PurePosixPath
from typing import Sequence

#: Folders whose files are tests, wherever they are.
FOLDERS = frozenset({"test", "tests", "__tests__"})
#: File names that are tests, wherever they are.
NAMES = ("test_*.py", "*_test.py", "*_test.go", "*.test.*", "*.spec.*")
#: Files that are always the tests', named or not.
ALWAYS = frozenset({"conftest.py"})
#: How the rule without named paths reads, to a builder.
DEFAULT = ("files under a folder named test, tests or __tests__, files named test_*.py, "
           "*_test.py, *_test.go, *.test.* or *.spec.*, and any conftest.py")


class ApprovedTests:
    """The grader's test files (see the module docstring): the ``named`` paths, or the
    default rule without any."""

    def __init__(self, named: Sequence[str] = ()) -> None:
        self.named = tuple(clean(path) for path in named)

    def __contains__(self, path: object) -> bool:
        parts = PurePosixPath(str(path)).parts
        if not parts:
            return False
        if parts[-1] in ALWAYS:
            return True
        if self.named:
            return any(str(path) == named or str(path).startswith(named + "/")
                       for named in self.named)
        return (any(part in FOLDERS for part in parts[:-1])
                or any(fnmatchcase(parts[-1], pattern) for pattern in NAMES))

    def describe(self) -> str:
        """The rule, in a phrase a request can carry."""
        if self.named:
            return f"{', '.join(self.named)}, and any conftest.py"
        return DEFAULT


def clean(path: str) -> str:
    """``path`` as the rule compares it: from the repository's root, with no leading
    ``./`` and no trailing ``/``; a ``ValueError`` for one that leaves the repository."""
    text = str(path).strip()
    while text.startswith("./"):
        text = text[2:]
    text = text.rstrip("/")
    pure = PurePosixPath(text)
    if not text or pure.is_absolute() or ".." in pure.parts:
        raise ValueError(f"a test path is a path inside the repository, from its root, not "
                         f"{path!r}")
    return str(pure)
