"""New tests a later round wrote into an approved test file, moved to a new file beside
it, so they are delivered while the approved file stays as the person approved it.

``hold_approved_tests`` (``held_tests.py``) puts every approved test file back, byte for
byte, after each later attempt. When a round edited one (anything but deleting it) and its
version holds tests the approved file does not, this module cuts those tests out into a new
file (``cut``), names it (``name``) and checks it (``check``); the hold commits it into the
round's attempt beside the restored file (``move`` does all three for the hold). Otherwise
nothing is moved: the hold saves the round's version in the run, as it does for any edit,
and says why the tests were not moved. This module has one job: that move.

**Which tests are new** (``cut``): those whose names are not the approved file's.

- Python (``.py``): the module's test functions and its classes' test methods (nested
  classes' too), by their qualified name (``Class::test_x``, written ``Class.test_x`` as
  reports name it; a nested class's ``Outer.Inner.test_x``). A round's test with an
  approved name is the approved test, as the round left it, and is left out, whatever the
  round did to it; an approved test the round renamed is a new test.
- JavaScript that imports node's test runner (``.js``, ``.mjs``, ``.cjs``): the top-level
  statements holding ``test(...)``, ``it(...)`` or ``describe(...)`` calls, by the calls'
  title strings. A statement whose titles are all approved is the approved test and is left
  out; one whose titles are all new (a ``test`` block, a loop that makes tests, a
  ``describe``) is new. A statement that holds both, a file whose titles repeat, or a
  title that is not a plain string is not moved: which tests are new is unclear.

**The new file** is the round's version with the approved tests taken out (with the comment
lines right above each): the round's imports, helpers, fixtures and set-up stay, as the round
left them -- a helper it changed for its new tests included -- so the new tests find what
they found in place. A Python class keeps its other members (``setUp``, helpers) and only
its new tests; a test class with no new test goes, unless a class that stays derives from
it, which keeps its other members. A Python file is parsed again and must hold exactly that.

**Its name** (``name``), in the approved file's folder, keeps what makes the approved name a
test and adds the round: Python's ``test_x.py`` is ``test_x_added_r2.py`` and ``x_test.py``
is ``x_added_r2_test.py``; node's ``x.test.mjs`` is ``x.added-r2.test.mjs`` (so too
``.spec.``, ``_test.`` and ``-test.``) and ``test-x.mjs`` is ``test-x.added-r2.mjs``. The
prefix or suffix a runner's default pattern keys on stays, so a runner that finds the
approved file finds the new one: unittest's ``test*.py``, pytest's ``test_*.py`` and
``*_test.py``, node's ``*.test.*``, ``*-test.*``, ``*_test.*`` and ``test-*``, jest's and
vitest's ``*.test.*`` and ``*.spec.*``. A file is never written over: a name the attempt
already holds, whatever its case, gets ``_2``, ``_3``, ... (``-2`` for node). An approved
file named otherwise is not moved: a new file beside it might never run.

**The check** (``check``) runs in a clone of the attempt made outside the run, as the team's
grader makes one (``store.clone``), with the approved tests put back as the hold puts them
back in the worktree, each command sealed (``sealed_check.run``) under ``RUN_S`` seconds,
and every test's outcome read from a report, never from what the tests print: for Python,
the approved test command's interpreter and runner (``python -m unittest``, ``pytest`` or
``python -m pytest``; for any other command ``python3 -m pytest`` when it names pytest and
``python3 -m unittest`` otherwise), asked for the grader's report (``reports.asked``); for
node, ``node --test`` in one process (``--test-isolation=none``, one file after another),
its TAP report written to a file. Three runs, the new file written only after the first:

- (a) the approved test files of its language alone;
- (m) the new file alone: it must pass, every new test reported passed;
- (b) the approved files and every new file of its language that passed alone, together,
  in one process, as the project's runner would load them: every approved test's outcome
  must be what it was in (a) -- none gained, lost, broken or mended -- and the new tests'
  must be what they were alone.

A test in (b) that ran in neither (a) nor (m) is a changed outcome too; a new test reported
under an approved test's name is not moved either, as the two cannot be told apart.

Any other result is not moved, and the fact says which (``"the moved file changed an
approved test's outcome"``); so is a runner whose outcomes cannot be read test by test (a
node without ``--test-isolation``, a report that was not written). A parametrized test's
ids are matched to its name by their base (``test_x[1-2]`` is ``test_x``).

**Why this is safe enough.** The approved file still runs exactly as approved: it is put
back byte for byte whatever the round did. The new file is no more powerful than a new
test file design's builder may write itself -- ``design.FIXED_TESTS_LINE`` tells it to put
new tests in new files -- so the move adds no way to game the check that the builder did
not have: the check, the reviews and the pull request's diff see the new file as they would
see the builder's. A definition of an approved test's name in another file cannot replace
the approved test. The one thing the move adds is that the op, not the builder, writes the
file, and the pull request says so; so the check above shows that the file changes no
approved test's outcome -- not by code it runs as it loads (a monkeypatch at import, a
top-level mutation), in either direction, failing an approved test or passing one -- before
the op puts it in the attempt. The check reads outcomes as the team's grader does, so it is
as strong as that reading: code that rewrites a runner's report while it runs is beyond it,
as it is for the grading (``grader.py`` says what bounds that). Rules beyond that parity
are not added.
"""

from __future__ import annotations

import ast
import copy
import io
import re
import secrets
import shlex
import tempfile
from dataclasses import dataclass
from itertools import count
from pathlib import Path, PurePosixPath
from typing import Callable, Iterator, Mapping, Sequence

from refactory_dsh import seal, worktree

from refactory_packages.team_design import ops, reports, sealed_check
from refactory_packages.team_design.store import PREFIX, SIDE, Store, clone

#: The most seconds one run of the check takes: the default wall of one of the team's
#: gradings.
RUN_S = ops.KNOBS["team_grade_s"]
#: The suffixes of a file node's runner runs.
NODE_SUFFIXES = (".js", ".mjs", ".cjs")
#: Why a new file is not moved when it changes an approved test's outcome.
CHANGED = "the moved file changed an approved test's outcome"
#: The largest TAP report read (bytes), as the grader reads its reports.
REPORT_BYTES = reports.REPORT_BYTES


@dataclass(frozen=True)
class Cut:
    """The new tests of a round's version of an approved file, as a file of their own: its
    ``text``, its ``language`` (``python`` or ``node``), the new ``tests`` (Python: each by
    its qualified name, ``Class.test``; node: their titles) and how many (``count``)."""

    text: str
    language: str
    tests: tuple[str, ...]
    count: int


@dataclass(frozen=True)
class Move:
    """What became of the new tests in a round's version of the approved test ``file``:
    moved ``to`` the new file holding ``text`` (``count`` tests), or not moved, and ``why``
    (a phrase; empty when the version held no new test)."""

    file: str
    to: str = ""
    text: str = ""
    count: int = 0
    why: str = ""


def move(found: worktree.Worktree, attempt: int, rounds: Mapping[str, tuple[str, str]],
         approved: Mapping[str, str], command: str, *, outside: Path,
         prepare: Callable[[Path], None]) -> dict[str, Move]:
    """What becomes of the new tests in each approved test file of ``rounds`` -- its path
    to its approved text and attempt ``attempt``'s version of it -- in the attempt
    ``found``: cut, named and checked (see the module docstring), against every approved
    test file (``approved``, each path to its approved text), the approved test command
    being ``command``, the clone made outside ``outside`` (the run) and set up by
    ``prepare`` (which puts the approved tests back in a folder)."""
    taken = _taken(found)
    moves: dict[str, Move] = {}
    planned: dict[str, tuple[str, Cut]] = {}
    for path, (text, have) in sorted(rounds.items()):
        made = cut(path, text, have)
        if not isinstance(made, Cut):
            moves[path] = Move(path, why=made or "")
            continue
        chosen = {name.lower() for name in planned}
        to = name(path, attempt, lambda name: taken(name) or name.lower() in chosen)
        if to is None:
            moves[path] = Move(path, why="its name is not one a test runner finds by "
                                         "default, so a new file beside it might not run")
            continue
        planned[to] = (path, made)
    if planned:
        why = check(found, {to: made for to, (_, made) in planned.items()}, approved, command,
                    outside=outside, prepare=prepare)
        for to, (path, made) in planned.items():
            said = why.get(to, "it could not be run in a clone of the attempt")
            moves[path] = Move(path, why=said) if said else Move(path, to, made.text, made.count)
    return moves


# ── which tests are new ──────────────────────────────────────────────────────


def cut(path: str, approved: str, have: str) -> Cut | str | None:
    """The tests ``have`` -- a round's version of the approved test file at ``path``,
    whose approved text is ``approved`` -- holds and the approved file does not, as a file
    of their own; ``None`` when it holds none; or why they cannot be, as a phrase (see the
    module docstring)."""
    if path.endswith(".py"):
        return _python(approved, have)
    if path.endswith(NODE_SUFFIXES):
        return _node(approved, have)
    return "it is neither Python nor JavaScript run by node"


def _lines(text: str) -> list[str]:
    """``text``'s lines, each with its ending, split where Python's parser counts a line
    (``\\n``, ``\\r\\n`` or ``\\r``; not at a form feed or a Unicode separator)."""
    return io.StringIO(text, newline="").readlines()


def _tidy(lines: list[str]) -> list[str]:
    """``lines`` with no blank line first and no more than two blank lines together."""
    kept: list[str] = []
    blank = 0
    for line in lines:
        blank = blank + 1 if not line.strip() else 0
        if blank > 2 or (blank and not kept):
            continue
        kept.append(line)
    return kept


# ── Python ──────────────────────────────────────────────────────────────────

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def _python(approved: str, have: str) -> Cut | str | None:
    """``cut`` for a Python file."""
    try:
        old = ast.parse(approved)
    except (SyntaxError, ValueError):
        return "the approved file does not parse as Python"
    try:
        new = ast.parse(have)
    except (SyntaxError, ValueError):
        return "it does not parse as Python"
    cutter = _Cutter(set(_names(old.body)), _lines(have))
    expected = cutter.module(new.body)
    if not cutter.tests:
        return None
    text = cutter.text()
    try:
        again = ast.parse(text)
    except (SyntaxError, ValueError):
        again = None
    if again is None or [ast.dump(s) for s in again.body] != [ast.dump(s) for s in expected]:
        return "its new tests could not be cut out on their own"
    return Cut(text, "python", tuple(cutter.tests), len(cutter.tests))


def _names(body: list[ast.stmt], prefix: str = "") -> Iterator[str]:
    """The qualified name of every test function and method in ``body``, in its classes
    and theirs."""
    for stmt in body:
        if _test_def(stmt):
            yield prefix + stmt.name
        elif isinstance(stmt, ast.ClassDef):
            yield from _names(stmt.body, f"{prefix}{stmt.name}.")


def _test_def(stmt: ast.stmt) -> bool:
    return isinstance(stmt, _FUNCTIONS) and stmt.name.startswith("test")


def _carries(stmt: ast.ClassDef) -> bool:
    """Whether the class ``stmt`` holds a test, in itself or a class inside it."""
    return any(_test_def(item) or (isinstance(item, ast.ClassDef) and _carries(item))
               for item in stmt.body)


class _Cutter:
    """A round's version of an approved Python file (``lines``), with the tests named as
    the approved file's (``approved``) taken out: what stays, the new tests' names
    (``tests``) and the lines that go (see the module docstring)."""

    def __init__(self, approved: set[str], lines: list[str]) -> None:
        self.approved = approved
        self.lines = lines
        self.tests: list[str] = []
        self.gone: set[int] = set()
        #: A class that stays with no member left gets ``pass``, at the line given.
        self.passes: dict[int, str] = {}

    def module(self, body: list[ast.stmt]) -> list[ast.stmt]:
        """The module's statements that stay, as they stay (their classes trimmed)."""
        kept: dict[int, ast.stmt] = {}
        empty: dict[str, int] = {}  # a test class with no new test, by name
        for index, stmt in enumerate(body):
            if _test_def(stmt):
                if stmt.name in self.approved:
                    self.cut(stmt)
                    continue
                self.tests.append(stmt.name)
            elif isinstance(stmt, ast.ClassDef):
                before = len(self.tests)
                stmt = self.klass(stmt, f"{stmt.name}.")
                if _carries(body[index]) and len(self.tests) == before:
                    empty[stmt.name] = index
            kept[index] = stmt
        # A class that stays keeps each class it derives from, emptied of its tests.
        needed: set[int] = set()
        todo = [stmt for index, stmt in kept.items() if index not in empty.values()]
        while todo:
            stmt = todo.pop()
            for base in stmt.bases if isinstance(stmt, ast.ClassDef) else ():
                index = empty.get(base.id) if isinstance(base, ast.Name) else None
                if index is not None and index not in needed:
                    needed.add(index)
                    todo.append(kept[index])
        expected = []
        for index, stmt in kept.items():
            if index in empty.values() and index not in needed:
                self.cut(body[index])
                continue
            if isinstance(stmt, ast.ClassDef) and not stmt.body:
                first = body[index].body[0]
                self.passes[self._span(first)[0]] = " " * first.col_offset + "pass\n"
                stmt.body = [ast.Pass()]
            expected.append(stmt)
        return expected

    def klass(self, stmt: ast.ClassDef, prefix: str) -> ast.ClassDef:
        """The class ``stmt`` as it stays: its approved tests, and its classes that carry
        tests but no new one, taken out."""
        kept: list[ast.stmt] = []
        for item in stmt.body:
            if _test_def(item):
                if prefix + item.name in self.approved:
                    self.cut(item)
                    continue
                self.tests.append(prefix + item.name)
            elif isinstance(item, ast.ClassDef):
                before = len(self.tests)
                inner = self.klass(item, f"{prefix}{item.name}.")
                if _carries(item) and len(self.tests) == before:
                    self.cut(item)
                    continue
                item = inner
            kept.append(item)
        trimmed = copy.copy(stmt)
        trimmed.body = kept
        return trimmed

    def _span(self, stmt: ast.stmt) -> tuple[int, int]:
        """The lines ``stmt`` takes, from the comments right above it (and its decorators),
        with the blank lines after it -- or, when its block ends there, those before it."""
        first = min([stmt.lineno, *(d.lineno for d in getattr(stmt, "decorator_list", ()))])
        while first > 1 and self.lines[first - 2].strip().startswith("#"):
            first -= 1
        last = after = stmt.end_lineno or stmt.lineno
        while after < len(self.lines) and not self.lines[after].strip():
            after += 1
        line = self.lines[after] if after < len(self.lines) else ""
        if len(line) - len(line.lstrip()) >= stmt.col_offset and line:
            last = after
        else:
            while first > 1 and not self.lines[first - 2].strip():
                first -= 1
        return first, last

    def cut(self, stmt: ast.stmt) -> None:
        first, last = self._span(stmt)
        self.gone.update(range(first, last + 1))

    def text(self) -> str:
        out = [self.passes[at] if at in self.passes else line
               for at, line in enumerate(self.lines, 1)
               if at in self.passes or at not in self.gone]
        return "".join(_tidy(out))


# ── JavaScript, run by node ──────────────────────────────────────────────────

#: A test or a test suite: ``test``, ``it`` or ``describe``, maybe ``.only``, ``.skip`` or
#: ``.todo``, called; its title is the string it is called with first.
_CALL = re.compile(r"(?:\.(?:only|skip|todo))?\s*\(\s*")
_TESTS = frozenset({"test", "it", "describe"})
#: Where a file imports node's test runner.
_NODE_TEST = re.compile(r"""(?:\bfrom\s*|\brequire\s*\(\s*)["']node:test["']""")
#: What a line that goes on with the statement before it starts with.
_GOES_ON = tuple(".?:+-*/%&|^,=<>)]}")
#: After these a ``/`` starts a regular expression, not a division.
_BEFORE_REGEX = frozenset("(,=:[!&|?{};+-*%~^<>") | {
    "", "return", "typeof", "case", "do", "else", "in", "of", "new", "delete", "void",
    "throw", "instanceof", "yield", "await"}
#: How a line of JavaScript starts: at the top level, inside something (a bracket, a
#: string, a template), or inside a comment that began at the top level.
TOP, INSIDE, COMMENT = 0, 1, 2


@dataclass(frozen=True)
class _Script:
    """A JavaScript text read (``_read``): its ``lines``, how each starts (``states``), its
    top-level ``statements`` (each one's first line and the line after its last, from 0)
    and its tests' ``titles`` (each one's line, its call and its title as written)."""

    lines: list[str]
    states: list[int]
    statements: list[tuple[int, int]]
    titles: list[tuple[int, str, str | None]]

    def within(self, start: int, end: int) -> list[tuple[int, str, str | None]]:
        return [title for title in self.titles if start <= title[0] < end]


def _node(approved: str, have: str) -> Cut | str | None:
    """``cut`` for JavaScript node's runner runs."""
    if not _NODE_TEST.search(have):
        return ("it does not import node's test runner (node:test), so its tests cannot be "
                "run on their own")
    old, new = _read(approved), _read(have)
    if old is None:
        return "the approved file cannot be read as plain JavaScript"
    if new is None:
        return "it cannot be read as plain JavaScript"
    written = [title for _, _, title in new.titles]
    if None in written:
        return "a test's title is not a plain string, so which of its tests are new is unclear"
    if len(set(written)) != len(written):
        return "its test titles repeat, so which of its tests are new is unclear"
    known = {title for _, _, title in old.titles}
    gone: set[int] = set()
    tests: list[str] = []
    for start, end in new.statements:
        titles = new.within(start, end)
        if not titles:
            continue
        mine = [title for _, _, title in titles if title in known]
        if mine and len(mine) < len(titles):
            return (f"line {start + 1} holds approved and new tests together, so it can "
                    "be moved neither whole nor in part")
        if mine:
            while start > 0 and new.lines[start - 1].strip() and (
                    new.states[start - 1] == COMMENT
                    or new.lines[start - 1].lstrip().startswith(("//", "/*"))):
                start -= 1
            while end < len(new.lines) and not new.lines[end].strip():
                end += 1
            gone.update(range(start, end))
        else:
            tests += [title for _, call, title in titles if call != "describe" and title]
    if not tests:
        return None
    text = "\n".join(_tidy([line for at, line in enumerate(new.lines) if at not in gone]))
    again = _read(text)
    if again is None or [t for _, call, t in again.titles if call != "describe"] != tests:
        return "its new tests could not be cut out on their own"
    return Cut(text, "node", tuple(tests), len(tests))


def _read(text: str) -> _Script | None:
    """``text`` read as JavaScript (``_Script``); ``None`` when it cannot be."""
    titles: list[tuple[int, str, str | None]] = []
    states = _states(text, titles)
    if states is None:
        return None
    lines = text.split("\n")

    def gap(at: int) -> bool:
        """A blank or comment-only line between statements."""
        stripped = lines[at].strip()
        if states[at] == COMMENT or (states[at] == TOP and (
                not stripped or stripped.startswith("//"))):
            return True
        if states[at] != TOP or not stripped.startswith("/*"):
            return False
        closed = stripped.find("*/", 2)
        rest = stripped[closed + 2:].strip() if closed >= 0 else ""
        return not rest or rest.startswith("//")

    starts: list[int] = []
    for at, line in enumerate(lines):
        if states[at] != TOP or gap(at):
            continue
        if line[0].isspace() or line.startswith(_GOES_ON):
            if not starts:
                return None
            continue
        starts.append(at)
    statements: list[tuple[int, int]] = []
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(lines)
        while end > start + 1 and gap(end - 1):
            end -= 1
        statements.append((start, end))
    return _Script(lines, states, statements, titles)


def _states(text: str, titles: list[tuple[int, str, str | None]]) -> list[int] | None:
    """How each line of ``text`` starts (``_Script``), each test's title put in
    ``titles``; ``None`` when a bracket, string, template, comment or regular expression is
    left open, a bracket is closed that was not opened, or a top-level comment that spans
    lines ends with code after it."""
    states = [TOP]
    stack: list[str] = []
    last = ""  # the last token: a word, or a character
    at, size = 0, len(text)
    while at < size:
        char = text[at]
        if char == "\n":
            states.append(TOP if not stack else INSIDE)
            at += 1
            continue
        if stack and stack[-1] == "`":
            if char == "\\":
                if text.startswith("\n", at + 1):
                    states.append(INSIDE)
                at += 2
            elif char == "`":
                stack.pop()
                last, at = "`", at + 1
            elif text.startswith("${", at):
                stack.append("${")
                last, at = "{", at + 2
            else:
                at += 1
            continue
        if char.isspace():
            at += 1
        elif text.startswith("//", at):
            end = text.find("\n", at)
            at = size if end < 0 else end
        elif text.startswith("/*", at):
            end = text.find("*/", at + 2)
            if end < 0:
                return None
            lines = text.count("\n", at, end)
            if lines and not stack:
                rest = text[end + 2:].split("\n", 1)[0].strip()
                if rest and not rest.startswith("//"):
                    return None
            states += [INSIDE if stack else COMMENT] * lines
            at = end + 2
        elif char in "'\"":
            end = at + 1
            while end < size and text[end] != char:
                if text[end] == "\n":
                    return None
                if text[end] == "\\":
                    if text.startswith("\n", end + 1):
                        states.append(INSIDE)
                    end += 1
                end += 1
            if end >= size:
                return None
            last, at = char, end + 1
        elif char == "`":
            stack.append("`")
            at += 1
        elif char == "/":
            if last not in _BEFORE_REGEX:
                last, at = "/", at + 1
                continue
            end, inside = at + 1, False
            while end < size and (text[end] != "/" or inside):
                if text[end] == "\n":
                    return None
                if text[end] == "\\":
                    end += 1
                elif text[end] in "[]":
                    inside = text[end] == "["
                end += 1
            if end >= size:
                return None
            last, at = "/re", end + 1
        elif char in "([{":
            stack.append(char)
            last, at = char, at + 1
        elif char in ")]}":
            opened = stack.pop() if stack else ""
            if opened != {")": "(", "]": "[", "}": "{"}[char] and not (
                    char == "}" and opened == "${"):
                return None
            last, at = char, at + 1
        elif char.isalnum() or char in "_$":
            end = at
            while end < size and (text[end].isalnum() or text[end] in "_$"):
                end += 1
            word = text[at:end]
            call = (_CALL.match(text, end) if word in _TESTS and last not in (".", "function")
                    else None)
            if call:
                titles.append((len(states) - 1, word, _literal(text, call.end())))
            last, at = word, end
        else:
            last, at = char, at + 1
    return states if not stack else None


def _literal(text: str, at: int) -> str | None:
    """The string or template literal starting at ``at`` in ``text``, as written between
    its quotes; ``None`` when none starts there, or it does not end."""
    if not text.startswith(("'", '"', "`"), at):
        return None
    quote, end, depth = text[at], at + 1, 0
    while end < len(text):
        char = text[end]
        if char == "\\":
            end += 2
            continue
        if quote == "`" and text.startswith("${", end):
            depth, end = depth + 1, end + 2
            continue
        if char == "}" and depth:
            depth -= 1
        elif char == quote and not depth:
            return text[at + 1:end]
        elif char == "\n" and quote != "`":
            return None
        end += 1
    return None


# ── its name ─────────────────────────────────────────────────────────────────


def name(path: str, attempt: int, taken: Callable[[str], bool]) -> str | None:
    """The new file's path for the tests attempt ``attempt`` wrote into the approved test
    file at ``path``: beside it, one that ``taken`` says is free; ``None`` when the
    approved name is not one a runner finds by default (see the module docstring)."""
    pure = PurePosixPath(path)
    file = pure.name
    made: Callable[[str], str]
    if file.endswith(".py"):
        stem = file[:-3]
        mark, join = f"added_r{attempt}", "_"
        if stem.endswith("_test"):
            made = lambda marked: f"{stem[:-5]}_{marked}_test.py"  # noqa: E731
        elif stem.startswith("test"):
            made = lambda marked: f"{stem}_{marked}.py"  # noqa: E731
        else:
            return None
    elif file.endswith(NODE_SUFFIXES):
        mark, join = f"added-r{attempt}", "-"
        found = re.fullmatch(r"(.+?)([._-](?:test|spec))\.(m?js|cjs)", file)
        stem, _, suffix = file.rpartition(".")
        if found:
            made = lambda marked: f"{found[1]}.{marked}{found[2]}.{found[3]}"  # noqa: E731
        elif re.match(r"test[-_]", file):
            made = lambda marked: f"{stem}.{marked}.{suffix}"  # noqa: E731
        else:
            return None
    else:
        return None
    for number in count(1):
        candidate = str(pure.parent / made(mark if number == 1 else f"{mark}{join}{number}"))
        if not taken(candidate):
            return candidate
    raise AssertionError("unreachable")


def _taken(found: worktree.Worktree) -> Callable[[str], bool]:
    """Whether a path is taken in the attempt ``found``: a file or a folder it holds,
    whatever the case, or anything on the worktree's disk there."""
    files = [name for name in worktree.git(Path(found.path), "ls-tree", "-r", "--name-only",
                                           "-z", found.head).split("\0") if name]
    held = {name.lower() for name in files}
    held |= {str(parent).lower() for name in files for parent in PurePosixPath(name).parents}
    root = Path(found.path)
    return lambda path: (path.lower() in held or (root / path).exists()
                         or (root / path).is_symlink())


# ── the check ────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class _Ran:
    """One run of the check: each test's outcome by its name (``passed``, ``idle`` or
    ``failed``), ``None`` when they could not be read, and the command's exit status
    (``None`` when it ran over ``RUN_S`` seconds)."""

    outcomes: dict[str, str] | None
    exit: int | None


def check(found: worktree.Worktree, files: Mapping[str, Cut], approved: Mapping[str, str],
          command: str, *, outside: Path, prepare: Callable[[Path], None]) -> dict[str, str]:
    """Each new file of ``files`` (its path to its cut) to why it may not be moved into
    the attempt ``found``, against the approved test files ``approved`` (each path to its
    text); empty when it may (see the module docstring)."""
    why: dict[str, str] = {}
    try:
        with tempfile.TemporaryDirectory(prefix=PREFIX) as scratch:
            store = Store.opened(Path(scratch) / "store.git", Path(found.target))
            with clone(store, found.head, outside=outside) as folder:
                prepare(folder)
                (folder / SIDE).mkdir(exist_ok=True)
                for language in sorted({made.language for made in files.values()}):
                    mine = {path: made for path, made in files.items()
                            if made.language == language}
                    try:
                        why |= _checked(folder, language, mine, _peers(approved, language),
                                        command)
                    except seal.SealError:
                        why |= dict.fromkeys(mine, "the seal could not run it here")
    except (OSError, ValueError):
        return {path: why.get(path) or "it could not be run in a clone of the attempt"
                for path in files}
    return why


def _peers(approved: Mapping[str, str], language: str) -> list[str]:
    """The approved test files the runner of ``language`` runs, by path."""
    if language == "python":
        return sorted(path for path in approved if path.endswith(".py"))
    return sorted(path for path, text in approved.items()
                  if path.endswith(NODE_SUFFIXES) and _NODE_TEST.search(text))


def _checked(folder: Path, language: str, files: Mapping[str, Cut], peers: Sequence[str],
             command: str) -> dict[str, str]:
    """Each new file of ``files``, all of ``language``, to why it may not be moved, run
    in ``folder`` with the approved files ``peers`` (see the module docstring); empty when
    it may."""
    runner = _python_runner(command)[1] if language == "python" else "node --test"
    # With no approved file of its language, no approved outcome to keep.
    before = _run(folder, language, peers, command) if peers else _Ran({}, 0)
    for path, made in files.items():
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_bytes(made.text.encode())
    why: dict[str, str] = {}
    alone: dict[str, dict[str, str]] = {}
    for path, made in files.items():
        ran = _run(folder, language, [path], command)
        passed = _passed(made, ran.outcomes or {})
        if ran.exit is None:
            why[path] = f"run on its own with {runner}, it ran over {RUN_S} seconds"
        elif ran.outcomes is None:
            why[path] = f"run on its own with {runner}, its tests' outcomes could not be read"
        elif ran.exit or passed < made.count or "failed" in ran.outcomes.values():
            why[path] = (f"run on its own with {runner}, {made.count - passed} of its "
                         f"{made.count} new {'test' if made.count == 1 else 'tests'} did not "
                         f"pass (exit {ran.exit})")
        elif before.outcomes is None:
            why[path] = (f"run with {runner}, the approved tests' outcomes could not be read"
                         if before.exit is not None else
                         f"run with {runner}, the approved tests ran over {RUN_S} seconds")
        elif set(ran.outcomes) & set(before.outcomes):
            why[path] = ("its tests are named as approved tests are, so their outcomes "
                         "cannot be told apart")
        else:
            alone[path] = ran.outcomes
    if not alone:
        return why
    # Every new file that passed alone, with the approved files, in one run.
    together = _run(folder, language, [*peers, *alone], command)
    mixed, expected = together.outcomes, dict(before.outcomes or {})
    for outcomes in alone.values():
        expected |= outcomes
    if mixed is None:
        said = (f"it ran over {RUN_S} seconds" if together.exit is None
                else "the outcomes could not be read")
        return why | dict.fromkeys(alone, f"run with the approved tests with {runner}, {said}")
    if {name: mixed.get(name) for name in before.outcomes or {}} != before.outcomes or (
            set(mixed) - set(expected)):
        return why | dict.fromkeys(alone, CHANGED)
    if mixed != expected:
        return why | dict.fromkeys(alone, f"run with the approved tests with {runner}, its "
                                          "new tests did not all pass")
    return why | dict.fromkeys(alone, "")


def _passed(made: Cut, outcomes: Mapping[str, str]) -> int:
    """How many of ``made``'s new tests ``outcomes`` say passed: for Python, each by its
    qualified name, a parametrized one by its base; for node, by count (a title may be a
    template the run fills in)."""
    passing = [name for name, outcome in outcomes.items() if outcome == "passed"]
    if made.language != "python":
        return min(made.count, len(passing))
    bases = [re.sub(r"\[.*\]$", "", name) for name in passing]
    return sum(1 for test in made.tests
               if any(base == test or base.endswith("." + test) for base in bases))


def _run(folder: Path, language: str, files: Sequence[str], command: str) -> _Ran:
    """``files`` run in ``folder`` by ``language``'s runner in one process, sealed, each
    test's outcome read from the runner's report (see the module docstring)."""
    stem = folder / SIDE / f"report-{secrets.token_hex(8)}"
    if language == "python":
        asked = reports.asked(shlex.join([*_python_runner(command)[0], *files]), stem)
        ran = sealed_check.run(folder, asked.command, timeout_s=RUN_S)
        found = None if ran.timed_out else reports.read(asked)
        if found is None or found.ids is None:
            return _Ran(None, ran.exit)
        return _Ran({test: "passed" if test in found.passing else "idle" if test in found.idle
                     else "failed" for test in found.ids}, ran.exit)
    report = stem.with_suffix(".tap")
    ran = sealed_check.run(folder, shlex.join([
        "node", "--test", "--test-isolation=none", "--test-concurrency=1",
        "--test-reporter=tap", f"--test-reporter-destination={report}", *files]),
        timeout_s=RUN_S)
    return _Ran(None if ran.timed_out else _tap(report), ran.exit)


#: A TAP line naming a test (``ok 3 - title # SKIP``), one starting a test's block, and
#: one opening the YAML block of what a test reported (its error message among it).
_TAP_TEST = re.compile(r"^( *)(not )?ok \d+ - (.*)$")
_TAP_SUBTEST = re.compile(r"^( *)# Subtest: (.*)$")
_TAP_YAML = re.compile(r"^( *)---$")


def _tap(path: Path) -> dict[str, str] | None:
    """Each test's outcome in node's TAP report at ``path``, by its title after those of
    the suites it is in (``suite > test``); ``None`` without a report, or when a name
    repeats. A test's YAML block, where its error message is, is skipped."""
    try:
        if not path.is_file() or path.stat().st_size > REPORT_BYTES:
            return None
        text = path.read_text(errors="replace")
    except OSError:
        return None
    stack: list[str] = []
    outcomes: dict[str, str] = {}
    closing = None
    for line in text.splitlines():
        if closing is not None:
            closing = None if line == closing else closing
            continue
        yaml = _TAP_YAML.match(line)
        if yaml:
            closing = yaml[1] + "..."
            continue
        block = _TAP_SUBTEST.match(line)
        if block:
            stack = [*stack[:len(block[1]) // 4], block[2]]
            continue
        found = _TAP_TEST.match(line)
        if not found:
            continue
        title, _, directive = found[3].partition(" # ")
        test = " > ".join([*stack[:len(found[1]) // 4], title])
        if test in outcomes:
            return None
        outcomes[test] = ("failed" if found[2] else
                          "idle" if directive.upper().startswith(("SKIP", "TODO")) else "passed")
    return outcomes if closing is None else None


def _python_runner(command: str) -> tuple[list[str], str]:
    """The interpreter and runner that run Python test files as the approved test
    ``command`` runs its tests (see the module docstring), and the runner's name."""
    # The report's kind says whether the command is one plain unittest or pytest command.
    kind = reports.asked(command, Path("report")).kind
    argv = shlex.split(command) if kind else []
    if kind == "unittest":
        return [argv[0], "-m", "unittest"], "unittest"
    if kind == "junit":
        return ([argv[0], "-m", "pytest"] if argv[1:3] == ["-m", "pytest"] else [argv[0]],
                "pytest")
    if "pytest" in command:
        return ["python3", "-m", "pytest"], "pytest"
    return ["python3", "-m", "unittest"], "unittest"
