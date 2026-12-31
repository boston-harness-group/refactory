"""The ops ``team_design/design`` adds around design's graph (``design.py``): the team's
files on the strategy gate's card, and the route to the first attempt's builder.

- ``show_team``, before the strategy gate: the ``team_card`` fact, the brief, the grader
  and the approved new tests the team will build and be graded by (``ops.inputs``, which
  the ``team_build`` op reads them with), so the person approves what the team gets -- or,
  when the files do not make a team's inputs, what is wrong with them, for the person to
  ask for a change. The gate binds its verdict to the files' hash (its reads), and to
  ``ops.APPROVED``, which ``show_team`` writes: the digests of the files it showed
  (``ops.shown``), which ``team_build`` holds the files it builds from to. A brief or a
  test too long for the card is shown cut, the card saying so and where the whole file
  is. The new tests' folder is optional for the design step, so ``show_team`` makes it,
  empty, when the step wrote none: it is the node that declares the folder every later
  node reads. Two warnings, never a refusal, tell the person what a build cannot do, both
  from what the card already reads: when ``ops.BRIEF`` names a path the set-aside rule
  covers (``ApprovedTests``; each run of path characters in the brief, an approved new
  test's own path excepted) -- a build's changes to it are never graded or delivered --
  and when ``ops.NEW_TESTS`` is empty and the person's request asks for tests
  (``asks_for_tests``) -- builds cannot write them, so none tells builds apart and the
  delivery carries none.
- ``route_build``, a gate before the builder: ``team`` on the first arrival (no
  ``team_build`` fact yet), to the ``team_build`` op; ``proceed`` after it, to design's
  builder, which makes every later attempt from the team's.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from refactory_dsh.nn import Verdict

from refactory_packages.team_design import ops
from refactory_packages.team_design.approved_tests import ApprovedTests, clean

#: The most characters of the team's brief the card shows, and of each approved new test.
CARD_BRIEF_CHARS = 2400
CARD_TEST_CHARS = 1600

#: A request asks for tests (``asks_for_tests``) when one of these verbs comes before
#: ``test`` or ``tests`` with at most three words between them in the same clause (words
#: joined by spaces or hyphens: punctuation ends the clause), whatever the case. So
#: "Add unit tests for the cap" and "add a regression test" ask; "the tests already pass"
#: and "add a cache; tests must pass" do not; "do not add tests" does, which costs only a
#: warning.
TEST_VERBS = ("add", "adds", "added", "adding", "write", "writes", "wrote", "written",
              "writing", "create", "creates", "created", "creating", "include", "includes",
              "included", "including")
ASKS_FOR_TESTS = re.compile(rf"\b(?:{'|'.join(TEST_VERBS)})(?:[ \t-]+[\w']+){{0,3}}?"
                            rf"[ \t-]+tests?\b", re.IGNORECASE)
#: A run of path characters in a brief: what ``_named_tests`` checks against the rule.
PATHLIKE = re.compile(r"[A-Za-z0-9_./-]+")


def show_team(ctx: Any) -> dict[str, Any]:
    """The ``team_card`` fact (see the module docstring)."""
    folder = ctx.path(ops.NEW_TESTS)
    if not folder.exists() and not folder.is_symlink():
        folder.mkdir(parents=True)
    try:
        found = ops.inputs(ctx)
    except ValueError as exc:
        ctx.path(ops.APPROVED).unlink(missing_ok=True)
        card = (f"The team cannot build from these files: {exc}. Ask for a change: the "
                f"design step writes {ops.BRIEF}, {ops.GRADER} and {ops.NEW_TESTS}.")
        return {"team_card": card}
    brief, command, rubric, tests = found
    ctx.write_json(ops.APPROVED, ops.shown(found))
    source = ops.BRIEF if ctx.exists(ops.BRIEF) else "the run's brief and this design"
    graded = (f"{ops.GRADER}" if ctx.exists(ops.GRADER) else "the run's --check")
    whole = ctx.path(ops.BRIEF) if ctx.exists(ops.BRIEF) else None
    named = _named_tests(brief, tests) if ctx.exists(ops.BRIEF) else []
    asks = not tests.added and asks_for_tests(str(ops.run_request(ctx).get("brief") or ""))
    lines = [f"The team's brief ({source}{_cut(brief, CARD_BRIEF_CHARS, whole)}):", "",
             *("    " + line for line in brief[:CARD_BRIEF_CHARS].splitlines()), "",
             *([f"WARNING: the brief names {', '.join(named)}, "
                f"{'a test file' if len(named) == 1 else 'test files'}: a build's changes to "
                f"test files are set aside, never graded or delivered, so if the brief asks "
                f"the team to change {'it' if len(named) == 1 else 'them'}, no build can.",
                ""] if named else []),
             f"The team's grader ({graded}): each build's score is the pass fraction of",
             f"    {command}",
             f"on the seed's own test files and runner configuration, which no build "
             f"changes: {tests.describe()};",
             *_new_tests(tests.added, ctx.path(ops.NEW_TESTS)),
             (f"and builds whose tests tie are ranked by a judge on this rubric, which no "
              f"builder sees:\n    {rubric}" if rubric else
              "with no rubric: builds whose tests tie are not ranked further."),
             *(["", f"WARNING: the request asks for tests to be written, but "
                    f"{ops.NEW_TESTS} holds none, and no build can write them (a build's "
                    f"changes to test files are set aside): builds cannot be told apart by "
                    f"tests, and the delivered change will carry no new tests. Ask for a "
                    f"change: the design step writes them under {ops.NEW_TESTS}."]
               if asks else [])]
    return {"team_card": "\n".join(lines)}


def asks_for_tests(request: str) -> bool:
    """Whether the person's ``request`` asks for tests to be written (``ASKS_FOR_TESTS``)."""
    return ASKS_FOR_TESTS.search(request) is not None


def _named_tests(brief: str, tests: ApprovedTests) -> list[str]:
    """Each path ``brief`` names that ``tests``' rule sets aside, but for the approved new
    tests (which builds are graded by, unchanged), once and in order."""
    added = {path.lower() for path in tests.added}
    found: dict[str, str] = {}
    for token in PATHLIKE.findall(brief):
        try:
            path = clean(token.rstrip("."))
        except ValueError:
            continue
        if path in tests and path.lower() not in added:
            found.setdefault(path.lower(), path)
    return list(found.values())


def _new_tests(added: dict[str, str], folder: Path) -> list[str]:
    """The card's lines for the approved new tests (in ``folder``): each one's path in the
    repository and its text, cut when long (``_cut``); a line saying there are none."""
    if not added:
        return [f"with no new tests ({ops.NEW_TESTS} holds none);"]
    lines = [f"with these new tests ({ops.NEW_TESTS}) laid over every build, and carried in "
             "the winner's change:"]
    for path, text in added.items():
        lines += ["", f"  {path}{_cut(text, CARD_TEST_CHARS, folder / path)}:",
                  *("    " + line for line in text[:CARD_TEST_CHARS].splitlines())]
    return [*lines, ""]


def _cut(text: str, most: int, whole: Path | None) -> str:
    """What the card says of ``text`` shown up to ``most`` characters: nothing when it is
    shown whole, else that it is cut and where the whole file is (``whole``)."""
    if len(text) <= most:
        return ""
    return (f", cut at its first {most} of {len(text)} characters"
            + (f" (the whole file is {whole})" if whole is not None else ""))


def route_build(ctx: Any) -> Verdict:
    """``team`` for the first attempt, ``proceed`` for every later one (see the module
    docstring)."""
    if ctx.facts.get("team_build"):
        return Verdict("proceed", "the team built the first attempt; the builder makes "
                                  "every later one")
    return Verdict("team", "the first attempt is the team's")
