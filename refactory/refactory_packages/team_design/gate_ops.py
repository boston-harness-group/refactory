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
  node reads.
- ``route_build``, a gate before the builder: ``team`` on the first arrival (no
  ``team_build`` fact yet), to the ``team_build`` op; ``proceed`` after it, to design's
  builder, which makes every later attempt from the team's.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from refactory_dsh.nn import Verdict

from refactory_packages.team_design import ops

#: The most characters of the team's brief the card shows, and of each approved new test.
CARD_BRIEF_CHARS = 2400
CARD_TEST_CHARS = 1600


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
    lines = [f"The team's brief ({source}{_cut(brief, CARD_BRIEF_CHARS, whole)}):", "",
             *("    " + line for line in brief[:CARD_BRIEF_CHARS].splitlines()), "",
             f"The team's grader ({graded}): each build's score is the pass fraction of",
             f"    {command}",
             f"on the seed's own test files and runner configuration, which no build "
             f"changes: {tests.describe()};",
             *_new_tests(tests.added, ctx.path(ops.NEW_TESTS)),
             (f"and builds whose tests tie are ranked by a judge on this rubric, which no "
              f"builder sees:\n    {rubric}" if rubric else
              "with no rubric: builds whose tests tie are not ranked further.")]
    return {"team_card": "\n".join(lines)}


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
