"""The ops ``team_design/design`` adds around design's graph (``design.py``): the team's
files on the strategy gate's card, and the route to the first attempt's builder.

- ``show_team``, before the strategy gate: the ``team_card`` fact, the brief, the grader
  and the approved new tests the team will build and be graded by (``ops.inputs``, which
  the ``team_build`` op reads them with), so the person approves what the team gets -- or,
  when the files do not make a team's inputs, what is wrong with them, for the person to
  ask for a change. The gate binds its verdict to the files' hash (its reads); the card
  only shows them. The new tests' folder is optional for the design step, so ``show_team``
  makes it, empty, when the step wrote none: it is the node that declares the folder
  every later node reads.
- ``route_build``, a gate before the builder: ``team`` on the first arrival (no
  ``team_build`` fact yet), to the ``team_build`` op; ``proceed`` after it, to design's
  builder, which makes every later attempt from the team's.
"""

from __future__ import annotations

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
        brief, command, rubric, tests = ops.inputs(ctx)
    except ValueError as exc:
        card = (f"The team cannot build from these files: {exc}. Ask for a change: the "
                f"design step writes {ops.BRIEF}, {ops.GRADER} and {ops.NEW_TESTS}.")
        return {"team_card": card}
    source = ops.BRIEF if ctx.exists(ops.BRIEF) else "the run's brief and this design"
    graded = (f"{ops.GRADER}" if ctx.exists(ops.GRADER) else "the run's --check")
    cut = len(brief) > CARD_BRIEF_CHARS
    lines = [f"The team's brief ({source}{', its first lines' if cut else ''}):", "",
             *("    " + line for line in brief[:CARD_BRIEF_CHARS].splitlines()), "",
             f"The team's grader ({graded}): each build's score is the pass fraction of",
             f"    {command}",
             f"on the seed's own test files and runner configuration, which no build "
             f"changes: {tests.describe()};",
             *_new_tests(tests.added),
             (f"and builds whose tests tie are ranked by a judge on this rubric, which no "
              f"builder sees:\n    {rubric}" if rubric else
              "with no rubric: builds whose tests tie are not ranked further.")]
    return {"team_card": "\n".join(lines)}


def _new_tests(added: dict[str, str]) -> list[str]:
    """The card's lines for the approved new tests: each one's path in the repository and
    its text (its first lines when long); a line saying there are none."""
    if not added:
        return [f"with no new tests ({ops.NEW_TESTS} holds none);"]
    lines = [f"with these new tests ({ops.NEW_TESTS}) laid over every build, and carried in "
             "the winner's change:"]
    for path, text in added.items():
        cut = len(text) > CARD_TEST_CHARS
        lines += ["", f"  {path}{', its first lines' if cut else ''}:",
                  *("    " + line for line in text[:CARD_TEST_CHARS].splitlines())]
    return [*lines, ""]


def route_build(ctx: Any) -> Verdict:
    """``team`` for the first attempt, ``proceed`` for every later one (see the module
    docstring)."""
    if ctx.facts.get("team_build"):
        return Verdict("proceed", "the team built the first attempt; the builder makes "
                                  "every later one")
    return Verdict("team", "the first attempt is the team's")
