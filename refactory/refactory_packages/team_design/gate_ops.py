"""The ops ``team_design/design`` adds around design's graph (``design.py``): the team's
files on the strategy gate's card, and the route of the first attempt to the team.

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
  delivery carries none. The card also grades the seed as the op will (``preflight.plan``,
  sealed and model-free, each grading under ``team_grade_s``) and says first how builds
  will be compared (``comparison``): by the tests, with how many approved new tests; by
  the judge on the rubric or the brief, with why the tests cannot grade them -- approved
  tests the sandbox cannot run among the reasons -- and that tests are the stronger signal;
  or by a check command's pass or fail, when it counts no tests, then the judge among the
  builds that pass -- and, when the seed already passes every test the grader runs, that
  builds can at best tie it and the best attempt is kept even below it
  (``Plan.passes_all``). The grader's paragraph says what a build's score is (its tests'
  pass fraction, or whether a check that counts no tests passes) and gives the set-aside
  rule in a line, with where it is written out whole (``ApprovedTests.summary``).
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
from refactory_packages.team_design.preflight import Plan, plan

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
    planned = plan(ctx.workdir, found, grade_s=float(
        ctx.knob("team_grade_s", ops.KNOBS["team_grade_s"])))
    source = ops.BRIEF if ctx.exists(ops.BRIEF) else "the run's brief and this design"
    graded = (f"{ops.GRADER}" if ctx.exists(ops.GRADER) else "the run's --check")
    whole = ctx.path(ops.BRIEF) if ctx.exists(ops.BRIEF) else None
    named = _named_tests(brief, tests) if ctx.exists(ops.BRIEF) else []
    asks = not tests.added and asks_for_tests(str(ops.run_request(ctx).get("brief") or ""))
    lines = [*comparison(planned, rubric=rubric, added=len(tests.added)),
             f"The team's brief ({source}{_cut(brief, CARD_BRIEF_CHARS, whole)}):", "",
             *("    " + line for line in brief[:CARD_BRIEF_CHARS].splitlines()), "",
             *([f"WARNING: the brief names {', '.join(named)}, "
                f"{'a test file' if len(named) == 1 else 'test files'}: a build's changes to "
                f"test files are set aside, never graded or delivered, so if the brief asks "
                f"the team to change {'it' if len(named) == 1 else 'them'}, no build can.",
                ""] if named else []),
             *_score(graded, command, planned),
             f"on the starting project's own test files and runner configuration, if any, "
             f"which no build changes: {tests.summary()};",
             *_new_tests(tests.added, ctx.path(ops.NEW_TESTS)),
             (f"and builds whose tests tie are ranked by a judge on this rubric, which no "
              f"builder sees:\n    {rubric}" if rubric else
              "with no rubric: builds whose tests tie are ranked by a judge on the brief."
              if planned is not None and planned.by in ("judge", "pass_fail") else
              "with no rubric: builds whose tests tie are not ranked further."),
             *(["", f"WARNING: the request asks for tests to be written, but "
                    f"{ops.NEW_TESTS} holds none, and no build can write them (a build's "
                    f"changes to test files are set aside): builds cannot be told apart by "
                    f"tests, and the delivered change will carry no new tests. Ask for a "
                    f"change: the design step writes them under {ops.NEW_TESTS}."]
               if asks else [])]
    return {"team_card": "\n".join(lines)}


def comparison(planned: Plan | None, *, rubric: str, added: int) -> list[str]:
    """The card's first lines: how builds will be compared (see the module docstring), from
    the seed's grading (``planned``; ``None`` without a worktree, which the op refuses), the
    ``rubric`` and the number of approved new test files (``added``)."""
    if planned is None:
        return []
    if planned.error:
        return [f"WARNING: the starting project could not be graded: {planned.error}. The "
                "team's op stops on the same error.", ""]
    change = (f"To have tests decide, answer reloop with a note asking the design step to "
              f"change {ops.GRADER} or {ops.NEW_TESTS}.")
    on = "the rubric" if rubric else "the brief"
    if planned.by == "pass_fail":
        return [f"How builds are compared: the check command's pass or fail (it counts no "
                f"tests), then a judge on {on} among the builds that pass. {change}", ""]
    if planned.by == "judge":
        return [f"How builds are compared: by a judge on {on}, because {planned.reason}. "
                f"Tests are the stronger signal: a judge's comparison is a model's opinion. "
                f"{change}", *_at_best_a_tie(planned, rubric=rubric), ""]
    if planned.approved is not None:
        new = f"{planned.approved} approved"
    else:
        new = f"{added} approved test file{'' if added == 1 else 's'}" if added else "0 approved"
    return [f"How builds are compared: tests: {new}, with the project's own tests"
            + (", and a judge on the rubric among builds whose tests tie." if rubric else "."),
            *_at_best_a_tie(planned, rubric=rubric), ""]


def _at_best_a_tie(planned: Plan, *, rubric: str) -> list[str]:
    """The card's line when the seed already passes every test the grader runs
    (``Plan.passes_all``): builds can at best tie it, who decides among them, and that the
    best attempt is kept even below it; none otherwise."""
    if not planned.passes_all:
        return []
    decides = ("judge on the rubric" if rubric else "judge on the brief"
               if planned.by == "judge" else "tests")
    return [f"The starting point already passes every test, so builds can at best tie it on "
            f"the tests; among builds the {decides} decides, and the best attempt is kept even "
            f"if it scores below the starting point."]


def _score(graded: str, command: str, planned: Plan | None) -> list[str]:
    """The card's lines on what a build's score is, from ``graded`` (where the command is
    written) by ``command``: whether it passes or fails, for a check that counts no tests
    (``planned.by`` ``pass_fail``); its tests' pass fraction otherwise."""
    if planned is not None and planned.by == "pass_fail":
        return [f"The team's grader ({graded}): each build's score is whether",
                f"    {command}", "passes or fails (it counts no tests), run"]
    return [f"The team's grader ({graded}): each build's score is the pass fraction of",
            f"    {command}"]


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
        return Verdict("proceed", "the team has had the first attempt; design's builder "
                                  "makes every later one")
    return Verdict("team", "the first attempt is the team's")
