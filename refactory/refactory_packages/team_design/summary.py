"""What the team's op leaves for the run's delivery and ending: the ``build_summary`` line
and the ``new_tests_on_base`` counts (``refactory_dsh.build_facts``).

Both land where people and their agents read -- the pull request's body and the top of the
run's final report -- so both are made here from what the op counted alone: builds graded,
the winner's id, the approved tests the seed and the winner passed, the test scores, how
builds were compared and the kind of reason the tests could not (``JUDGED``), whether the
winner beat the starting project, and a resume (``RESUMED``), in fixed sentences. Never
from text a model or a command wrote: a build's notes, a review, a strategy, the reason the
tests could not grade (which can quote the test command's output) or a candidate's
description. This module has one job: those two facts.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

#: Who ran the approved tests on the base (``build_facts.BY``).
BY = "the team's grader"
#: A candidate's id, as the op numbers them.
CANDIDATE = re.compile(r"c\d{1,6}")
#: Why the tests could not grade the builds, by the kind the op records
#: (``grader.JUDGE_KINDS``): the only words of that reason a summary carries.
JUDGED = {
    "unrunnable": "the test command could not grade builds",
    "undeclared": "the approved tests' ids could not be named before they ran",
    "missing": "a module the tests import is not installed where they run",
    "aimless": "the starting project already passed every test and there was no rubric",
}
#: What the op found of an earlier visit, by what it records (``team_build.resume``): its
#: journal, which the team went on from, or another team's, which it set aside.
RESUMED = {
    "resumed": "The team went on from its journal after a stop.",
    "restarted": ("The team started afresh, and its earlier work was set aside under "
                  "team_build/earlier/."),
}


def facts(result: Mapping[str, Any], *, seed: Mapping[str, Any] | None = None,
          winner: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """``build_summary``, and ``new_tests_on_base`` (``None`` unless the seed's grading
    counted the approved new tests), from the op's ``result`` (its ``team_build`` fact) and the seed's
    and the winner's gradings."""
    base = _approved(seed or {})
    return {"build_summary": _summary(result, seed or {}, winner or {}),
            "new_tests_on_base": (None if base is None else
                                  {"passed": base[0], "total": base[1], "by": BY})}


def _summary(result: Mapping[str, Any], seed: Mapping[str, Any],
             winner: Mapping[str, Any]) -> str:
    graded = _count(result.get("graded"))
    builds = (f"{graded} build{'' if graded == 1 else 's'} graded" if graded is not None
              else "")
    name = str(result.get("winner") or "")
    if not name:
        said = unchanged(_count(result.get("builds")))
        line = f"{said[0].upper()}{said[1:]}."
    else:
        shown = name if CANDIDATE.fullmatch(name) else "the winner"
        if result.get("beat_seed") is False:
            how = (f"best attempt {shown} kept; it did not beat the starting point on the "
                   "tests")
        elif result.get("graded_by") == "pass_fail":
            on = "rubric" if result.get("judged_on") == "rubric" else "brief"
            how = (f"the judge chose {shown} on the {on} among the builds that pass the check "
                   "command, which counts no tests")
        elif result.get("graded_by") == "judge":
            why = JUDGED.get(str(result.get("judge_because") or ""), "the tests could not "
                             "grade builds")
            on = "rubric" if result.get("judged_on") == "rubric" else "brief"
            how = f"the judge chose {shown} on the {on}, because {why}"
        else:
            won, base = _approved(winner), _approved(seed)
            if won is not None and base is not None:
                how = (f"winner {shown} passes {won[0]} of {won[1]} approved tests (the "
                       f"starting project passed {base[0]})")
            else:
                how = (f"winner {shown} scored {_score(winner.get('test'))} on the tests, "
                       f"the starting project {_score(seed.get('test'))}")
        line = f"Built by a team: {builds}; {how}." if builds else f"Built by a team: {how}."
    resumed = RESUMED.get(str(result.get("resume") or ""))
    return f"{line} {resumed}" if resumed else line


def unchanged(builds: int | None) -> str:
    """What the run says when no build of the team made a usable change, from the count of
    builds alone: the run warning's words, and the summary's."""
    tried = f"{builds} build{'' if builds == 1 else 's'}, none usable" if builds is not None \
        else "none usable"
    return f"the team made no usable change ({tried}); design's loop makes the next attempt"


def _approved(grading: Mapping[str, Any]) -> tuple[int, int] | None:
    counts = grading.get("approved")
    if not isinstance(counts, Mapping):
        return None
    passed, total = _count(counts.get("passed")), _count(counts.get("total"))
    if passed is None or total is None or passed > total:
        return None
    return passed, total


def _count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _score(value: Any) -> str:
    return (f"{float(value):.3g}" if isinstance(value, (int, float)) and not isinstance(value, bool)
            else "unknown")
