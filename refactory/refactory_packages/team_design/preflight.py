"""What the team will do, said before it costs anything: before the run starts, and on the
strategy gate's card before anyone approves.

The ``team_build`` op (``ops.py``) refuses a run it cannot build on, and grades the seed to
settle how builds are compared: by the tests, or by the judge when the tests cannot grade
them. Each of those that needs no model is here, so it is found where it is cheap and said
where a person can still act on it:

- ``seal_refusal``: whether this machine and the build stage's route can seal a build
  session (``workspace.sealed_steps``, on the route ``engine.routed`` gives the build).
  ``TeamDesignMode.start_refusal`` asks it before the run directory exists, and the op
  asks it again before anything is spent.
- ``plan``: the seed graded as the op grades it (``CommandGrader.start``, sealed and
  model-free), in a store and clones of its own outside the run, for the strategy gate's
  card (``gate_ops.show_team``): whether builds will be compared by the tests or by the
  judge, and why the tests cannot grade them (``Plan``). The card says so before the person
  answers.

This module has one job: those checks.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from refactory_dsh import worktree
from refactory_dsh.workspace import sealed_steps

from refactory_packages.team.engine import routed
from refactory_packages.team_design.git_workspace import SEED, Candidate
from refactory_packages.team_design.grader import EQUAL, CommandGrader
from refactory_packages.team_design.store import Store

if TYPE_CHECKING:
    from refactory_packages.team_design.ops import Inputs

#: The prefix the op's messages carry, which the card leaves out.
PREFIX = "team_build: "


def seal_refusal(model: Any) -> str:
    """Why this machine or the build stage's route on ``model`` cannot seal a build session,
    in a sentence; empty when it can."""
    ok, why = sealed_steps(routed(model, "build"))
    if ok:
        return ""
    return ("a build is an agent session whose shell is sealed to its own clone (it reads "
            "and writes that clone only, with no network), so it never reads the run's "
            f"records; this machine or route cannot seal one: {why}")


class Plan(NamedTuple):
    """How the team will compare builds, from the seed's grading: ``by`` ``"tests"``,
    ``"judge"`` or ``"pass_fail"`` (``CommandGrader.graded_by``), with why the tests cannot
    (``reason``); the
    approved new tests the seed's report counted (``approved``, ``None`` without a count);
    whether the seed already passes every test the grader runs, the approved new tests
    among them (``passes_all``; never for a check that counts no tests); or, when the seed
    could not be graded at all, why (``error``, ``by`` empty)."""

    by: str = ""
    reason: str = ""
    approved: int | None = None
    error: str = ""
    passes_all: bool = False


def plan(run: Path, found: Inputs, *, grade_s: float) -> Plan | None:
    """How the team will compare builds on the seed of ``run``'s worktree with ``found``'s
    test command, rubric and tests, each grading given ``grade_s`` seconds; ``None`` when the
    run has no worktree (the op refuses that by itself)."""
    recorded = worktree.recorded(run)
    if recorded is None:
        return None
    with tempfile.TemporaryDirectory(prefix="refactory-team-card-") as folder:
        try:
            store = Store.opened(Path(folder) / "store.git", Path(recorded.target))
            sha = store.resolve(recorded.head)
            seed = Candidate(SEED, sha, store.tree(sha))
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            return Plan(error=f"git could not read the run's attempt to grade it: {exc}")
        grader = CommandGrader(store, found.command, folder=Path(folder) / "checks",
                               outside=run, timeout_s=lambda: grade_s,
                               change_of=lambda _candidate: "", rubric=found.rubric,
                               tests=found.tests)
        try:
            grader.start(seed)
        except (OSError, ValueError) as exc:
            return Plan(error=str(exc).removeprefix(PREFIX))
        graded = grader.graded.get(SEED) or {}
        counts = graded.get("approved")
        passes_all = (grader.graded_by != "pass_fail" and bool(graded.get("counted"))
                      and float(graded.get("test") or 0.0) >= 1.0 - EQUAL)
        return Plan(grader.graded_by, grader.reason,
                    counts["total"] if isinstance(counts, dict) else None,
                    passes_all=passes_all)
