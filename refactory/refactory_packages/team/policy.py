"""Which stage the team works on next: the stage policies.

Ported from refactory-swarm ``src/swarm/stages.py`` and ``src/swarm/island.py``
(``Island.next_task`` with ``allocation="rules"``), sequential (akashgit/refactory#5).
The swarm's agents are generic: whenever one is free, a policy decides which stage it
works on next -- research, strategize, build or review. The ``rules`` policy is the
swarm's original one, the configuration all its published results used: research once,
keep two strategies open, review about one elite per three builds, otherwise build.

A policy is a pure function of what the caller gives it: the board, how many tasks each
stage has had (``stage_tasks``, failed ones too) and since the last build
(``since_build``), and the elites -- board candidates the caller chose on the selection
side (by val mean, ``ValidationGate.cache``), best first. It reads no score itself, so
nothing it decides can carry a val score into what a model is shown: a review's target is
named by id, and the review request shows its train evidence only.

Adapted to one agent taking one task at a time, and made sure to build: a failed task
lands nothing on the board, so each rule is bounded by tasks *taken*, never by what
landed:

- **research** once, as the first task; a failed research is not tried again (the swarm
  researches while its board has no research note, with no bound).
- **strategize** while fewer than ``MIN_OPEN_STRATEGIES`` strategies are open (built fewer
  than ``STRATEGY_BUILDS`` times, and not superseded), at most ``MIN_OPEN_STRATEGIES``
  tasks in a row before a build.
- **review** the best elite that is not the seed and has no review yet, while reviews are
  fewer than ``REVIEW_RATIO`` per build plus one, at most one before a build.
- otherwise **build**, with the open strategy built fewest times (the earliest on a tie),
  or none when none is open: the strategy a fresh build follows, when the build-mode
  bandit picks one (``bandit.py``; as in the swarm, a refinement or a crossover follows
  none).

So the other stages take at most ``MOST_BETWEEN_BUILDS`` tasks in a row and the team
always builds again: builds are what spend the evaluation budget, so a search cannot go
on forever on stages that spend none.

This module has one job: choosing the next task. The ``fixed`` and ``adaptive`` policies
and concurrent agents (akashgit/refactory#7) go beside ``rules``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from refactory_packages.team.board import Board

#: The stages, in the order the rules consider them.
STAGES = ("research", "strategize", "review", "build")
#: Strategies the rules keep open, and the builds after which a strategy is no longer open.
MIN_OPEN_STRATEGIES = 2
STRATEGY_BUILDS = 2
#: Reviews per build, about one per three, and the elites a review may take.
REVIEW_RATIO = 0.34
ELITE_K = 3
#: The most tasks in a row the rules give the other stages before a build: one research,
#: ``MIN_OPEN_STRATEGIES`` strategize tasks and one review.
MOST_BETWEEN_BUILDS = 1 + MIN_OPEN_STRATEGIES + 1


@dataclass(frozen=True)
class Task:
    """One task for an agent: a ``stage`` in ``STAGES``; for a build, the open strategy a
    fresh build follows (if any); for a review, the candidate it reviews."""

    stage: str
    strategy: str | None = None
    target: str | None = None


def rules(board: Board, *, stage_tasks: Mapping[str, int], since_build: Mapping[str, int],
          elites: Sequence[str]) -> Task:
    """The next task by the swarm's rules (see the module docstring). ``stage_tasks`` and
    ``since_build`` count each stage's tasks so far and since the last build, failed ones
    too; ``elites`` are board candidate ids, best first, chosen on the selection side
    (``Board.elites`` on val means, ``ELITE_K`` of them)."""
    if not stage_tasks.get("research"):
        return Task("research")
    open_now = board.open_strategies(STRATEGY_BUILDS)
    if (len(open_now) < MIN_OPEN_STRATEGIES
            and since_build.get("strategize", 0) < MIN_OPEN_STRATEGIES):
        return Task("strategize")
    if (not since_build.get("review")
            and stage_tasks.get("review", 0) < REVIEW_RATIO * stage_tasks.get("build", 0) + 1):
        for candidate in elites:
            entry = board.get(candidate)
            if entry is not None and entry.mode != "seed" and board.review_of(candidate) is None:
                return Task("review", target=candidate)
    follow = min(open_now, key=lambda s: len(board.builds_of(s.id)), default=None)
    return Task("build", strategy=follow.id if follow is not None else None)
