"""Which stage the team works on next: the stage policies.

Ported from refactory-swarm ``src/swarm/stages.py`` and ``src/swarm/island.py``
(``Island.next_task``, ``Island._share_task``, ``StageState``) (akashgit/refactory#5, #7).
The swarm's agents are generic: whenever one is free, a policy decides which stage it
works on next -- research, strategize, build or review:

- **rules** (``rules``), the swarm's original policy, the configuration all its published
  results used: research once, keep two strategies open, review about one elite per three
  builds, otherwise build.
- **fixed** (``by_shares`` with ``Shares("fixed")``): target shares of tasks per stage
  (``DEFAULT_SHARES``, or the run's own, ``parse_shares``); each free agent takes the
  feasible stage furthest below its share.
- **adaptive** (``Shares("adaptive")``): like fixed, but the starting shares come from one
  model call that rates how much the problem needs each stage, 0-3
  (``shares_from_ratings``; the engine makes it), and they move during the run: while
  builds stop raising the best, research and strategize get more of the tasks; while
  builds keep making invalid candidates, review does (``Shares.shares``).

A policy is a pure function of what the caller gives it: the board, how many tasks each
stage has taken (``stage_tasks``, in flight and failed ones too) and since the last build
was taken (``since_build``), how many fresh builds have followed each strategy
(``strategy_builds``: taken, in flight and failed ones too, as the swarm's
``Strategy.builds`` counts them in ``Island._build_task``), the elites -- board candidates
the caller chose on the selection side (by val mean, ``ValidationGate.cache``), best
first -- and what is in flight on the board (``Busy``: tasks per stage, the candidates
being reviewed). It reads no score itself, so nothing it decides can carry a val score
into what a model is shown: a review's target is named by id, and the review request shows
its train evidence only. With nothing in flight each policy is what it was for one agent
taking one task at a time; with tasks in flight it counts them as the swarm does: a stage
in flight is not taken again where the swarm's is not (research, the elite being
reviewed), a fresh build in flight is a build of its strategy, and a review counts the
builds done.

Adapted, and made sure to build: a failed task lands nothing on the board, so each rule
is bounded by tasks *taken*, never by what landed:

- **research** once, as the first task (the swarm researches while its board has no
  research note, with no bound); a fixed or adaptive policy may research again by its
  share.
- **strategize** (rules) while fewer than ``MIN_OPEN_STRATEGIES`` strategies are open
  (not superseded, and followed by fewer than ``STRATEGY_BUILDS`` fresh builds taken --
  in flight, failed, refused or making no candidate, each counts, as in the swarm; a
  strategy so closed is ``tried``, as the strategize view shows it) with the ones in
  flight, at most ``MIN_OPEN_STRATEGIES`` tasks in a row before a build. A fixed or
  adaptive policy strategizes first while none is open, once before a build, then by its
  share.
- **review** (rules) the best elite that is not the seed, has no review and is not being
  reviewed, while reviews (with the ones in flight) are fewer than ``REVIEW_RATIO`` per
  build done plus one, at most one before a build. A fixed or adaptive policy reviews such
  an elite by its share.
- otherwise **build**, with the open strategy followed by the fewest fresh builds taken
  (the earliest on a tie), or none when none is open: the strategy a fresh build follows,
  when the build-mode bandit picks one (``bandit.py``; as in the swarm, a refinement or a
  crossover follows none, and is not counted as a build of any).

So the other stages take at most ``MOST_BETWEEN_BUILDS`` tasks in a row and the team
always builds again (a fixed or adaptive policy is held to the same bound, which its
shares would only approach): builds are what spend the evaluation budget, so a search
cannot go on forever on stages that spend none.

This module has one job: choosing the next task, and the shares that choice keeps.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Collection, Mapping, Sequence

from refactory_packages.team.board import Board

#: The stages, in the order the rules consider them.
STAGES = ("research", "strategize", "review", "build")
#: The policies, by the name the ``stages`` option takes.
POLICIES = ("rules", "fixed", "adaptive")
#: Strategies the rules keep open, and the builds after which a strategy is no longer open.
MIN_OPEN_STRATEGIES = 2
STRATEGY_BUILDS = 2
#: Reviews per build, about one per three, and the elites a review may take.
REVIEW_RATIO = 0.34
ELITE_K = 3
#: The most tasks in a row the rules give the other stages before a build: one research,
#: ``MIN_OPEN_STRATEGIES`` strategize tasks and one review.
MOST_BETWEEN_BUILDS = 1 + MIN_OPEN_STRATEGIES + 1

#: The swarm's order of the stages in a share (``stages.STAGES``): the order shares are
#: summed and compared in, kept so a share is the swarm's to the last bit.
SHARE_STAGES = ("research", "strategize", "build", "review")
#: The swarm's default shares: about the mix the rules made on its C2 problem (research
#: ~1%, strategize ~8%, review ~25%, build ~66% of tasks), nudged towards research and
#: away from review.
DEFAULT_SHARES = {"research": 0.05, "strategize": 0.10, "build": 0.70, "review": 0.15}
#: Adaptive: a stage's rated need (0-3) as a multiplier on its default share.
RATING_WEIGHT = {0: 0.3, 1: 0.6, 2: 1.0, 3: 1.6}
#: The rating a stage gets when the rating call does not give one.
DEFAULT_RATING = 2
#: The least share of tasks build keeps.
MIN_BUILD_SHARE = 0.4
#: Adaptive: builds without a new best that count as one stall window (stalls count up to
#: ``MAX_STALL``), and the builds whose invalid share counts.
STALL_BUILDS = 4
MAX_STALL = 3.0
INVALID_WINDOW = 8


@dataclass(frozen=True)
class Task:
    """One task for an agent: a ``stage`` in ``STAGES``; for a build, the open strategy a
    fresh build follows (if any); for a review, the candidate it reviews."""

    stage: str
    strategy: str | None = None
    target: str | None = None


@dataclass(frozen=True)
class Busy:
    """What is in flight on a board while its next task is chosen: tasks per stage
    (``stages``) and the candidates reviews are taking (``reviewing``). A fresh build in
    flight is in ``strategy_builds`` already: counted when it was taken."""

    stages: Mapping[str, int] = field(default_factory=dict)
    reviewing: Collection[str] = ()


NONE_BUSY = Busy()


def rules(board: Board, *, stage_tasks: Mapping[str, int], since_build: Mapping[str, int],
          strategy_builds: Mapping[str, int], elites: Sequence[str],
          busy: Busy = NONE_BUSY) -> Task:
    """The next task by the swarm's rules (see the module docstring). ``stage_tasks`` and
    ``since_build`` count each stage's tasks so far and since the last build, in flight and
    failed ones too; ``strategy_builds`` the fresh builds taken following each strategy (by
    id), in flight and failed ones too; ``elites`` are board candidate ids, best first,
    chosen on the selection side (``Board.elites`` on val means, ``ELITE_K`` of them);
    ``busy`` is what is in flight on the board."""
    if not stage_tasks.get("research"):
        return Task("research")
    open_now = _open(board, strategy_builds)
    if (len(open_now) + busy.stages.get("strategize", 0) < MIN_OPEN_STRATEGIES
            and since_build.get("strategize", 0) < MIN_OPEN_STRATEGIES):
        return Task("strategize")
    done = stage_tasks.get("build", 0) - busy.stages.get("build", 0)
    if not since_build.get("review") and stage_tasks.get("review", 0) < REVIEW_RATIO * done + 1:
        target = _review_target(board, elites, busy)
        if target is not None:
            return Task("review", target=target)
    return _build(open_now, strategy_builds)


def by_shares(board: Board, shares: Mapping[str, float], *, stage_tasks: Mapping[str, int],
              since_build: Mapping[str, int], strategy_builds: Mapping[str, int],
              elites: Sequence[str], busy: Busy = NONE_BUSY) -> Task:
    """The next task by ``shares`` (``Shares.shares``: a fixed or adaptive policy's, see
    the module docstring; ``Island._share_task``): research and a strategy first, then the
    feasible stage furthest below its share of the tasks taken. The other arguments are
    ``rules``'."""
    open_now = _open(board, strategy_builds)
    if sum(since_build.values()) >= MOST_BETWEEN_BUILDS:
        return _build(open_now, strategy_builds)
    if shares["research"] > 0 and not stage_tasks.get("research"):
        return Task("research")
    if (shares["strategize"] > 0 and not busy.stages.get("strategize") and not open_now
            and not since_build.get("strategize")):
        return Task("strategize")
    feasible = ["build"] + [stage for stage in ("research", "strategize") if shares[stage] > 0]
    target = _review_target(board, elites, busy) if shares["review"] > 0 else None
    if target is not None:
        feasible.append("review")
    total = sum(stage_tasks.get(stage, 0) for stage in SHARE_STAGES) + 1
    stage = max(feasible, key=lambda k: (shares[k] - stage_tasks.get(k, 0) / total, shares[k]))
    if stage == "review":
        return Task("review", target=target)
    if stage in ("research", "strategize"):
        return Task(stage)
    return _build(open_now, strategy_builds)


def tried(strategy_builds: Mapping[str, int]) -> frozenset[str]:
    """The strategies closed by their builds: followed by ``STRATEGY_BUILDS`` or more fresh
    builds taken (``strategy_builds``: in flight and failed ones too), which the swarm
    marks ``tried`` (``Island._build_task``). The strategize view shows them so
    (``Board.render_strategies``), as no build follows them again."""
    return frozenset(s for s, count in strategy_builds.items() if count >= STRATEGY_BUILDS)


def _open(board: Board, strategy_builds: Mapping[str, int]) -> list:
    """The strategies open for a build: not superseded, and not ``tried`` (followed by
    fewer than ``STRATEGY_BUILDS`` fresh builds taken, never only those that landed a
    candidate)."""
    closed = tried(strategy_builds)
    return [s for s in board.open_strategies() if s.id not in closed]


def _review_target(board: Board, elites: Sequence[str], busy: Busy) -> str | None:
    """The best elite that is not the seed, has no review and is not being reviewed."""
    for candidate in elites:
        entry = board.get(candidate)
        if (entry is not None and entry.mode != "seed" and board.review_of(candidate) is None
                and candidate not in busy.reviewing):
            return candidate
    return None


def _build(open_now: list, strategy_builds: Mapping[str, int]) -> Task:
    """A build, following the open strategy with the fewest fresh builds taken (the
    earliest on a tie), or none."""
    follow = min(open_now, key=lambda s: strategy_builds.get(s.id, 0), default=None)
    return Task("build", strategy=follow.id if follow is not None else None)


# ── the shares a fixed or adaptive policy keeps ──────────────────────────────


def normalize(shares: Mapping[str, Any]) -> dict[str, float]:
    """``shares`` checked and made to sum to 1 (a stage not named gets 0): refused
    (``ValueError``) when it names an unknown stage, a share is not a number or is below
    0, or build's share is not above 0 (nothing is made without builds)."""
    unknown = sorted(set(shares) - set(SHARE_STAGES))
    if unknown:
        raise ValueError(f"the shares name {', '.join(unknown)}, which is not a stage; the "
                         f"stages are {', '.join(SHARE_STAGES)}")
    out: dict[str, float] = {}
    for stage in SHARE_STAGES:
        value = shares.get(stage, 0.0)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not value >= 0:
            raise ValueError(f"a stage's share is a number of 0 or more, not {stage}={value!r}")
        out[stage] = float(value)
    if out["build"] <= 0:
        raise ValueError("the build share must be above 0: nothing is made without builds")
    total = sum(out.values())
    return {stage: value / total for stage, value in out.items()}


def parse_shares(value: Any) -> dict[str, float]:
    """The ``shares`` option -- ``stage:share`` pairs, comma-separated (``build:0.7,
    review:0.15``), or a mapping -- normalized (``normalize``); anything else is refused
    (``ValueError``)."""
    if isinstance(value, Mapping):
        return normalize(value)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"the shares option is stage:share pairs, comma-separated (for "
                         f"example build:0.7,review:0.15), not {value!r}")
    shares: dict[str, float] = {}
    for pair in value.split(","):
        stage, colon, number = pair.strip().partition(":")
        stage = stage.strip()
        try:
            share = float(number)
        except ValueError:
            share = None
        if not colon or not stage or share is None:
            raise ValueError(f"the shares option is stage:share pairs, comma-separated (for "
                             f"example build:0.7,review:0.15); {pair.strip()!r} is not one")
        if stage in shares:
            raise ValueError(f"the shares option names {stage} more than once")
        shares[stage] = share
    return normalize(shares)


def floor_build(shares: Mapping[str, float]) -> dict[str, float]:
    """``shares`` with at least ``MIN_BUILD_SHARE`` on build, the other stages sharing the
    rest in their proportions."""
    if shares["build"] >= MIN_BUILD_SHARE:
        return dict(shares)
    rest = sum(v for k, v in shares.items() if k != "build")
    return {k: (MIN_BUILD_SHARE if k == "build" else v / rest * (1 - MIN_BUILD_SHARE))
            for k, v in shares.items()}


def shares_from_ratings(ratings: Mapping[str, int]) -> dict[str, float]:
    """An adaptive policy's starting shares: the default shares weighted by each stage's
    rated need (``RATING_WEIGHT``; a stage not rated, ``DEFAULT_RATING``), with build's
    floor."""
    raw = {k: DEFAULT_SHARES[k] * RATING_WEIGHT.get(int(ratings.get(k, DEFAULT_RATING)), 1.0)
           for k in SHARE_STAGES}
    return floor_build(normalize(raw))


@dataclass
class Shares:
    """A fixed or adaptive policy's shares on one board (``StageState``): ``mode``
    ``fixed`` or ``adaptive``, the ``base`` shares (normalized), the builds since the best
    last rose (``since_improvement``) and, for the latest ``INVALID_WINDOW`` builds that
    made a candidate, the share of it that was invalid (``recent_invalid``)."""

    mode: str = "fixed"
    base: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_SHARES))
    since_improvement: int = 0
    recent_invalid: deque = field(default_factory=lambda: deque(maxlen=INVALID_WINDOW))

    def shares(self) -> dict[str, float]:
        """The shares now: the base for ``fixed``; for ``adaptive``, research and strategize
        raised by the stall (up to ``MAX_STALL`` windows of ``STALL_BUILDS``) and review by
        the invalid share, with build's floor."""
        if self.mode != "adaptive":
            return dict(self.base)
        stall = min(MAX_STALL, self.since_improvement / max(1, STALL_BUILDS))
        invalid = (sum(self.recent_invalid) / len(self.recent_invalid)
                   if self.recent_invalid else 0.0)
        mult = {"research": 1 + stall, "strategize": 1 + stall, "build": 1.0,
                "review": 1 + 2 * invalid}
        return floor_build(normalize({k: self.base[k] * mult[k] for k in SHARE_STAGES}))

    def record_build(self, improved: bool, made: int, valid: int) -> None:
        """A build done: whether it raised the best, and the candidates it ``made`` and how
        many were ``valid``."""
        self.since_improvement = 0 if improved else self.since_improvement + 1
        if made:
            self.recent_invalid.append((made - valid) / made)

    def snapshot(self) -> dict[str, Any]:
        """The shares now and the stall (for a report)."""
        return {"mode": self.mode,
                "shares": {k: round(v, 3) for k, v in self.shares().items()},
                "since_improvement": self.since_improvement}

    def state_dict(self) -> dict[str, Any]:
        return {"mode": self.mode, "base": dict(self.base),
                "since_improvement": self.since_improvement,
                "recent_invalid": list(self.recent_invalid)}

    @classmethod
    def from_state_dict(cls, data: Any) -> "Shares":
        """The shares ``state_dict`` wrote; anything else is refused (``ValueError``),
        never repaired."""
        if (not isinstance(data, dict) or set(data) != {"mode", "base", "since_improvement",
                                                        "recent_invalid"}
                or data["mode"] not in ("fixed", "adaptive")
                or isinstance(data["since_improvement"], bool)
                or not isinstance(data["since_improvement"], int)
                or data["since_improvement"] < 0
                or not isinstance(data["recent_invalid"], list)
                or len(data["recent_invalid"]) > INVALID_WINDOW
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1
                       for v in data["recent_invalid"])):
            raise ValueError(f"shares: the state is a mode, base shares, a stall count and "
                             f"at most {INVALID_WINDOW} invalid shares, not {data!r}")
        if not isinstance(data["base"], dict) or set(data["base"]) != set(SHARE_STAGES):
            raise ValueError(f"shares: the base shares are a share per stage of "
                             f"{', '.join(SHARE_STAGES)}, not {data['base']!r}")
        normalize(data["base"])  # checked, and kept as saved: a resumed run's shares to the bit
        base = {stage: float(data["base"][stage]) for stage in SHARE_STAGES}
        return cls(mode=data["mode"], base=base,
                   since_improvement=data["since_improvement"],
                   recent_invalid=deque((float(v) for v in data["recent_invalid"]),
                                        maxlen=INVALID_WINDOW))
