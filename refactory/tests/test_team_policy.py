"""The team's stage policies (``refactory_packages/team/policy.py``): the swarm's rules,
fixed shares and adaptive shares.

Rules: research once, keep two strategies open, review about one elite per three builds,
otherwise build, following the open strategy with the fewest fresh builds taken. With
tasks in flight (``Busy``) a stage in flight is not taken again and reviews count the
builds done. Fixed and adaptive: research and a strategy first, then the feasible stage
furthest below its share; adaptive shares move with stalls and invalid builds, the swarm's
to the last bit; on seeded, scripted histories both choose the swarm's stages, pinned from
its code. Every policy is bounded by the tasks taken, never by what landed on the board:
even when every other stage fails the team builds again within ``MOST_BETWEEN_BUILDS``
tasks, and a strategy closes after the fresh builds taken following it, in flight, failed
or refused as much as landed, as the swarm's does. Each test fails when the behaviour it
names is reverted.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from typing import Callable

import pytest

from refactory_packages.team.board import Board
from refactory_packages.team.island import Island
from refactory_packages.team.policy import (
    DEFAULT_SHARES, ELITE_K, INVALID_WINDOW, MIN_BUILD_SHARE, MIN_OPEN_STRATEGIES,
    MOST_BETWEEN_BUILDS, REVIEW_RATIO, STALL_BUILDS, STRATEGY_BUILDS, Busy, Shares, Task,
    by_shares, normalize, parse_shares, rules, shares_from_ratings, tried,
)

SEED = "c0"


def _board(*, strategies: int = 0) -> Board:
    board = Board()
    board.add_candidate(SEED, author="seed", mode="seed")
    for index in range(strategies):
        board.add_strategy(title=f"S{index + 1}", approach="A.", author="strategist-1")
    return board


def _next(board: Board, elites: list[str] = (), busy: Busy = Busy(),  # type: ignore[assignment]
          taken: dict[str, int] | None = None, **counts: int) -> Task:
    """The rules' next task, with ``counts`` as ``stage_tasks`` (``research=1`` by default)
    and ``since_<stage>`` ones as ``since_build``, ``taken`` as ``strategy_builds`` (the
    fresh builds taken per strategy) and ``busy`` in flight."""
    stage_tasks = {"research": 1, **{k: v for k, v in counts.items() if not k.startswith("since_")}}
    since = {k[len("since_"):]: v for k, v in counts.items() if k.startswith("since_")}
    return rules(board, stage_tasks=stage_tasks, since_build=since, strategy_builds=taken or {},
                 elites=list(elites), busy=busy)


def test_research_is_the_first_task_and_is_not_tried_again():
    board = _board()
    assert rules(board, stage_tasks={}, since_build={}, strategy_builds={},
                 elites=[]) == Task("research")
    # Taken once, failed (no note landed): the next task is another stage.
    assert _next(board).stage == "strategize"


def test_strategize_keeps_two_strategies_open_at_most_two_tasks_before_a_build():
    board = _board()
    assert _next(board).stage == "strategize"
    assert _next(board, since_strategize=1).stage == "strategize"
    assert _next(board, since_strategize=MIN_OPEN_STRATEGIES) == Task("build"), (
        "two strategize tasks in a row, neither landed: build without a strategy")
    board.add_strategy(title="S1", approach="A.", author="strategist-1")
    assert _next(board).stage == "strategize", "one open strategy is too few"
    board.add_strategy(title="S2", approach="A.", author="strategist-1")
    assert _next(board) == Task("build", strategy="s1")


def test_a_strategy_followed_twice_or_superseded_is_no_longer_open():
    board = _board(strategies=2)
    assert _next(board, build=1, taken={"s1": 1}) == Task("build", strategy="s2"), (
        "the one followed by the fewest fresh builds")
    assert _next(board, build=2, taken={"s1": 1, "s2": 1}) == Task("build", strategy="s1"), (
        "the earliest on a tie")
    assert _next(board, build=3, taken={"s1": STRATEGY_BUILDS, "s2": 1}).stage == "strategize"
    assert tried({"s1": STRATEGY_BUILDS, "s2": 1, "s3": STRATEGY_BUILDS + 1}) == {"s1", "s3"}, (
        "closed by the builds taken, as the strategize view shows them")
    board.add_strategy(title="S3", approach="A.", author="strategist-1", supersedes="s2")
    assert _next(board, build=3, since_strategize=MIN_OPEN_STRATEGIES,
                 taken={"s1": STRATEGY_BUILDS, "s2": 1}) == Task("build", strategy="s3"), (
        "s1 is followed twice and s2 superseded: s3 alone is open")


def test_review_takes_the_best_unreviewed_elite_that_is_not_the_seed():
    board = _board(strategies=2)
    for cid in ("c1", "c2"):
        board.add_candidate(cid, author="builder-1", mode="fresh")
    assert _next(board, [SEED], build=2).stage == "build", "the seed is never reviewed"
    assert _next(board, [SEED, "c2", "c1"], build=2) == Task("review", target="c2")
    board.add_review(candidate="c2", author="reviewer-1", diagnosis="D.")
    assert _next(board, [SEED, "c2", "c1"], build=2) == Task("review", target="c1")
    board.add_review(candidate="c1", author="reviewer-1", diagnosis="D.")
    assert _next(board, [SEED, "c2", "c1"], build=2).stage == "build", "every elite reviewed"


def test_review_is_about_one_elite_per_three_builds_and_one_before_a_build():
    board = _board(strategies=2)
    board.add_candidate("c1", author="builder-1", mode="fresh", strategy="s1")
    elites = ["c1"]
    # Reviews fewer than a third of the builds plus one: two after one build or two, a
    # third after three.
    assert REVIEW_RATIO * 2 + 1 < 2 < REVIEW_RATIO * 3 + 1
    assert _next(board, elites, build=1).stage == "review"
    assert _next(board, elites, build=1, review=1).stage == "review"
    assert _next(board, elites, build=2, review=2).stage == "build"
    assert _next(board, elites, build=3, review=2).stage == "review"
    # A review just failed: the next is a build, though the elite still has no review.
    assert _next(board, elites, build=9, review=1, since_review=1).stage == "build"


def _simulate(tasks: int, lands: Callable[[Task, int], bool], *, migrant: bool = False
              ) -> list[str]:
    """The stages the rules choose for ``tasks`` tasks, each landing on the board when
    ``lands`` says so; a build that lands is a new lineage and the best on val, so the
    elites always hold an unreviewed candidate. ``migrant``: the board holds a candidate
    other than the seed before any build."""
    board = _board()
    val = {SEED: 0.0}
    if migrant:
        board.add_candidate("m1", author="migrant", mode="fresh")
        val["m1"] = 0.5
    stage_tasks: Counter[str] = Counter()
    since_build: Counter[str] = Counter()
    strategy_builds: Counter[str] = Counter()
    taken = []
    for n in range(tasks):
        elites = [e.id for e in board.elites(val, ELITE_K)]
        task = rules(board, stage_tasks=stage_tasks, since_build=since_build,
                     strategy_builds=strategy_builds, elites=elites)
        if lands(task, n):
            if task.stage == "research":
                board.add_note(kind="research", title="T", body="B.", author="r")
            elif task.stage == "strategize":
                board.add_strategy(title="T", approach="A.", author="s")
            elif task.stage == "review":
                board.add_review(candidate=task.target or "", author="v", diagnosis="D.")
            else:
                board.add_candidate(f"c{n + 1}", author="b", mode="fresh", strategy=task.strategy)
                val[f"c{n + 1}"] = float(n + 1)
        taken.append(task.stage)
        stage_tasks[task.stage] += 1
        since_build = Counter() if task.stage == "build" else since_build + Counter([task.stage])
        if task.strategy is not None:
            strategy_builds[task.strategy] += 1
    return taken


def _longest_without_a_build(taken: list[str]) -> int:
    return max(len(run) for run in "".join("b" if s == "build" else "x" for s in taken).split("b"))


def test_when_every_other_stage_fails_the_team_still_builds_within_the_bound():
    taken = _simulate(200, lambda task, _n: task.stage == "build")
    assert _longest_without_a_build(taken) == 3 <= MOST_BETWEEN_BUILDS
    assert taken[:4] == ["research", "strategize", "strategize", "build"]
    assert taken[4:8] == ["strategize", "strategize", "review", "build"]
    assert taken.count("build") >= 200 // (MOST_BETWEEN_BUILDS + 1)
    # The bound is reached when a reviewable candidate is there before the first build.
    taken = _simulate(50, lambda task, _n: task.stage == "build", migrant=True)
    assert taken[:5] == ["research", "strategize", "strategize", "review", "build"]
    assert _longest_without_a_build(taken) == MOST_BETWEEN_BUILDS


def test_whatever_lands_the_team_builds_again_within_the_bound():
    nothing = _simulate(60, lambda _task, _n: False)
    assert _longest_without_a_build(nothing) <= MOST_BETWEEN_BUILDS
    assert nothing.count("research") == 1 and nothing.count("review") == 0
    for seed in range(20):
        rng = random.Random(seed)
        taken = _simulate(300, lambda _task, _n: rng.random() < 0.5, migrant=bool(seed % 2))
        assert _longest_without_a_build(taken) <= MOST_BETWEEN_BUILDS, seed


def test_when_everything_lands_the_mix_is_mostly_builds():
    taken = _simulate(120, lambda _task, _n: True)
    counts = Counter(taken)
    assert counts["research"] == 1
    assert counts["review"] < REVIEW_RATIO * counts["build"] + 2
    assert counts["build"] > counts["strategize"] + counts["review"]
    assert counts["strategize"] <= counts["build"] // STRATEGY_BUILDS + MIN_OPEN_STRATEGIES


# ── tasks in flight ────────────────────────────────────────────────────────


def test_a_research_or_review_in_flight_is_not_taken_again():
    board = _board(strategies=2)
    board.add_candidate("c1", author="builder-1", mode="fresh", strategy="s1")
    board.add_candidate("c2", author="builder-1", mode="fresh", strategy="s2")
    # Research in flight: stage_tasks counts it, so the next agent strategizes or builds.
    assert rules(board, stage_tasks={"research": 1}, since_build={}, strategy_builds={},
                 elites=[], busy=Busy(stages={"research": 1})).stage != "research"
    elites = ["c2", "c1"]
    busy = Busy(stages={"review": 1}, reviewing={"c2"})
    assert _next(board, elites, build=4, review=1, busy=busy) == Task("review", target="c1")
    busy = Busy(stages={"review": 2}, reviewing={"c2", "c1"})
    assert _next(board, elites, build=4, review=2, busy=busy).stage == "build"


def test_strategize_counts_the_strategies_in_flight():
    board = _board(strategies=1)
    assert _next(board).stage == "strategize"
    assert _next(board, busy=Busy(stages={"strategize": 1})).stage == "build", (
        "one open and one being written make two")


def test_a_strategy_closes_on_the_fresh_builds_taken_not_on_the_candidates_landed():
    board = _board(strategies=2)
    # s1 followed twice, one build failed and one in flight: neither landed, s1 is closed.
    assert _next(board, build=2, busy=Busy(stages={"build": 1}), taken={"s1": 2}).stage == (
        "strategize"), "s2 alone is open"
    assert _next(board, build=2, busy=Busy(stages={"build": 1}), taken={"s1": 2},
                 since_strategize=MIN_OPEN_STRATEGIES) == Task("build", strategy="s2")
    assert _next(board, build=4, busy=Busy(stages={"build": 1}), taken={"s1": 2, "s2": 2},
                 since_strategize=MIN_OPEN_STRATEGIES) == Task("build"), (
        "s1 and s2 each followed twice, nothing landed: none is open")
    # Two candidates landed from s1, but it was followed once (the board alone cannot say).
    for cid in ("c1", "c2"):
        board.add_candidate(cid, author="builder-1", mode="fresh", parents=[SEED], strategy="s1")
    assert _next(board, build=2, taken={"s1": 1, "s2": 1}) == Task("build", strategy="s1")


def _taken_in_turn(stages: str, builds_land: bool, tasks: int = 40) -> tuple[list[str], Island]:
    """The tasks a policy (``rules`` or ``fixed``) chooses one at a time on an island that
    counts each as the loop does when it is chosen (``Island.count``, in
    ``TeamLoop._schedule``), as ``_History.run``'s tokens, and the island. Research and
    strategize always land; each build is a fresh one following the strategy the policy
    names (when one is open), and lands a candidate when ``builds_land``, else fails and
    lands nothing. No elite is offered for review, so a candidate landed changes nothing
    else the policy reads."""
    island = Island(0, shares=Shares("fixed") if stages == "fixed" else None)
    island.board.add_candidate(SEED, author="seed", mode="seed")
    tokens = []
    for n in range(tasks):
        counts = {"stage_tasks": island.stage_tasks, "since_build": island.since_build,
                  "strategy_builds": island.strategy_builds}
        task = (rules(island.board, **counts, elites=[]) if island.shares is None
                else by_shares(island.board, island.shares.shares(), **counts, elites=[]))
        island.count(task.stage, task.strategy)
        if task.stage == "research":
            island.board.add_note(kind="research", title="T", body="B.", author="r")
        elif task.stage == "strategize":
            island.board.add_strategy(title="T", approach="A.", author="s")
        elif builds_land:
            island.board.add_candidate(f"c{n + 1}", author="b", mode="fresh", parents=[SEED],
                                       strategy=task.strategy)
        tokens.append(task.stage[0].upper() if task.stage != "build"
                      else "B" + (f":{task.strategy}" if task.strategy else ""))
    return tokens, island


@pytest.mark.parametrize("stages", ["rules", "fixed"])
def test_a_strategy_whose_fresh_builds_fail_closes_after_as_many_as_one_whose_builds_land(
        stages):
    """The swarm closes a strategy after ``STRATEGY_BUILDS`` fresh builds taken
    (``Strategy.builds``, counted in ``Island._build_task``), whatever came of them. So do
    ours: a history whose every build fails chooses the same tasks as one whose every
    build lands, each strategy followed ``STRATEGY_BUILDS`` times and then closed, though
    not one of the failed builds landed a candidate."""
    landed, island = _taken_in_turn(stages, builds_land=True)
    failed, empty = _taken_in_turn(stages, builds_land=False)
    assert failed == landed
    followed = Counter(token for token in failed if token.startswith("B:"))
    last = max(followed, key=lambda token: int(token[3:]))
    assert len(followed) >= 4 and all(n == STRATEGY_BUILDS for token, n in followed.items()
                                      if token != last)
    assert empty.strategy_builds == island.strategy_builds
    assert not any(empty.board.builds_of(s.id) for s in empty.board.strategies)
    if stages == "rules":
        assert failed[:12] == ["R", "S", "S", "B:s1", "B:s2", "B:s1", "S", "B:s3", "B:s2", "S",
                               "B:s4", "B:s3"]
    else:
        assert failed[:8] == ["R", "S", "B:s1", "B:s1", "S", "B:s2", "B:s2", "S"]


def test_reviews_count_the_builds_done_not_those_in_flight():
    board = _board(strategies=2)
    board.add_candidate("c1", author="builder-1", mode="fresh", strategy="s1")
    elites = ["c1"]
    assert _next(board, elites, build=3, review=2).stage == "review"
    assert _next(board, elites, build=3, review=2,
                 busy=Busy(stages={"build": 1})).stage == "build", (
        "two builds done allow two reviews; the third build is still in flight")


# ── fixed and adaptive shares ──────────────────────────────────────────────


def _shared(board: Board, shares: dict[str, float] | None = None, elites: list[str] = (),
            busy: Busy = Busy(), taken: dict[str, int] | None = None,  # type: ignore[assignment]
            **counts: int) -> Task:
    stage_tasks = {k: v for k, v in counts.items() if not k.startswith("since_")}
    since = {k[len("since_"):]: v for k, v in counts.items() if k.startswith("since_")}
    return by_shares(board, normalize(shares or DEFAULT_SHARES), stage_tasks=stage_tasks,
                     since_build=since, strategy_builds=taken or {}, elites=list(elites),
                     busy=busy)


def test_shares_research_and_strategize_first_then_the_stage_furthest_below_its_share():
    board = _board()
    assert _shared(board) == Task("research")
    assert _shared(board, research=1, since_research=1) == Task("strategize")
    assert _shared(board, research=1, strategize=1, since_research=1,
                   since_strategize=1) == Task("build"), "one strategize before a build"
    board.add_strategy(title="S1", approach="A.", author="strategist-1")
    # 1 research, 1 strategize, 8 builds of 10 taken: research (0.05 - 1/11) and
    # strategize (0.10 - 1/11) are nearer their shares than build (0.70 - 8/11) is...
    assert _shared(board, research=1, strategize=1, build=8) == Task("strategize")
    # ... and with no strategize share, build is furthest below.
    assert _shared(board, {"research": 0.05, "build": 0.95}, research=1, strategize=1,
                   build=8) == Task("build", strategy="s1")


def test_shares_review_an_unreviewed_elite_by_its_share():
    board = _board(strategies=1)
    board.add_candidate("c1", author="builder-1", mode="fresh", strategy="s1")
    counts = {"research": 1, "strategize": 1, "build": 6}
    assert _shared(board, elites=["c1"], **counts) == Task("review", target="c1")
    assert _shared(board, elites=["c1"], busy=Busy(stages={"review": 1}, reviewing={"c1"}),
                   review=1, **counts).stage != "review", "c1 is being reviewed"
    assert _shared(board, {"build": 1.0}, elites=["c1"], **counts).stage == "build"


def test_shares_are_held_to_the_rules_bound_on_tasks_between_builds():
    board = _board(strategies=1)
    shares = {"research": 0.5, "strategize": 0.3, "build": 0.2}
    assert _shared(board, shares, research=1, build=1, since_research=MOST_BETWEEN_BUILDS
                   ).stage == "build"
    assert _shared(board, shares, research=1, build=1, since_research=1) == Task("strategize")


def test_shares_are_checked_and_normalized():
    assert parse_shares("build:7,review:3") == {"research": 0.0, "strategize": 0.0,
                                                 "build": 0.7, "review": 0.3}
    assert parse_shares({"build": 1}) == {"research": 0.0, "strategize": 0.0, "build": 1.0,
                                          "review": 0.0}
    for bad, says in [("build:0.7,plan:0.3", "plan, which is not a stage"),
                      ("review:1", "the build share must be above 0"),
                      ("build:-1", "a number of 0 or more"),
                      ("build=0.7", "is not one"), ("build:0.5,build:0.5", "more than once"),
                      ("", "stage:share pairs"), (7, "stage:share pairs")]:
        with pytest.raises(ValueError, match=says):
            parse_shares(bad)


def test_adaptive_shares_are_the_swarms_to_the_last_bit():
    """Pinned from refactory-swarm ``stages.py`` (``shares_from_ratings``,
    ``StageState.shares``), and compared with it on 2,000 random histories (0 mismatches)
    when the port was written."""
    assert normalize(DEFAULT_SHARES) == DEFAULT_SHARES
    assert shares_from_ratings({"research": 3, "strategize": 0, "build": 2, "review": 1}) == {
        "research": 0.08888888888888892, "strategize": 0.03333333333333333,
        "build": 0.7777777777777778, "review": 0.1}
    assert shares_from_ratings({}) == DEFAULT_SHARES
    shares = Shares("adaptive")
    for made, valid in [(1, 0), (1, 1), (0, 0), (1, 1), (1, 1), (1, 0)]:
        shares.record_build(False, made, valid)
    assert shares.shares() == {"research": 0.0929368029739777,
                               "strategize": 0.1858736059479554,
                               "build": 0.5204460966542751, "review": 0.20074349442379183}
    stalled = Shares("adaptive")
    for _ in range(20):
        stalled.record_build(False, 1, 0)
    assert stalled.shares() == {"research": 0.1142857142857143,
                                "strategize": 0.2285714285714286, "build": MIN_BUILD_SHARE,
                                "review": 0.2571428571428571}
    stalled.record_build(True, 1, 1)
    assert stalled.since_improvement == 0 and len(stalled.recent_invalid) == INVALID_WINDOW
    assert Shares("fixed", base={"research": 0.0, "strategize": 0.0, "build": 1.0,
                                 "review": 0.0}).shares()["build"] == 1.0


def test_shares_state_round_trips_exactly_and_refuses_anything_else():
    shares = Shares("adaptive", base=shares_from_ratings({"research": 3}))
    for made, valid in [(1, 0), (1, 1), (0, 0)]:
        shares.record_build(False, made, valid)
    again = Shares.from_state_dict(shares.state_dict())
    assert again.state_dict() == shares.state_dict() and again.shares() == shares.shares()
    for bad in [None, {}, {**shares.state_dict(), "mode": "rules"},
                {**shares.state_dict(), "recent_invalid": [2]},
                {**shares.state_dict(), "since_improvement": -1},
                {**shares.state_dict(), "base": {"build": 1.0}},
                {**shares.state_dict(), "extra": 1}]:
        with pytest.raises(ValueError, match="shares: "):
            Shares.from_state_dict(bad)


# ── the swarm's fixed and adaptive choices ─────────────────────────────────


@dataclass
class _Flight:
    """A task taken in a scripted history, and what will come of it (drawn when taken)."""

    step: int
    stage: str
    target: str | None  # a review's candidate; a build's offered strategy
    fresh: bool
    parent: str
    made: int
    valid: int
    improved: bool
    lands: float
    score: float


class _History:
    """A seeded, scripted history on one board, its stages chosen by ``by_shares`` with
    what the loop keeps (``Island.count``, ``TeamLoop._next_task``, ``_record_build``: the
    tasks per stage, and the fresh builds per strategy, counted when taken); see
    ``test_fixed_and_adaptive_choose_the_swarms_stages``. Each step finishes the oldest
    tasks in flight until 0-3 are left, then takes one; the draws are made in an order the
    choices alone fix, so a policy that chooses the same stages sees the same history.
    The swarm's choices were made by driving its code from ``choose``, ``start`` and
    ``finish`` alongside ours."""

    #: The steps whose builds never raise the best, and whose builds make invalid candidates.
    STALL = range(16, 36)
    INVALID = range(31, 49)

    def __init__(self, seed: int, shares: Shares) -> None:
        self.rng = random.Random(seed)
        self.shares = shares
        self.board = _board()
        self.val = {SEED: 0.5}
        self.stage_tasks: Counter[str] = Counter()
        self.since_build: Counter[str] = Counter()
        self.strategy_builds: Counter[str] = Counter()
        self.inflight: list[_Flight] = []
        #: The steps chosen with ``MOST_BETWEEN_BUILDS`` tasks taken since the last build.
        self.bound: list[int] = []

    def run(self, tasks: int) -> list[str]:
        """The ``tasks`` choices, each a token: ``R`` research, ``S`` strategize,
        ``V:<candidate>`` a review, ``B`` or ``B:<strategy>`` a build and the strategy a
        fresh one would follow."""
        tokens = []
        for step in range(1, tasks + 1):
            keep = self.rng.randint(0, 3)
            while len(self.inflight) > keep:
                self.finish(self.inflight.pop(0))
            elites = [entry.id for entry in self.board.elites(self.val, ELITE_K)]
            fresh, lands, made, valid, score = (self.rng.random() for _ in range(5))
            if sum(self.since_build.values()) >= MOST_BETWEEN_BUILDS:
                self.bound.append(step)
            stage, target = self.choose(elites, fresh < 0.5)
            tokens.append(stage[0].upper() if stage in ("research", "strategize") else
                          ("V" if stage == "review" else "B") + (f":{target}" if target else ""))
            non_seed = [e for e in elites if e != SEED]
            # A build follows its offered strategy when the draw says, or when it cannot
            # refine (``Island._build_task``'s modes, its draws scripted so).
            is_fresh = stage == "build" and target is not None and (fresh < 0.5 or not non_seed)
            if step in self.INVALID:
                n = 1 + int(made * 3)
                ok = int(valid * n)
            else:
                n = int(made < 0.9)
                ok = n if valid < 0.85 else 0
            # A build of each mode fails (makes nothing) or is refused (makes only invalid
            # candidates) by the same draws: a fresh one too.
            self.start(_Flight(step, stage, target, is_fresh, non_seed[0] if non_seed else SEED,
                               n, ok, bool(ok) and step not in self.STALL and score < 0.4,
                               lands, score))
        return tokens

    def choose(self, elites: list[str], fresh: bool) -> tuple[str, str | None]:
        """Ours: the stage, and a review's target or the strategy a build offers."""
        busy = Busy(stages=Counter(f.stage for f in self.inflight),
                    reviewing=frozenset(f.target for f in self.inflight if f.stage == "review"))
        task = by_shares(self.board, self.shares.shares(), stage_tasks=self.stage_tasks,
                         since_build=self.since_build, strategy_builds=self.strategy_builds,
                         elites=elites, busy=busy)
        return task.stage, task.target or task.strategy

    def start(self, flight: _Flight) -> None:
        self.stage_tasks[flight.stage] += 1
        self.since_build = (Counter() if flight.stage == "build"
                            else self.since_build + Counter([flight.stage]))
        if flight.fresh and flight.target:
            self.strategy_builds[flight.target] += 1
        self.inflight.append(flight)

    def finish(self, flight: _Flight) -> bool:
        """``flight`` applied to the board (and a build to the shares); whether it landed.
        The first research note, and a strategy while none is open, always land (see the
        test's docstring)."""
        board, lands = self.board, flight.lands < 0.7
        if flight.stage == "research":
            lands = lands or not any(note.kind == "research" for note in board.notes)
            if lands:
                board.add_note(kind="research", title="T", body="B.", author="r")
        elif flight.stage == "strategize":
            lands = lands or not [s for s in board.open_strategies()
                                  if self.strategy_builds[s.id] < STRATEGY_BUILDS]
            if lands:
                board.add_strategy(title="T", approach="A.", author="s")
        elif flight.stage == "review":
            if lands:
                board.add_review(candidate=flight.target or "", author="v", diagnosis="D.")
        else:
            lands = bool(flight.valid)
            if lands:
                best = max(self.val.values())
                cid = f"c{flight.step}"
                board.add_candidate(cid, author="b", mode="fresh" if flight.fresh else "refine",
                                    parents=[SEED if flight.fresh else flight.parent],
                                    strategy=flight.target if flight.fresh else None)
                self.val[cid] = (best + 0.01 + flight.score / 10 if flight.improved
                                 else best * (0.5 + 0.49 * flight.lands))
            self.shares.record_build(flight.improved, flight.made, flight.valid)
        return lands


#: The shares of each case, as ``TeamLoop`` makes them (``_shares``, ``_open``): fixed
#: by default and by a run's ``shares`` option; adaptive from the default ratings (the
#: rating call failed) and from others.
RATED = {"research": 3, "strategize": 1, "build": 2, "review": 3}
CASES: dict[str, Callable[[], Shares]] = {
    "fixed": lambda: Shares("fixed"),
    "fixed_custom": lambda: Shares("fixed", base=parse_shares(
        "research:0.1,strategize:0.15,build:0.5,review:0.25")),
    "adaptive": lambda: Shares("adaptive", base=shares_from_ratings({})),
    "adaptive_rated": lambda: Shares("adaptive", base=shares_from_ratings(RATED)),
}
TASKS = 60


@pytest.mark.parametrize("case", list(CASES))
def test_fixed_and_adaptive_choose_the_swarms_stages(case):
    """On 5 seeded histories of 60 tasks for each of the four cases, ``by_shares`` chooses
    the stage the swarm chooses, the same review target and the same strategy for a build:
    1,200 choices in all, none different. Each history keeps 0-3 tasks in flight, lands research,
    strategies, reviews and builds by its draws -- a fresh build fails or is refused by
    them as any other build does, so a strategy closes on builds that landed nothing as on
    builds that landed -- and has a stretch of builds that never raise the best
    (``_History.STALL``) and one of builds that make invalid candidates (``INVALID``), so
    the adaptive shares move both ways.

    ``EXPECTED_CHOICES`` was made once by driving refactory-swarm's own ``Island.next_task``
    (``_share_task``, ``_review_target``, ``StageState``) through the same histories: its
    ``inflight`` and ``stage.started`` kept as its engine keeps them (``_worker``,
    ``_execute``, ``_build``, ``Island.record_build``), its shares made as its run makes
    them (``EngineConfig`` and ``Island.__init__`` normalizing a run's shares, ``_assess``
    the rated ones), its ``board.elites`` answering the history's elites and its
    ``_build_task``'s draws answering the history's build mode.

    The port differs from the swarm on purpose where a failed task would let the other
    stages go on without a build; the histories keep clear of it:

    - At most ``MOST_BETWEEN_BUILDS`` tasks between builds ("a fixed or adaptive policy is
      held to the same bound", policy.py): reached only where ``BOUND_REACHED`` says, and
      the swarm builds there too.
      ``test_the_bound_builds_where_the_swarms_shares_would_not`` shows it acting.
    - Research once, as the first task (policy.py; the swarm researches again while no
      research note has landed and none is in flight): a research lands while none has.
    - One strategize before a build while none is open (policy.py; the swarm strategizes
      again while none is open and none is in flight): a strategize lands while none is.

    One difference policy.py does not name: the swarm normalizes a run's shares once more
    (``Island.__init__``), so its base differs from ours in the last bit for some shares:
    47 of the 256 rating sets, the rated case's among them. No choice here differs by it.

    Not the policy's: the loop applies tasks in task order where the swarm's land as they
    finish (the histories finish the oldest first, an order both have), and a build of
    ours makes at most one candidate where the swarm's make several (the histories' make
    up to three; the shares take any number).
    """
    base = CASES[case]().base
    assert (normalize(base) != base) == (case == "adaptive_rated"), (
        "the swarm's base differs from ours in the last bit in the rated case alone")
    reached = []
    for seed, expected in enumerate(EXPECTED_CHOICES[case]):
        history = _History(seed, CASES[case]())
        assert history.run(TASKS) == expected.split(), f"{case}, seed {seed}"
        reached += [(seed, step) for step in history.bound]
    assert reached == BOUND_REACHED[case]
    assert all(EXPECTED_CHOICES[case][seed].split()[step - 1].startswith("B")
               for seed, step in reached), "where the bound is reached, the swarm builds"


def test_the_bound_builds_where_the_swarms_shares_would_not():
    """The intended difference: on a stalled adaptive board, research and strategize are
    far below their raised shares, and the swarm (``SWARM_STALLED``, from its
    ``Island.next_task`` on the same board, shares and tasks taken) gives them 17 tasks in
    a row before it builds. Ours takes the swarm's first ``MOST_BETWEEN_BUILDS`` and then
    builds: builds are what spend the budget (policy.py)."""
    board = _board(strategies=1)
    board.add_note(kind="research", title="T", body="B.", author="r")
    shares = Shares("adaptive")
    for _ in range(3 * STALL_BUILDS):
        shares.record_build(False, 1, 1)
    stage_tasks = Counter({"research": 1, "strategize": 2, "build": 21})
    since_build: Counter[str] = Counter()
    ours = []
    for _ in range(MOST_BETWEEN_BUILDS + 1):
        task = by_shares(board, shares.shares(), stage_tasks=stage_tasks,
                         since_build=since_build, strategy_builds={}, elites=[SEED])
        ours.append(task.stage)
        stage_tasks[task.stage] += 1
        since_build[task.stage] += 1
    swarm = [{"R": "research", "S": "strategize", "B": "build"}[t] for t in SWARM_STALLED.split()]
    assert swarm.index("build") == 17
    assert ours[:MOST_BETWEEN_BUILDS] == swarm[:MOST_BETWEEN_BUILDS]
    assert ours[MOST_BETWEEN_BUILDS] == "build" != swarm[MOST_BETWEEN_BUILDS]


#: The swarm's choices on each case's histories, seeds 0 to 4, as ``_History.run``'s
#: tokens; made by refactory-swarm's ``Island.next_task`` on the same histories (see
#: ``test_fixed_and_adaptive_choose_the_swarms_stages``), and the (seed, step) choices
#: made with ``MOST_BETWEEN_BUILDS`` tasks since a build.
EXPECTED_CHOICES: dict[str, list[str]] = {
    "fixed": [
        ("R S B B:s1 B:s1 S B B V:c7 B:s2 B:s2 B:s2 S B:s3 B:s3 V:c12 B:s3 B:s3 S B:s4 "
         "B:s4 B:s4 S B:s5 B:s5 B:s5 B:s5 B:s5 R B:s5 S V:c27 B B:s6 B:s6 B:s6 S B:s7 "
         "B:s7 B:s7 B:s7 B:s7 V:c40 B:s7 V:c40 B:s7 B:s7 S B B B:s8 V:c50 B:s8 B:s8 S "
         "V:c54 B:s9 B:s9 B:s9 R"),
        ("R S B B:s1 B:s1 S B:s2 B:s2 S B B V:c5 B:s3 B:s3 B:s3 S B V:c14 B:s4 B:s4 B:s4 "
         "S B B:s5 V:c15 B:s5 B:s5 B:s5 S B B:s6 V:c28 B:s6 B:s6 B:s6 S B:s7 V:c33 B:s7 "
         "B:s7 B:s7 B:s7 S B V:c42 B:s8 B:s8 B:s8 R B:s8 B:s8 V:c40 B:s8 B:s8 S B B V:c56 "
         "B:s9 B:s9"),
        ("R S B B B B:s1 B:s1 S V:c5 B B B:s2 B:s2 V:c11 B:s2 S B:s3 B:s3 S B:s4 B:s4 "
         "B:s4 V:c18 B:s4 B:s4 S B B V:c17 B:s5 B:s5 S B:s6 B:s6 B:s6 B:s6 S B B:s7 V:c39 "
         "B:s7 B:s7 R B:s7 S B B:s8 B:s8 S B B:s9 B:s9 B:s9 S V:c51 B:s10 V:c56 B:s10 S B"),
        ("R S B B B:s1 B:s1 S B V:c5 B:s2 B:s2 B:s2 B:s2 V:c10 B:s2 S B B:s3 B:s3 V:c12 "
         "B:s3 B:s3 B:s3 B:s3 S B V:c10 B:s4 B:s4 B:s4 S B B V:c10 B:s5 B:s5 B:s5 R B:s5 "
         "V:c36 B:s5 B:s5 B:s5 B:s5 S B:s6 V:c44 B:s6 B:s6 B:s6 B:s6 S B V:c39 B:s7 B:s7 "
         "B:s7 R B:s7 V:c57"),
        ("R S B B B:s1 B:s1 S B V:c8 B:s2 B:s2 S B B:s3 B:s3 V:c13 B:s3 S B:s4 B:s4 B:s4 "
         "B:s4 S B V:c11 B:s5 B:s5 S B:s6 B:s6 B:s6 V:c27 B:s6 B:s6 B:s6 V:c27 B:s6 B:s6 "
         "B:s6 R B:s6 S B B:s7 V:c38 B:s7 B:s7 S B B:s8 B:s8 V:c46 B:s8 B:s8 B:s8 V:c44 "
         "B:s8 B:s8 B:s8 R"),
    ],
    "fixed_custom": [
        ("R S B B:s1 V:c4 B:s1 B:s1 S V:c6 B:s1 B:s2 R V:c10 B:s2 B:s2 S B:s2 B:s3 R "
         "V:c17 B:s2 S B:s2 B:s2 S B:s2 R B:s4 B:s4 S B:s4 R B:s4 S V:c33 B:s5 B:s6 B:s2 "
         "R S B:s2 B:s3 B:s7 S B:s7 R B:s3 S B:s4 R B:s5 B:s5 S B:s5 V:c54 V:c52 V:c54 "
         "B:s8 B:s8 B:s8"),
        ("R S B B:s1 B:s1 S V:c5 B:s2 V:c4 B:s2 V:c5 B:s2 S B V:c10 B:s3 R B:s3 V:c14 "
         "B:s3 B:s3 S V:c12 B:s4 B:s4 R B:s4 S B:s4 B R B:s5 S B:s5 B:s5 S R B:s6 B:s6 S "
         "B:s6 R B:s7 B:s6 S B:s7 R B:s8 B:s8 V:c49 S B:s8 B:s9 V:c53 V:c52 B:s7 R V:c56 "
         "V:c52 B:s7"),
        ("R S B B B B:s1 S V:c5 B:s1 V:c6 B:s1 S V:c5 B:s2 V:c11 B:s2 R B:s2 B:s2 S V:c18 "
         "B:s3 V:c19 B:s3 B:s3 R B:s3 S B:s3 B R B:s4 S B:s5 B:s5 R S B:s4 B:s6 V:c39 "
         "B:s6 S B:s6 R B:s6 B:s6 S B:s6 R B:s5 S B:s7 B:s7 R B:s5 S B:s6 B:s7 S B"),
        ("R S B B B:s1 B:s1 S V:c5 B V:c6 V:c5 B:s2 B:s2 V:c5 R B:s2 S B:s3 V:c12 B:s3 "
         "B:s3 S B:s3 R B:s3 S B B R B:s4 S B:s4 B:s4 R B:s5 S B:s5 B:s5 R S B:s5 B:s5 "
         "B:s5 S B:s6 R B:s7 S B:s7 R B:s8 B:s9 S B:s4 B:s5 R S B:s5 B:s6 R"),
        ("R S B B B:s1 B:s1 S V:c5 B:s2 B:s2 S R B:s3 V:c13 B:s3 S V:c13 B B:s4 B:s4 R "
         "B:s4 S B R B:s5 B:s5 S B:s6 B:s6 R B:s6 S B:s6 B:s6 R S B:s7 B:s6 R V:c38 B:s6 "
         "B:s6 S B:s6 B:s6 S B:s8 V:c46 V:c48 B:s9 V:c48 B:s9 R B:s9 S B:s9 B:s9 R V:c58"),
    ],
    "adaptive": [
        ("R S B B:s1 V:c4 B:s1 B:s1 B:s1 S B V:c6 B:s2 B:s2 S B V:c12 B:s3 B:s3 S B:s4 R "
         "B:s4 S R B:s5 B:s5 S B:s5 S R S B:s5 R S B:s5 S R B:s5 S B:s5 S R V:c40 B:s5 "
         "B:s5 V:c40 B:s6 B:s7 B:s8 B:s9 B:s10 V:c50 B:s10 B:s5 V:c54 B:s6 V:c54 B:s7 "
         "B:s7 B:s7"),
        ("R S B B:s1 B:s1 S B:s2 V:c5 B:s2 B:s2 B:s2 S B B V:c10 B:s3 B:s3 B:s3 B:s3 S R "
         "V:c14 B:s4 S B:s4 R S B:s4 B:s5 V:c11 S R B:s6 S S B:s7 V:c33 R S B:s7 B:s7 "
         "B:s7 B:s8 V:c42 B:s9 V:c40 B:s9 V:c45 B:s9 V:c49 B:s9 B:s9 V:c51 B:s10 B:s4 "
         "B:s5 B:s5 B:s6 B:s7 B:s7"),
        ("R S B B B B:s1 B:s1 S V:c5 B V:c6 B:s2 B:s2 S R B:s3 S B:s3 B:s2 V:c18 S V:c19 "
         "B:s4 R B:s3 S S B:s4 R B:s5 S B:s5 S R B:s6 V:c19 S B:s7 S B:s8 R B:s9 S R B:s6 "
         "S B:s6 R S B:s7 B:s10 S R B:s11 B:s11 S B:s7 S B:s8 R"),
        ("R S B B B:s1 B:s1 S V:c5 B B:s2 V:c6 B:s2 S B:s2 B:s3 B:s2 B:s3 S V:c14 V:c12 "
         "B:s4 R B:s4 B:s4 S B R S B:s5 S B:s5 R S R B:s6 S S B:s6 R B:s6 S S R B:s7 S "
         "V:c44 B:s8 B:s8 B:s8 B:s9 B:s9 B:s10 B:s5 B:s5 V:c53 B:s6 B:s7 B:s7 B:s8 V:c57"),
        ("R S B B B:s1 B:s1 S V:c5 B:s2 B:s2 S B B:s3 V:c13 B:s3 S V:c13 B B:s4 R B:s4 "
         "B:s4 S R B:s5 S B:s5 B:s6 S R B:s6 S R S B:s6 S R B:s6 B:s7 S V:c38 S R B:s7 S "
         "B:s7 R V:c44 V:c46 V:c44 B:s8 V:c44 B:s8 B:s8 B:s9 B:s9 B:s10 B:s10 B:s10 B:s10"),
    ],
    "adaptive_rated": [
        ("R S B B:s1 V:c4 B:s1 B:s1 B:s1 S V:c6 B:s2 V:c8 B:s2 R B:s2 B:s2 R B:s2 S R "
         "B:s3 S B:s3 R B:s3 R S B:s3 R B:s3 S R B:s3 S V:c33 B:s4 R B:s5 S R B:s5 B:s6 R "
         "S B:s6 B:s4 S B:s4 B:s5 R B:s6 S B:s6 R B:s7 R B:s7 S R B:s7"),
        ("R S B B:s1 B:s1 S V:c5 B:s2 B:s2 V:c4 B:s2 S B R B:s3 R V:c5 B:s3 B:s3 S R B:s4 "
         "V:c15 R B:s4 R B:s4 S B:s4 R B:s5 S B:s5 R V:c33 B:s6 S B:s6 R B:s6 S V:c40 "
         "B:s6 B:s7 B:s4 B:s4 B:s4 V:c45 B:s4 V:c49 B:s4 B:s4 V:c51 V:c52 B:s5 B:s6 B:s6 "
         "V:c56 V:c55 B:s7"),
        ("R S B B B B:s1 B:s1 S V:c5 V:c6 B B:s2 R V:c11 B:s2 B:s2 V:c15 B:s2 S B:s3 R "
         "V:c18 B:s3 B:s3 V:c18 R B:s3 B:s3 S R R B:s4 S R B:s5 V:c32 S R B:s6 B:s6 B:s4 "
         "V:c39 B:s4 B:s4 V:c39 B:s5 V:c39 B:s5 S B:s6 R S R B:s7 R S B:s7 B:s8 R S"),
        ("R S B B B:s1 B:s1 S V:c5 B V:c6 V:c5 B:s2 B:s2 R B:s2 S B V:c12 B:s3 B:s3 V:c12 "
         "R B:s3 B:s3 R B:s3 R S B:s3 R S B:s3 R S B:s4 R S B:s4 R B:s4 S R B:s5 S B:s6 R "
         "B:s7 B:s7 S R B:s7 B:s8 B:s3 R V:c53 B:s3 B:s4 B:s4 B:s5 V:c57"),
        ("R S B B B:s1 B:s1 S V:c5 B:s2 B:s2 S B R B:s3 R B:s3 R B:s3 V:c16 B:s3 S B:s3 R "
         "V:c22 R B:s4 S B:s4 R S B:s5 R S B:s5 R B:s5 S B:s6 R B:s7 V:c38 B:s7 B:s7 S "
         "B:s7 R B:s7 S B:s8 R B:s4 R B:s4 S B:s4 R S B:s9 R V:c58"),
    ],
}
BOUND_REACHED: dict[str, list[tuple[int, int]]] = {
    "fixed": [],
    "fixed_custom": [],
    "adaptive": [(4, 44), (4, 51)],
    "adaptive_rated": [],
}
#: The swarm's choices on the stalled board of
#: ``test_the_bound_builds_where_the_swarms_shares_would_not``, up to its first build.
SWARM_STALLED = "S S S R S S R S R S R S S R S R S B"
