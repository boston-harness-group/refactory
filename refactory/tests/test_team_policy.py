"""The team's stage policies (``refactory_packages/team/policy.py``): the swarm's rules,
fixed shares and adaptive shares.

Rules: research once, keep two strategies open, review about one elite per three builds,
otherwise build, following the open strategy built fewest times. With tasks in flight
(``Busy``) a stage in flight is not taken again, a fresh build in flight counts as a build
of its strategy, and reviews count the builds done. Fixed and adaptive: research and a
strategy first, then the feasible stage furthest below its share; adaptive shares move
with stalls and invalid builds, the swarm's to the last bit. Every policy is bounded by
the tasks taken, never by what landed on the board, so even when every other stage fails
the team builds again within ``MOST_BETWEEN_BUILDS`` tasks. Each test fails when the
behaviour it names is reverted.
"""

from __future__ import annotations

import random
from collections import Counter
from typing import Callable

import pytest

from refactory_packages.team.board import Board
from refactory_packages.team.policy import (
    DEFAULT_SHARES, ELITE_K, INVALID_WINDOW, MIN_BUILD_SHARE, MIN_OPEN_STRATEGIES,
    MOST_BETWEEN_BUILDS, REVIEW_RATIO, STRATEGY_BUILDS, Busy, Shares, Task, by_shares,
    normalize, parse_shares, rules, shares_from_ratings,
)

SEED = "c0"


def _board(*, strategies: int = 0) -> Board:
    board = Board()
    board.add_candidate(SEED, author="seed", mode="seed")
    for index in range(strategies):
        board.add_strategy(title=f"S{index + 1}", approach="A.", author="strategist-1")
    return board


def _next(board: Board, elites: list[str] = (), busy: Busy = Busy(),  # type: ignore[assignment]
          **counts: int) -> Task:
    """The rules' next task, with ``counts`` as ``stage_tasks`` (``research=1`` by default)
    and ``since_<stage>`` ones as ``since_build``, and ``busy`` in flight."""
    stage_tasks = {"research": 1, **{k: v for k, v in counts.items() if not k.startswith("since_")}}
    since = {k[len("since_"):]: v for k, v in counts.items() if k.startswith("since_")}
    return rules(board, stage_tasks=stage_tasks, since_build=since, elites=list(elites),
                 busy=busy)


def test_research_is_the_first_task_and_is_not_tried_again():
    board = _board()
    assert rules(board, stage_tasks={}, since_build={}, elites=[]) == Task("research")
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


def test_a_strategy_built_twice_or_superseded_is_no_longer_open():
    board = _board(strategies=2)
    board.add_candidate("c1", author="builder-1", mode="refine", parents=[SEED], strategy="s1")
    assert _next(board, build=1) == Task("build", strategy="s2"), "the one built fewest times"
    board.add_candidate("c2", author="builder-1", mode="refine", parents=["c1"], strategy="s2")
    assert _next(board, build=2) == Task("build", strategy="s1"), "the earliest on a tie"
    board.add_candidate("c3", author="builder-1", mode="refine", parents=["c2"], strategy="s1")
    assert len(board.builds_of("s1")) == STRATEGY_BUILDS
    assert _next(board, build=3).stage == "strategize"
    board.add_strategy(title="S3", approach="A.", author="strategist-1", supersedes="s2")
    assert [s.id for s in board.open_strategies(STRATEGY_BUILDS)] == ["s3"]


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
    taken = []
    for n in range(tasks):
        elites = [e.id for e in board.elites(val, ELITE_K)]
        task = rules(board, stage_tasks=stage_tasks, since_build=since_build, elites=elites)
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
    assert rules(board, stage_tasks={"research": 1}, since_build={}, elites=[],
                 busy=Busy(stages={"research": 1})).stage != "research"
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


def test_a_fresh_build_in_flight_counts_as_a_build_of_its_strategy():
    board = _board(strategies=2)
    board.add_candidate("c1", author="builder-1", mode="fresh", strategy="s1")
    # s1 has one build done; one more in flight closes it, so the next follows s2.
    assert _next(board, build=1) == Task("build", strategy="s2")
    assert _next(board, build=2, busy=Busy(stages={"build": 1}, building={"s2": 1})) == (
        Task("build", strategy="s1")), "s2's build in flight makes it built as often as s1"
    busy = Busy(stages={"build": 2}, building={"s1": 1, "s2": 1})
    assert _next(board, build=3, busy=busy).stage == "strategize", (
        "s1 and s2 each have their last build in flight: none is open")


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
            busy: Busy = Busy(), **counts: int) -> Task:  # type: ignore[assignment]
    stage_tasks = {k: v for k, v in counts.items() if not k.startswith("since_")}
    since = {k[len("since_"):]: v for k, v in counts.items() if k.startswith("since_")}
    return by_shares(board, normalize(shares or DEFAULT_SHARES), stage_tasks=stage_tasks,
                     since_build=since, elites=list(elites), busy=busy)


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
