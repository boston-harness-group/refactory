"""The build-mode bandit (``refactory_packages/team/bandit.py``), ported from
refactory-swarm ``src/swarm/island.py``.

What is open (a fresh build needs a strategy, a refinement a non-seed elite, a crossover
two lineages), the epsilon-greedy choice on windowed means, each mode's parents and
rewards, and the order of the draws are the swarm's; the choice is a function of the
run's seed and the task, and the windows are the only state, so a resume chooses again
what it chose. Builds in flight weigh a refinement's elite down. A fixed-seed trace pins
the whole rule. Each test fails when the behaviour it names is reverted.
"""

from __future__ import annotations

import random
from typing import Any

import pytest

from refactory_packages.team import bandit
from refactory_packages.team.bandit import EPSILON, WINDOW, Bandit, ModeStat, Pick, reward

SEED = "seed"
LINEAGE = {"seed": "seed", "a": "a", "b": "b", "c": "c", "a2": "a"}


class Draws:
    """A generator that answers from a script and logs every draw, in order."""

    def __init__(self, randoms: list[float] = (), picks: list[int] = ()) -> None:  # type: ignore[assignment]
        self.randoms, self.picks = list(randoms), list(picks)
        self.log: list[Any] = []

    def random(self) -> float:
        self.log.append("random")
        return self.randoms.pop(0)

    def choice(self, seq: list[str]) -> str:
        self.log.append(("choice", list(seq)))
        return seq[self.picks.pop(0)]

    def choices(self, population: list[str], weights: list[float]) -> list[str]:
        self.log.append(("choices", list(population), [round(w, 6) for w in weights]))
        return [population[self.picks.pop(0)]]


def _choose(b: Bandit, draw: Any, elites: list[str], strategy: str | None = "s1") -> Pick:
    return b.choose(draw, elites=elites, seed=SEED, lineage=LINEAGE.__getitem__,
                    strategy=strategy)


def test_with_nothing_open_a_build_refines_the_best_elite_without_a_draw():
    draw = Draws()
    assert _choose(Bandit(), draw, [SEED], strategy=None) == Pick("refine", (SEED,))
    assert draw.log == []


def test_only_a_strategy_open_builds_fresh_from_the_seed_following_it():
    draw = Draws(randoms=[0.9, 0.5])
    assert _choose(Bandit(), draw, [SEED]) == Pick("fresh", (SEED,), "s1")
    assert draw.log == ["random", "random"], "the epsilon draw, then one tie-break per mode"


def test_what_is_open_follows_the_strategy_the_elites_and_their_lineages():
    def opened(elites: list[str], strategy: str | None) -> list[str]:
        draw = Draws(randoms=[0.0] * 3, picks=[0] * 3)
        _choose(Bandit(), draw, elites, strategy)
        return draw.log[1][1]

    assert opened([SEED], "s1") == ["fresh"]
    assert opened(["a", SEED], None) == ["refine"]
    assert opened(["a", SEED], "s1") == ["fresh", "refine"]
    assert opened(["a", "b", SEED], None) == ["refine", "crossover"]
    assert opened(["a", "a2"], "s1") == ["fresh", "refine"], "one lineage: no crossover"
    assert opened(["a", "b", "c"], "s1") == ["fresh", "refine", "crossover"]


def test_epsilon_chooses_uniformly_otherwise_the_best_windowed_mean_wins():
    b = Bandit()
    for _ in range(3):
        b.record("crossover", 1.0)
    b.record("refine", 0.0)
    draw = Draws(randoms=[EPSILON, 0.5, 0.5, 0.5, 0.9], picks=[1, 0])
    assert _choose(b, draw, ["a", "b", SEED]) == Pick("crossover", ("b", "a"))
    assert draw.log[:4] == ["random"] * 4, "no uniform choice at exactly epsilon"
    draw = Draws(randoms=[EPSILON - 0.01, 0.0], picks=[1, 0])
    assert _choose(b, draw, ["a", "b", SEED], strategy=None).mode == "crossover"
    assert draw.log[:2] == ["random", ("choice", ["refine", "crossover"])]
    # Equal means: the tie-break draws decide.
    draw = Draws(randoms=[0.9, 0.2, 0.7, 0.4], picks=[0])
    assert _choose(Bandit(), draw, ["a", "b", SEED]).mode == "refine"


@pytest.mark.parametrize("elites, weights", [
    (["a", SEED], [0.6]), (["a", "b", SEED], [0.6, 0.4]), (["a", "b", "c"], [0.6, 0.2, 0.2])])
def test_a_refinement_takes_a_non_seed_elite_the_best_weighted_most(elites, weights):
    # The uniform choice takes "refine" (second open, after "fresh"), then the last elite.
    draw = Draws(randoms=[0.0], picks=[1, len(weights) - 1])
    pick = _choose(Bandit(), draw, elites)
    non_seed = [e for e in elites if e != SEED]
    assert pick == Pick("refine", (non_seed[-1],))
    assert draw.log[-1] == ("choices", non_seed, weights)


def test_a_refinement_weighs_an_elite_down_by_the_builds_in_flight_from_it():
    """``Island._build_task``: each weight divided by one plus the builds in flight whose
    first parent is that elite, so concurrent agents spread over the elites."""
    draw = Draws(randoms=[0.0], picks=[1, 0])
    pick = Bandit().choose(draw, elites=["a", "b", "c"], seed=SEED, lineage=LINEAGE.__getitem__,
                           strategy="s1", busy={"a": 2, "c": 1, "seed": 4})
    assert pick == Pick("refine", ("a",))
    assert draw.log[-1] == ("choices", ["a", "b", "c"], [0.2, 0.2, 0.1])
    plain = Draws(randoms=[0.0], picks=[1, 0])
    Bandit().choose(plain, elites=["a", "b", "c"], seed=SEED, lineage=LINEAGE.__getitem__,
                    strategy="s1", busy={})
    assert plain.log[-1] == ("choices", ["a", "b", "c"], [0.6, 0.2, 0.2])


def test_a_crossover_takes_the_best_or_a_drawn_elite_then_a_partner_of_another_lineage():
    best = Draws(randoms=[0.0, 0.59], picks=[2, 1])
    assert _choose(Bandit(), best, ["a", "b", "c"]) == Pick("crossover", ("a", "c"))
    assert best.log[2:] == ["random", ("choice", ["b", "c"])]
    drawn = Draws(randoms=[0.0, 0.6], picks=[2, 1, 0])
    assert _choose(Bandit(), drawn, ["a", "b", "c"]) == Pick("crossover", ("b", "a"))
    assert drawn.log[2:] == ["random", ("choice", ["a", "b", "c"]), ("choice", ["a", "c"])]


def test_a_mode_counts_only_its_last_outcomes_and_its_mean_is_smoothed():
    stat = ModeStat()
    assert stat.mean() == 0.5
    for r in [1.0] * WINDOW + [0.0, 0.0]:
        stat.add(r)
    assert (stat.n, stat.reward) == (WINDOW, WINDOW - 2.0)
    assert stat.mean() == (WINDOW - 2 + 1) / (WINDOW + 2)
    cumulative = ModeStat(window=0)
    for _ in range(20):
        cumulative.add(1.0)
    assert cumulative.n == 20


def test_the_reward_is_the_swarms_and_a_fresh_build_has_no_parent_to_beat():
    assert reward(0.6, best=0.5, parent=0.1) == 1.0
    assert reward(0.4, best=0.5, parent=0.3) == 0.5
    assert reward(0.3, best=0.5, parent=0.3) == 0.0
    assert reward(0.5 + 1e-13, best=0.5, parent=0.5) == 0.0, "within the margin"
    assert reward(0.4, best=0.5, parent=None) == 0.0


def test_a_choice_is_a_function_of_the_run_seed_and_the_task():
    def pick(seed: int, task: int, b: Bandit) -> Pick:
        return _choose(b, bandit.rng(seed, task), ["a", "b", SEED])

    fed = Bandit()
    fed.record("refine", 1.0)
    assert pick(1, 7, Bandit()) == pick(1, 7, Bandit())
    assert pick(1, 7, fed) == pick(1, 7, Bandit.from_state_dict(fed.state_dict()))
    picks = {(s, t): pick(s, t, Bandit()) for s in range(3) for t in range(1, 30)}
    assert len({p.mode for p in picks.values()}) == 3, "every mode is drawn somewhere"


def test_the_state_round_trips_and_anything_malformed_is_refused():
    b = Bandit()
    for mode, r in [("fresh", 1.0), ("refine", 0.5), ("refine", 0.0), ("crossover", 0.0)]:
        b.record(mode, r)
    state = b.state_dict()
    assert state == {"fresh": [1.0], "refine": [0.5, 0.0], "crossover": [0.0]}
    assert Bandit.from_state_dict(state).state_dict() == state
    assert b.snapshot() == {"fresh": [1, 1.0], "refine": [2, 0.5], "crossover": [1, 0.0]}
    for bad in ({"fresh": []}, {**state, "new": []}, {**state, "fresh": [0.3]},
                {**state, "fresh": [1.0] * (WINDOW + 1)}, {**state, "fresh": [True]}, []):
        with pytest.raises(ValueError, match="bandit: its state is each of fresh, refine, "
                                             "crossover"):
            Bandit.from_state_dict(bad)


def test_a_fixed_seed_trace_is_unchanged():
    """A board grown by the bandit's own builds (each child scored by a seeded
    generator; a fresh child starts a lineage, any other continues its first parent's),
    with an open strategy every third build: the modes and parents it chooses, pinned.
    The same rule as refactory-swarm's ``Island._build_task`` and ``record_build``."""
    b = Bandit()
    scores = {SEED: 0.1}
    lineage = {SEED: SEED}
    scorer = random.Random("scores")
    trace = []
    for task in range(1, 16):
        elites: list[str] = []
        for cid in sorted(scores, key=lambda c: -scores[c]):
            if lineage[cid] not in {lineage[e] for e in elites} and len(elites) < 3:
                elites.append(cid)
        pick = b.choose(bandit.rng(1, task), elites=elites, seed=SEED,
                        lineage=lineage.__getitem__,
                        strategy="s1" if task % 3 else None)
        child, score = f"c{task}", round(scorer.random(), 3)
        best = max(scores.values())
        b.record(pick.mode, reward(score, best=best, parent=None if pick.mode == "fresh"
                                   else scores[pick.parents[0]]))
        scores[child] = score
        lineage[child] = child if pick.mode == "fresh" else lineage[pick.parents[0]]
        trace.append((pick.mode, *pick.parents))
    assert trace == EXPECTED_TRACE


#: The trace refactory-swarm's ``Island._build_task`` and ``record_build`` make on the same
#: board, scores and draws (checked against its code when this port was made).
EXPECTED_TRACE: list[tuple[str, ...]] = [
    ("fresh", "seed"), ("refine", "c1"), ("refine", "c1"), ("fresh", "seed"),
    ("crossover", "c3", "c4"), ("refine", "c3"), ("fresh", "seed"), ("refine", "c4"),
    ("refine", "c7"), ("fresh", "seed"), ("refine", "c3"), ("crossover", "c3", "c7"),
    ("fresh", "seed"), ("refine", "c3"), ("refine", "c8")]
