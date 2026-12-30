"""How a build builds: the build-mode bandit -- a fresh line, a refinement or a crossover.

Ported from refactory-swarm ``src/swarm/island.py`` (``IslandConfig``, ``ModeStat``,
``Island._build_task`` and ``Island.record_build``), faithful in its rule, its constants
and the order of its draws, with builds in flight and no migrants (akashgit/refactory#6,
#7):

- **What is open.** ``fresh`` (the swarm's ``new``) when an open strategy is there to
  follow; ``refine`` when an elite is not the seed; ``crossover`` when the partners --
  those elites (the swarm adds its migrants; there are none yet) -- span two lineages or
  more. None open: a refinement of the best elite (the seed, at the start), with no draw.
- **The choice** is epsilon-greedy (``EPSILON``): with that chance uniformly among the
  open modes, otherwise the one with the best windowed mean reward (``ModeStat.mean``:
  ``(reward + 1) / (n + 2)`` over the last ``WINDOW`` outcomes), a tie broken by a draw.
- **The parents.** A fresh build starts from the seed and follows the strategy; a
  refinement takes a non-seed elite, the best with weight 0.6 and the rest sharing 0.4,
  each weight divided by one plus the builds in flight from that elite (``busy``: the
  first parent of each), so concurrent agents spread over the elites; a crossover takes
  the best non-seed elite with chance 0.6 (else one drawn), then a partner of another
  lineage. The board records both of a crossover's parents.
- **The reward** (``reward``): 1 when the child's score beats the best before the build,
  0.5 when a refinement's or a crossover's child beats its first parent's, else 0 (a
  fresh build has no parent to beat: the swarm's ``new`` task names none, though the
  board records the seed it started from); a build that made no child gets 0. Every
  build's outcome goes into its mode's window.

The elites and every score here are the selection side's -- the board's elites by val
mean (``ValidationGate.cache``), one per lineage -- and nothing here is shown to a model:
a build is told its mode and its parents by id, and shown their train evidence only.

**Deterministic and resumable.** A choice draws from ``rng(seed, task)``, a generator made
from the run's seed and the task's number, never carried (as ``ParentSelector.rng`` is
made from the run's seed and step), so the windows (``state_dict``) are the bandit's only
state, and a resumed run, whose task counter and windows come back from the journal,
makes the same choice for the same task.

This module has one job: the build mode and its parents. It reads no board and no run:
the caller passes the elites, the seed, each elite's lineage and the open strategy.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

#: The build modes, as the board names them (the swarm's ``new`` is ``fresh``).
MODES = ("fresh", "refine", "crossover")
#: The swarm's ``IslandConfig``: the chance of a uniform choice, and the outcomes per mode
#: that count (only the latest: early fresh builds raise the best almost for free, and a
#: cumulative mean then locked the swarm into them).
EPSILON = 0.25
WINDOW = 6
#: A refinement's weight on the best non-seed elite (the rest share what is left), and a
#: crossover's chance of taking it as the first parent.
BEST_WEIGHT = 0.6
#: The margin a score must beat another by to count as beating it.
MARGIN = 1e-12


@dataclass
class ModeStat:
    """One mode's last ``window`` rewards (``window`` 0: all of them)."""

    window: int = WINDOW
    history: deque = field(default_factory=deque)

    @property
    def n(self) -> int:
        return len(self.history)

    @property
    def reward(self) -> float:
        return float(sum(self.history))

    def add(self, r: float) -> None:
        self.history.append(r)
        while self.window and len(self.history) > self.window:
            self.history.popleft()

    def mean(self) -> float:
        return (self.reward + 1.0) / (self.n + 2.0)


@dataclass(frozen=True)
class Pick:
    """A build's mode, its parents (candidate ids, the first the one it edits) and the
    strategy it follows (a fresh build's only)."""

    mode: str
    parents: tuple[str, ...]
    strategy: str | None = None


def rng(seed: int, task: int) -> random.Random:
    """The generator task ``task``'s choice draws from: a function of the run's seed and
    the task, so a resumed run draws again what it drew before."""
    return random.Random(f"team-bandit:{seed}:{task}")


def reward(score: float, *, best: float, parent: float | None) -> float:
    """A child's reward (``Island.record_build``): 1 when ``score`` beats the ``best``
    before its build, 0.5 when it beats its first ``parent``'s score, else 0. A fresh
    build has no parent to beat here (``None``): the swarm's ``new`` task names none."""
    if score > best + MARGIN:
        return 1.0
    if parent is not None and score > parent + MARGIN:
        return 0.5
    return 0.0


class Bandit:
    """The build-mode bandit (see the module docstring)."""

    def __init__(self) -> None:
        self.stats = {mode: ModeStat() for mode in MODES}

    def choose(self, draw: random.Random, *, elites: Sequence[str], seed: str,
               lineage: Callable[[str], str], strategy: str | None,
               busy: Mapping[str, int] | None = None) -> Pick:
        """The next build (``Island._build_task``): ``elites`` are candidate ids, best
        first, one per lineage, chosen on the selection side; ``seed`` the seed's id;
        ``lineage`` names an elite's lineage; ``strategy`` the open strategy a fresh build
        would follow, or ``None`` when none is open; ``busy`` counts the builds in flight
        by their first parent."""
        busy = busy or {}
        non_seed = [e for e in elites if e != seed]
        available: list[str] = []
        if strategy is not None:
            available.append("fresh")
        if non_seed:
            available.append("refine")
        partners = list(non_seed)
        if len(non_seed) >= 1 and len({lineage(c) for c in partners}) >= 2:
            available.append("crossover")
        if not available:
            # Nothing built yet and no strategy: refine the seed.
            return Pick("refine", (elites[0] if elites else seed,))
        if draw.random() < EPSILON:
            mode = draw.choice(available)
        else:
            mode = max(available, key=lambda m: (self.stats[m].mean(), draw.random()))
        if mode == "fresh":
            return Pick("fresh", (seed,), strategy)
        if mode == "refine":
            weights = [(BEST_WEIGHT if i == 0 else (1 - BEST_WEIGHT) / max(1, len(non_seed) - 1))
                       / (1 + busy.get(elite, 0)) for i, elite in enumerate(non_seed)]
            return Pick("refine", (draw.choices(non_seed, weights=weights)[0],))
        first = non_seed[0] if draw.random() < BEST_WEIGHT else draw.choice(non_seed)
        others = [c for c in partners if lineage(c) != lineage(first)]
        return Pick("crossover", (first, draw.choice(others)))

    def record(self, mode: str, outcome: float) -> None:
        """A build of ``mode`` made, with its reward (0 for one that made no child)."""
        self.stats[mode].add(float(outcome))

    def snapshot(self) -> dict[str, list[float]]:
        """Each mode's outcomes in its window and their sum (for a report)."""
        return {mode: [stat.n, round(stat.reward, 2)] for mode, stat in self.stats.items()}

    def state_dict(self) -> dict[str, list[float]]:
        return {mode: list(stat.history) for mode, stat in self.stats.items()}

    @classmethod
    def from_state_dict(cls, data: Any) -> "Bandit":
        """The bandit ``state_dict`` wrote: each mode's rewards, at most ``WINDOW`` of
        them, each 0, 0.5 or 1; anything else is refused (``ValueError``), never repaired."""
        if not isinstance(data, dict) or set(data) != set(MODES) or any(
                not isinstance(rewards, list) or len(rewards) > WINDOW
                or any(r not in (0, 0.5, 1) or isinstance(r, bool) for r in rewards)
                for rewards in data.values()):
            raise ValueError(f"bandit: its state is each of {', '.join(MODES)} with at most "
                             f"{WINDOW} rewards of 0, 0.5 or 1, not {data!r}")
        bandit = cls()
        for mode, rewards in data.items():
            for r in rewards:
                bandit.record(mode, r)
        return bandit
