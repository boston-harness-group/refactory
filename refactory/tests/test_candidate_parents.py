"""A candidate made from several parents (a crossover, a merge) names the ones besides
``parent`` in ``Candidate.parents`` (``Proposal.parents``): the attempt path, the journal,
a resume, the loop-as-a-graph's pending file and ``describe`` carry them, and ``Run.keep``
refuses one the search does not hold or one named twice. A single-parent candidate
writes them nowhere, so a single-parent run's records are as before.

Each test fails when the behaviour it names is reverted.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh.optim import Candidate, Proposal
from refactory_dsh.outerloop import OuterLoop, OuterLoopError, Run

from test_skillopt import SkillProbe, _patch_mode
from test_val_gate import LevelProbe, ProcessDied, _loop, _set_skill


def _cross(run: Run, first: Candidate, second: Candidate, text: str) -> Candidate:
    """A child of ``first`` (its ``parent``, the one the edit applies to) and ``second``."""
    outcome = run.attempt(Proposal(edit={"op": "set_knob", "name": "skill", "value": text},
                                   parent=first.id, parents=(second.id,)), first)
    assert isinstance(outcome, Candidate), outcome
    return outcome


def _journaled(root: Path, event: str) -> list[dict[str, Any]]:
    return [record for line in (root / "journal.jsonl").read_text().splitlines()
            if (record := json.loads(line)).get("event") == event]


class CrossThenDie(OuterLoop):
    """Keep two children of the seed and a crossover of them, then die; resumed, look the
    crossover up by id."""

    name = "cross_then_die"
    required_ops = ("set_knob",)

    def configure(self, **options: Any) -> None:
        self.ids: list[str] = []
        self.found: Candidate | None = None

    def strategy(self, run: Run) -> None:
        if self.ids:
            self.found = run.candidate(self.ids[-1])
            run.stop("done")
            return
        seed = run.seed()
        first = run.keep(_set_skill(run, seed, "first"))
        second = run.keep(_set_skill(run, seed, "second"))
        child = run.keep(_cross(run, first, second, "first and second"))
        self.ids = [first.id, second.id, child.id]
        run.save_strategy_state()
        raise ProcessDied()

    def strategy_state_dict(self) -> dict[str, Any]:
        return {"ids": self.ids}

    def load_strategy_state(self, state: dict[str, Any]) -> None:
        self.ids = list(state.get("ids") or [])


def test_a_two_parent_candidate_is_journaled_and_held_again_after_a_resume(tmp_path):
    with _patch_mode(SkillProbe):
        loop = _loop(tmp_path, CrossThenDie())
        with pytest.raises(ProcessDied):
            loop.run()
        first, second, child = loop._custom_strategy.ids
        held = next(c for c in loop.population if c.id == child)
        assert (held.parent, held.parents) == (first, (second,)), "the attempt path carries them"
        records = {r["id"]: r for r in _journaled(loop.root, "candidate")}
        assert records[child]["parent"] == first and records[child]["parents"] == [second]
        assert "parents" not in records[first] and "parents" not in records[second]

        resumed = CrossThenDie()
        _loop(tmp_path, resumed, resume=True).run()
    found = resumed.found
    assert found is not None and (found.parent, found.parents) == (first, (second,))
    described = found.describe()
    assert described["parent"] == first and described["parents"] == [second]


def test_pending_candidates_keep_their_further_parents(tmp_path):
    """The loop-as-a-graph path writes a step's offspring and installs them in another
    process: a two-parent candidate comes back with both, a single-parent one without."""
    seed = Candidate.from_state({"graph": {"nodes": {}}, "knobs": {"skill": {"value": "s"}}})
    cross = Candidate.from_state({"graph": {"nodes": {}}, "knobs": {"skill": {"value": "x"}}},
                                 parent=seed.id, parents=("b" * 12,))
    single = Candidate.from_state({"graph": {"nodes": {}}, "knobs": {"skill": {"value": "y"}}},
                                  parent=seed.id)
    with _patch_mode(SkillProbe):
        loop = _loop(tmp_path)
        path = loop.write_pending([cross, single])
        again = loop.read_pending()
    assert [(c.id, c.parent, c.parents) for c in again] == [
        (cross.id, seed.id, ("b" * 12,)), (single.id, seed.id, ())]
    assert ["parents" in record for record in json.loads(path.read_text())] == [True, False]


class KeepsACross(OuterLoop):
    """Keep one child of the seed, then try to keep a crossover naming ``extra`` beside
    it; record the refusal."""

    name = "keeps_a_cross"
    required_ops = ("set_knob",)
    extra = ""

    def configure(self, **options: Any) -> None:
        self.refused = ""
        self.child = ""

    def strategy(self, run: Run) -> None:
        seed = run.seed()
        first = run.keep(_set_skill(run, seed, "first"))
        extra = {"first": first.id, "seed": seed.id}.get(self.extra, self.extra)
        outcome = run.attempt(Proposal(edit={"op": "set_knob", "name": "skill",
                                             "value": "crossed"},
                                       parent=first.id, parents=(extra,)), first)
        assert isinstance(outcome, Candidate), outcome
        self.child = outcome.id
        try:
            run.keep(outcome)
        except OuterLoopError as exc:
            self.refused = str(exc)
        run.stop("done")


@pytest.mark.parametrize("extra, said", [
    ("0123456789ab", "names parent 0123456789ab, which the search does not hold"),
    ("first", "twice"),
])
def test_keep_refuses_a_further_parent_the_search_does_not_hold_or_holds_twice(
        tmp_path, extra, said):
    """Before anything is kept: the candidate is not in the search or the journal."""
    strategy = KeepsACross()
    strategy.extra = extra
    with _patch_mode(SkillProbe):
        loop = _loop(tmp_path, strategy)
        loop.run()
    assert said in strategy.refused, strategy.refused
    assert strategy.child not in {c.id for c in loop.population}
    assert strategy.child not in {r["id"] for r in _journaled(loop.root, "candidate")}


def test_keep_holds_a_crossover_of_two_candidates_the_search_holds(tmp_path):
    strategy = KeepsACross()
    strategy.extra = "seed"
    with _patch_mode(SkillProbe):
        loop = _loop(tmp_path, strategy)
        loop.run()
    assert not strategy.refused
    kept = next(c for c in loop.population if c.id == strategy.child)
    assert kept.parents == (loop.population[0].id,)


class KeepsOneChild(OuterLoop):
    """Score the seed and one child of it, keep the child, and stop."""

    name = "keeps_one_child"
    required_ops = ("set_knob",)

    def strategy(self, run: Run) -> None:
        seed = run.evaluate(run.seed(), part="train")
        run.keep(run.evaluate(_set_skill(run, seed, "a child"), part="train"))
        run.stop("done")


#: What ``describe`` said of a single-parent candidate before ``parents`` existed.
DESCRIBED = ["id", "parent", "score", "raw_score", "edits", "structural", "exit_ok", "error",
             "duration_s", "measurements"]


@pytest.mark.parametrize("which", ["strategy", "default loop"])
def test_a_single_parent_run_writes_parents_nowhere(tmp_path, which):
    """Every record a single-parent run writes (journal, state, report, pending) is as
    before ``parents`` existed: the key is written only when a candidate has further
    parents, for a strategy's ``Run.keep`` and for the default loop alike."""
    if which == "strategy":
        with _patch_mode(SkillProbe):
            loop = _loop(tmp_path, KeepsOneChild())
            loop.run()
    else:
        with _patch_mode(LevelProbe):
            loop = _loop(tmp_path, optimizer="random", epochs=2, batch_size=2)
            loop.run()
            loop.write_pending([c for c in loop.population if c.parent])
    children = [c for c in loop.population if c.parent]
    assert children and all(c.parents == () for c in children), "setup: children were made"
    assert all(list(c.describe()) == DESCRIBED for c in children)
    written = [path for path in loop.root.rglob("*")
               if path.is_file() and path.suffix in (".json", ".jsonl", ".md")]
    assert {"journal.jsonl", "state.json", "report.json"} <= {path.name for path in written}
    for path in written:
        assert not re.search(r'"parents"\s*:', path.read_text()), path.name
