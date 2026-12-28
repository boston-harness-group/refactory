"""The SRF strategies, as outer loops.

SRF ships thirteen modes that do different things with the same input. What varies
between them is **control flow**, not policy: a switch inside an iteration, a fork
with no loop at all, a staged curriculum, an island model. That is why the seam is
an overridable outer loop and not a set of hooks on a fixed one.

Each class here is the same strategy operating at the outer level: it searches over
*mode states* rather than over solution programs, and is scored by the mode's own
`evaluate`. What ports is the control flow. What differs from the SRF original is
recorded in each docstring, because "the same algorithm" is a claim worth stating
precisely.

Counterpart names are provisional and deliberately recognisable.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from refactory_dsh.loop import Loop
from refactory_dsh.optim import Candidate, Proposal, pipeline_shape
from refactory_dsh.optim.policies import shape_label
from refactory_dsh.outerloop import OuterLoop, Run

# ── the archives a strategy keeps ──────────────────────────────────────────


class Archive:
    """A set of candidates a strategy keeps, and how it picks from them."""

    def add(self, candidate: Candidate) -> None:
        raise NotImplementedError

    def all(self) -> list[Candidate]:
        raise NotImplementedError

    def best(self) -> Candidate | None:
        kept = self.all()
        return max(kept, key=lambda c: (c.score or 0.0)) if kept else None


@dataclass
class FlatArchive(Archive):
    """Keeps everything. The default loop's behaviour."""

    members: list[Candidate] = field(default_factory=list)

    def add(self, candidate: Candidate) -> None:
        if not any(existing.id == candidate.id for existing in self.members):
            self.members.append(candidate)

    def all(self) -> list[Candidate]:
        return list(self.members)



@dataclass
class TreeArchive(Archive):
    """A tree. A node's parent is the node it was expanded from."""

    members: list[Candidate] = field(default_factory=list)
    parents: dict[str, str] = field(default_factory=dict)
    children: dict[str, list[str]] = field(default_factory=dict)

    def add(self, candidate: Candidate) -> None:
        if any(existing.id == candidate.id for existing in self.members):
            return
        self.members.append(candidate)
        if candidate.parent:
            self.parents[candidate.id] = candidate.parent
            self.children.setdefault(candidate.parent, []).append(candidate.id)

    def all(self) -> list[Candidate]:
        return list(self.members)

    def depth(self, candidate_id: str) -> int:
        seen: set[str] = set()
        depth = 0
        while candidate_id in self.parents and candidate_id not in seen:
            seen.add(candidate_id)
            candidate_id = self.parents[candidate_id]
            depth += 1
        return depth

    def deepest(self) -> int:
        return max((self.depth(c.id) for c in self.members), default=0)


# ── the strategies ─────────────────────────────────────────────────────────


def _bin(value: int, edges: tuple[int, ...]) -> int:
    """Which band a number falls in, for a feature axis."""
    return sum(1 for edge in edges if value > edge)


def _shape_key(candidate: Candidate) -> tuple[Any, ...]:
    shape = pipeline_shape(candidate.state)
    return (shape["agents"], shape["gate"], shape["parallel"], shape["code"])


def _shape_text(candidates: Sequence[Candidate]) -> str:
    seen: dict[tuple[Any, ...], str] = {}
    for candidate in candidates:
        shape = pipeline_shape(candidate.state)
        seen.setdefault(_shape_key(candidate), shape_label(shape).split(";")[0])
    return " | ".join(seen.values())


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _is_settings_only(candidate: Candidate) -> bool:
    own = candidate.own_edits()
    return bool(own) and all(edit.get("op") == "set_knob" for edit in own)


#: How many prompt/knob-level children in a row must fail to beat their parents,
#: with every candidate of one shape, before the evidence says to try structure.
#: An evidence threshold, not a schedule: nothing turns structure on by the clock.
SETTINGS_STALL = 3


def edit_kind_decision(population: Sequence[Candidate],
                       *, stall: int = SETTINGS_STALL,
                       scores: Mapping[str, float] | None = None) -> dict[str, Any]:
    """What kind of edit the evidence points to: ``pipeline`` or ``prompt_knob``.

    ``scores``, when given, are the scores to read instead of the train scores: the
    validation gate's, by candidate id (every candidate it judged, a rejected one
    included). Under the gate train scores come from different seeds and samples each
    round, so they say nothing about which change paid; val gains of children against
    their parents do. The val scores never reach the decision's text, which the
    proposer reads.

    Compares the top third of the scored candidates with the bottom third by
    pipeline shape (`optim.policies.pipeline_shape`) and score:

    - winners and losers have **different shapes** -> a pipeline-level change, the
      score follows structure;
    - **one shape everywhere**, and the last ``stall`` prompt/knob children all
      failed to beat their parents -> a pipeline-level change, settings have
      stopped paying and structure is untested;
    - otherwise -> a prompt/knob-level change: candidates of the same shape span
      the range, so settings explain the differences.

    Empty when fewer than two candidates are scored: no evidence, no decision.
    """
    if scores is None:
        def score(c: Candidate) -> float:
            return c.score or 0.0

        def has(c: Candidate) -> bool:
            return c.evaluated and c.score is not None
    else:
        def score(c: Candidate) -> float:
            return float(scores[c.id])

        def has(c: Candidate) -> bool:
            return c.evaluated and c.id in scores
    scored = sorted((c for c in population if has(c)), key=lambda c: (-score(c), c.id))
    if len(scored) < 2:
        return {}
    k = max(1, len(scored) // 3)
    top, bottom = scored[:k], scored[-k:]
    top_keys = {_shape_key(c) for c in top}
    bottom_keys = {_shape_key(c) for c in bottom}
    means = (f"top {k} mean {_mean([score(c) for c in top]):.4g}, "
             f"bottom {k} mean {_mean([score(c) for c in bottom]):.4g}"
             if scores is None else
             f"the top {k} and the bottom {k} by validation score, which is not shown")
    pipeline = {"edit_kind": "pipeline",
                "purpose": "this round: a pipeline-level change -- add, remove, rewire, "
                           "gate or parallelise steps, or (where the run allows code steps) "
                           "add a code step that checks or extracts something "
                           "deterministically -- rather than another prompt or setting "
                           "change"}
    settings = {"edit_kind": "prompt_knob",
                "purpose": "this round: a prompt/knob-level change -- patch or rewrite a "
                           "prompt, move a setting -- on the current pipeline"}
    if not top_keys & bottom_keys:
        return {**pipeline, "why": (
            f"the best candidates have shape [{_shape_text(top)}] and the worst have "
            f"[{_shape_text(bottom)}] ({means}): the score follows the pipeline's shape")}
    if len({_shape_key(c) for c in scored}) == 1:
        by_id = {c.id: c for c in population}
        recent = [c for c in population if has(c) and c.parent in by_id
                  and (scores is None or has(by_id[c.parent])) and _is_settings_only(c)][-stall:]
        stalled = len(recent) >= stall and all(
            score(c) <= score(by_id[c.parent]) for c in recent)
        if stalled:
            return {**pipeline, "why": (
                f"the last {len(recent)} prompt/knob edits did not beat their parents"
                + ("" if scores is None else " on validation") + ", and "
                f"every candidate so far has one shape [{_shape_text(scored)}], so the "
                "scores say nothing yet about a different structure")}
        return {**settings, "why": (
            f"every candidate so far has one shape [{_shape_text(scored)}] and prompt/knob "
            f"edits still move the score ({means})")}
    return {**settings, "why": (
        f"the best and the worst candidates share shape(s) [{_shape_text(top)}] "
        f"({means}): candidates of one shape span the range, so prompts and settings "
        "explain the differences")}


class BestOfN(Loop):
    """SRF `best_of_n`: `Fork(N samples) → Join → select_best`.

    Differs from the SRF original in that the N samples are N mode states rather
    than N solution programs, so the "fork" is sequential here and the DSH runtime
    is what would make it concurrent.
    """

    name = "best_of_n"
    width = 4
    #: One round of samples is the whole search: ending it is a normal end, so the run
    #: scores what it holds and, under ``val_gate``, runs the final evaluation.
    normal_ends = ("epochs", "samples_exhausted")

    def batch_size(self, run: Run) -> int:
        return int(self.width) if self.strategy_decision.get("samples") else super().batch_size(run)

    def _seed_population(self, seed: Candidate) -> None:
        """No swept starting population: the N samples are the search, and a swept
        candidate would never be evaluated (or, scored at the end, cost evaluations
        nobody asked for)."""

    def score_last_batch(self, run: Run | None = None) -> None:
        """Nothing is left to score: each sample is evaluated when it is made, and
        without ``val_gate`` the seed is not part of the search (SRF's best_of_n has no
        seed run)."""

    def strategy(self, run: Run) -> None:
        seed = run.seed()
        _gate_seed(self, run, seed)
        if getattr(self.optimizer, "uses_model", False):
            # A model proposer writes the N samples: one request, N proposals, all
            # against the seed. The knob sampler below is the random proposer's way.
            for candidate in _sample_from_optimizer(self, run, seed, self.width, (
                    f"{self.width} independent variants of the seed; each is evaluated "
                    "once and the best is kept, so make them different from each other")):
                run.keep(run.evaluate(candidate))
        else:
            for index in range(self.width):
                if run.budget_left() <= 0:
                    break
                edit = self._variant(index, seed)
                if edit is None:
                    continue
                outcome = run.attempt(Proposal(edit=edit, parent=seed.id), seed)
                if isinstance(outcome, list):
                    run.log(f"variant {index} refused: {outcome[0]}")
                    continue
                run.keep(run.evaluate(outcome))
        if self.config.val_gate:
            # The samples are one round of the gate: each judged on val against the
            # seed, the best kept as the incumbent (the winner) only on a strictly
            # higher val score, and every one may enter the pool.
            self._gate_population(run)
        run.stop("samples_exhausted")

    def _variant(self, index: int, seed: Candidate) -> dict[str, Any] | None:
        from refactory_dsh.nn import Knob, edits

        entries = seed.state.get("knobs") or {}
        movable = [
            name
            for name, entry in entries.items()
            if not entry["spec"].get("frozen", False)
        ]
        if not movable:
            return None
        preset = self.config.edit_preset
        # Every other variant is a structural one -- a core operator with its default texts
        # (`core_ops.sample`) -- where the run's edit preset permits one and the graph has a
        # model step for its new steps. Its own random stream, so the knob variants draw what
        # they always did, and the knob variants are counted on their own, so they still go
        # through every movable knob in turn.
        structural = bool(set(edits.enabled(preset)) & set(edits.CORE_OPS)) and any(
            node.get("kind") == "agent" for node in seed.state["graph"]["nodes"].values())
        if structural and index % 2 == 1:
            shape = random.Random(f"best_of_n:{self.config.seed}:{index}:operator")
            for _ in range(20):
                edit = edits.random_edit(seed.state, preset=preset, rng=shape, operators=True)
                if edit is not None and edit.get("op") in edits.CORE_OPS:
                    return edit
        rng = random.Random(f"best_of_n:{self.config.seed}:{index}")
        name = movable[(index // 2 if structural else index) % len(movable)]
        knob = Knob.from_spec(entries[name]["spec"])
        value = knob.sample(rng, entries[name]["value"])
        if value is None:
            return None
        return {"op": "set_knob", "name": name, "value": value}

    def update(self, run: Run, candidate: Candidate) -> None:
        """No archive: best-of-N is a single round, so keeping is enough."""


def _gate_seed(loop: Loop, run: Run, seed: Candidate) -> None:
    """Under ``val_gate``, before a strategy that never runs an epoch samples from the
    seed: score the seed on train and start the gate with it, so the samples are judged
    against the seed's val score and the seed is the incumbent until one beats it."""
    if not loop.config.val_gate or seed.evaluated or run.budget_left() <= 0:
        return
    run.evaluate(seed)
    loop._gate_population(run)


def _fittest(loop: Loop, candidates: Sequence[Candidate]) -> Candidate:
    """The best of ``candidates`` by what the run selects on: the validation gate's
    score under ``val_gate`` (a tie by the higher train score, then faster, then
    cheaper, then the earlier), else the train score."""
    from refactory_dsh.loop.config import _candidate_rank_key
    val = loop._val_scores()
    order = {c.id: index for index, c in enumerate(loop.population)}
    records = getattr(loop, "_train_item_records", {})
    if val:
        return min(candidates, key=lambda c: _candidate_rank_key(
            c, order.get(c.id, len(order)), records.get(c.id),
            val_score=val.get(c.id, 0.0)))
    return min(candidates, key=lambda c: _candidate_rank_key(
        c, order.get(c.id, len(order)), records.get(c.id)))


def _sample_from_optimizer(loop: Loop, run: Run, seed: Candidate, width: int,
                           purpose: str) -> list[Candidate]:
    """``width`` candidates the loop's optimizer writes against ``seed``, refused ones
    asked again with their reasons (``Loop.install``); the decision says what for."""
    loop.strategy_decision = {"parent": seed.id, "samples": width, "purpose": purpose}
    loop._editing_parent = seed.id
    budget = max(0, min(width, run.budget_left()))
    if not budget:
        return []
    proposals = loop.propose(run, [seed], budget)
    return loop.install(run, proposals, [seed])[:budget]



class Reflective(Loop):
    """SRF `gepa`: reflective evolution, with a merge branch.

    `merge_decision` is a switch, not a rewind: both outcomes continue the same
    iteration down different pipelines. That is the shape a policy hook cannot
    express, and it is why this is an outer loop.
    """

    name = "reflective"
    requires_model = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.merges = 0
        self.mutations = 0

    def strategy(self, run: Run) -> None:
        while True:
            reason = self.should_stop(run)
            if reason:
                run.stop(reason)
                return
            if not self.epoch_step(run):
                run.stop("epochs")

    def _merge_now(self, run: Run) -> bool:
        """Merge once there are enough parents to have something to combine: under
        ``val_gate`` the parents the gate hands over (the pool; under ``single`` only the
        incumbent and what a person kept, so a single line does not merge)."""
        parents = self._gated_parents() if self.config.val_gate else self.select_parents(3)
        return len(parents) >= 3 and (self.merges + self.mutations) % 3 == 2

    def _pre_propose(self, run: Run) -> None:
        """Decide the branch after evidence is available: ``forward`` and
        ``_gate_population`` have run, so ``_edit_kind`` reads the latest val
        scores and ``_merge_now`` reads the latest gated parents."""
        branch = "merge" if self._merge_now(run) else "mutate"
        if branch == "merge":
            self.merges += 1
            self.strategy_decision = {
                "branch": "merge",
                "purpose": "combine two good parents: one parent's pipeline with the "
                           "other's settings"}
        else:
            self.mutations += 1
            self.strategy_decision = {"branch": "mutate", **self._edit_kind()}
        run.log(f"branch={branch}"
                + (f" edit_kind={self.strategy_decision['edit_kind']}"
                   if self.strategy_decision.get("edit_kind") else ""))

    def _edit_kind(self) -> dict[str, Any]:
        """Reflection on the evidence: what kind of edit the scores point to. Under the
        gate on val: which kind of change raised a child's val score over its parent's
        (the gate's cache holds every judged candidate's, a rejected one included)."""
        return edit_kind_decision(
            self.population, scores=self._val_scores() if self.config.val_gate else None)

    def propose(
        self, run: Run, parents: Sequence[Candidate], n: int
    ) -> list[Proposal]:
        """On a merge, take a candidate whose knobs come from two parents.

        This is what GEPA's merge branch means, and it is the difference between a
        merge and a mutation: a mutation moves one parent's values, a merge takes
        one parent's structure and another's settings. Without this the branch is
        indistinguishable from the mutation it was chosen over.
        """
        if self.strategy_decision.get("branch") != "merge" or len(parents) < 2:
            return super().propose(run, parents, n)
        # The two best parents: by val under the gate (from the pool), else by train.
        # ``parents`` is in the order the loop holds them, so its first two are not
        # necessarily the best.
        from refactory_dsh.loop.config import _candidate_rank_key
        val = self._val_scores()
        order = {c.id: index for index, c in enumerate(self.population)}
        records = getattr(self, "_train_item_records", {})
        if val:
            left, right = sorted(parents, key=lambda c: _candidate_rank_key(
                c, order.get(c.id, len(order)), records.get(c.id),
                val_score=val.get(c.id, 0.0)))[:2]
        else:
            left, right = sorted(parents, key=lambda c: _candidate_rank_key(
                c, order.get(c.id, len(order)), records.get(c.id)))[:2]
        edits = [
            {"op": "set_knob", "name": name, "value": entry["value"]}
            for name, entry in sorted((right.state.get("knobs") or {}).items())
            if name in (left.state.get("knobs") or {})
            and (left.state["knobs"][name] or {}).get("value") != entry.get("value")
        ]
        if not edits:
            # Nothing to combine: the two parents differ structurally, not in their
            # settings. Fall back rather than propose an edit that changes nothing,
            # which the harness would refuse as `E-noop` and the batch slot would be
            # lost to a branch that could not do its job.
            return super().propose(run, parents, n)
        # The merge writes settings only, so the round is a prompt/knob-level one; under
        # the portfolio it then asks for that level alone instead of refusing the merge's
        # second candidate (E-level) until the attempts run out.
        self.strategy_decision = {**self.strategy_decision, "edit_kind": "prompt_knob"}
        if self._levels_wanted:
            self._levels_wanted = ["prompt_knob"]
        return [
            Proposal(
                edit=edits[index % len(edits)],
                rationale=f"merge {left.id} with {right.id}",
                parent=left.id,
            )
            for index in range(max(1, n))
        ]


class ReflectiveSampler(Loop):
    """SRF `shinka`: reflection inside sampling.

    Every proposer already receives the recent refusals: the loop puts a summary
    of them in `ProposalContext.rejections`, so "the prompt carries prior
    rejections" is the base behaviour and not this strategy's distinction. What
    this adds is acting on them — a proposal that repeats a refused edit is
    dropped before it is attempted, rather than refused a second time.
    """

    name = "reflective_sampler"
    requires_model = True

    def propose(self, run: Run, parents: Sequence[Candidate], n: int) -> list[Proposal]:
        proposals = super().propose(run, parents, n)
        # `Run.rejections()` is the summarised *reasons*, which is what a prompt
        # wants; the edits themselves live on the loop, which is what this needs.
        refused = self.rejections
        self.last_reflection = run.rejections()
        # The refusals this run has already paid for, as comparable edits. An
        # attempt that failed once fails again for the same reason, so re-proposing
        # it spends a batch slot to learn what the run already knows.
        seen = {
            json.dumps(rejection.edit, sort_keys=True, default=str)
            for rejection in refused
        }
        kept = [
            proposal
            for proposal in proposals
            if json.dumps(proposal.edit, sort_keys=True, default=str) not in seen
        ]
        self.reflected_away = len(proposals) - len(kept)
        return kept or proposals


class AdaptiveMeta(Loop):
    """SRF `adaevolve`: an adaptive meta-level.

    `meta_gate` routes an iteration to either the normal pipeline or the meta one,
    on a criterion of its own, and the choice is recorded.
    """

    name = "adaptive_meta"
    requires_model = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.meta_taken = 0
        self._best: float | None = None

    def strategy(self, run: Run) -> None:
        while True:
            reason = self.should_stop(run)
            if reason:
                run.stop(reason)
                return
            if not self.epoch_step(run):
                run.stop("epochs")

    def _pre_propose(self, run: Run) -> None:
        """Decide the meta branch after evidence is available: ``forward`` and
        ``_gate_population`` have run, so ``_meta_now`` reads the latest gate
        best score."""
        meta = self._meta_now(run)
        if meta:
            self.meta_taken += 1
        self.strategy_decision = ({
            "meta": True, "reason": "no progress since the last epoch",
            "purpose": "widen the search: this round evaluates more candidates, so "
                       "make them differ from each other and from what was tried",
            "why": ("the best validation score has not improved since the last epoch"
                    if self.config.val_gate else
                    f"the best score ({self._best}) has not improved since the last epoch"),
        } if meta else {"meta": False})
        run.log(f"meta={meta}")

    def batch_size(self, run: Run) -> int:
        """Widen on a stall, so the meta decision costs and buys something.

        Two more candidates is a real budget decision, which is the point: a
        meta-level that changes nothing is a counter, not a policy.
        """
        base = super().batch_size(run)
        return base + 2 if self.strategy_decision.get("meta") else base

    def _meta_now(self, run: Run) -> bool:
        """Fire the meta branch when progress has stalled: under ``val_gate`` when the
        gate's best val score has not risen since the last epoch (as its early stop
        measures a stale epoch), else when the best train score has not."""
        if self.config.val_gate:
            gate = self._gate()
            if len(gate.cache) < 3 or gate.best_id is None:
                return False
            previous, self._best = self._best, gate.best_score
            return previous is not None and not self._best > previous + 1e-9
        scored = [c.score for c in run.history() if c.score is not None]
        if len(scored) < 3:
            return False
        previous, self._best = self._best, max(scored)
        return previous is not None and self._best <= previous


class TreeSearch(Loop):
    """SRF `aide`: `policy → action_gate(draft|improve|debug) → tree_update`.

    The archive is a tree, so a candidate's parent is the node it expanded from and
    the search can say how deep it has gone.
    """

    name = "tree_search"
    requires_model = True
    actions = ("draft", "improve", "debug")

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.tree = TreeArchive()

    def update(self, run: Run, candidate: Candidate) -> None:
        self.tree.add(candidate)

    def epoch_step(self, run: Run | None = None) -> bool:
        """Decide the action before the step, so the proposal reads it.

        The action gate was a counter (``len(tree) % 3``) kept in an attribute, so
        no proposal saw it and the strategy ran as ``default``. It decides from the
        tree now, as AIDE's does, and publishes the action and the node it expands.
        """
        self._decided = False
        # Last step's node is not this step's: the loop would refresh its records.
        self.strategy_decision = {}
        return super().epoch_step(run)

    def _decide(self, parents: Sequence[Candidate]) -> Candidate | None:
        """``debug`` the newest failed leaf, ``draft`` while nothing beats the seed,
        else ``improve`` the leader (under ``val_gate`` the incumbent, the best on val).

        A failed leaf is debugged whether or not the gate kept it: debugging is a
        repair, not a selection, so it is looked for in the whole population, not only
        among the parents."""
        by_id = {c.id: c for c in self.population}
        expanded = {c.parent for c in self.population if c.parent}
        failed = [c for c in self.population
                  if c.evaluated and not c.exit_ok and c.id not in expanded]
        leader = self.select_parents(1)
        root = next((c for c in self.population if not c.parent), None)
        if failed:
            node, action = failed[-1], "debug"
            why = (f"candidate {node.id} failed ({str(node.error or 'no score')[:200]}) and "
                   "has not been expanded; fix what broke it")
        elif root is not None and (not leader or leader[0].id == root.id):
            node, action = root, "draft"
            why = "nothing has beaten the seed yet; write a different first version of it"
        elif leader:
            node, action = leader[0], "improve"
            depth = self.tree.depth(leader[0].id)
            if self.config.val_gate:
                # The proposer reads this note, and never a val score: the number goes
                # to the strategy log only.
                why = (f"candidate {leader[0].id} leads on validation (the gate's ranking) "
                       f"at depth {depth} of the tree")
                val = self._val_scores().get(leader[0].id)
                Run(_loop=self).log(f"tree_search: improve {leader[0].id}, val {val}, "
                                    f"train {leader[0].score}, depth {depth}")
            else:
                why = (f"candidate {leader[0].id} leads with score {leader[0].score} at depth "
                       f"{depth} of the tree")
        else:
            return None
        self.last_action = action
        self.strategy_decision = {"action": action, "parent": node.id, "why": why,
                                  "purpose": {"debug": "repair a failed candidate",
                                              "draft": "a new draft from the seed",
                                              "improve": "improve the best node"}[action]}
        if node.id in by_id and node.id != self._editing_parent:
            self._editing_parent = node.id
            self._refresh_edited_records()
        return node

    def propose(self, run: Run, parents: Sequence[Candidate], n: int) -> list[Proposal]:
        pool = self._gated_parents() if self.config.val_gate else list(parents)
        if not getattr(self, "_decided", False):
            # First round of the step: decide, and rebuild the request around the node.
            self._decided = True
            node = self._decide(pool)
        else:
            node = next((c for c in self.population
                         if c.id == self.strategy_decision.get("parent")), None)
        parents = [node] if node is not None else (self.select_parents(1) or list(parents))
        return super().propose(run, parents, n)

    def install(self, run: Run, proposals: Sequence[Proposal],
                parents: Sequence[Candidate]) -> list[Candidate]:
        """Apply proposals to the node this step decided on, even one the parents the
        loop handed over do not hold (a failed candidate the gate did not keep, which
        ``debug`` repairs)."""
        node = next((c for c in self.population
                     if c.id == self.strategy_decision.get("parent")), None)
        if node is not None and node not in parents:
            parents = [node, *parents]
        return super().install(run, proposals, parents)


class StagedCurriculum(Loop):
    """SRF `ai_sci_v2`: a staged curriculum, not a loop.

    `initial → tuning → creative → ablation`, each with its own action gate. Every
    stage runs, in order, before the next.
    """

    name = "staged_curriculum"
    requires_model = True
    #: The curriculum is the schedule: finishing it is a normal end, and the batch its
    #: last stage proposed is scored (``Loop.finish_strategy``).
    normal_ends = ("epochs", "curriculum_complete")
    stages = ("initial", "tuning", "creative", "ablation")
    per_stage = 2
    #: What each stage asks of a proposal; a stage not listed is asked by its name.
    purposes = {
        "initial": "establish a working first improvement on the seed",
        "tuning": "tune prompts and settings of the current pipeline",
        "creative": "try something different: a new step, a different pipeline shape",
        "ablation": "remove or simplify a part, to learn which parts carry the score",
    }

    def strategy(self, run: Run) -> None:
        """Run each stage in order, and **publish which stage is running**.

        A stage is an instruction to the proposer — "initial", "tuning",
        "creative", "ablation" are four different things to ask for. Logging the
        name and running the ordinary step makes the curriculum a schedule with no
        content: every stage proposes the same way, so the stages differ only in
        the log that says they happened.
        """
        self.stages_done = []
        for index, stage in enumerate(self.stages):
            self.stages_done.append(stage)
            self.strategy_decision = {
                "stage": stage,
                "stage_index": index,
                "stages": list(self.stages),
                "purpose": f"stage {index + 1} of {len(self.stages)} ({stage}): "
                           + self.purposes.get(stage, stage),
            }
            run.log(f"stage={stage}")
            for _ in range(self.per_stage):
                if not self.epoch_step(run):
                    run.stop("epochs")
                    return
        run.stop("curriculum_complete")


class ResearchThenOptimize(Loop):
    """SRF `autoresearch`: a pre-phase, then the loop.

    `research_phase → research_llm` runs once, before the search starts, and what it
    concludes is available to every proposal after it.
    """

    name = "research_then_optimize"
    requires_model = True

    def strategy(self, run: Run) -> None:
        self.research_note = self._research(run)
        # Published, not merely kept: a note in an attribute reaches no prompt and
        # so informs no proposal. This is what puts it in front of a proposer.
        self.strategy_decision = {
            "research": self.research_note,
            "purpose": "use what the research phase found before the search started"}
        run.log(f"research={self.research_note!r}")
        if not self.epoch_step(run):
            run.stop("epochs")
            return
        super().strategy(run)

    def _research(self, run: Run) -> str:
        """What is known before searching: the surface, and what has been tried."""
        live = [k["name"] for k in run.knob_surface() if not k["frozen"]]
        return f"{len(live)} movable knob(s): {', '.join(sorted(live))}"


class Autoscientists(Loop):
    """SRF `autoscientists`: `Fork(N scientists) → Join → merge`.

    N independent branches, then a step that sees all of them.
    """

    name = "autoscientists"
    width = 3
    requires_model = True
    #: The fork and its merge are the whole search: ending there is a normal end, so the
    #: run scores what it holds and, under ``val_gate``, runs the final evaluation.
    normal_ends = ("epochs", "merged")

    def batch_size(self, run: Run) -> int:
        return int(self.width) if self.strategy_decision.get("samples") else super().batch_size(run)

    def _seed_population(self, seed: Candidate) -> None:
        """No swept starting population: the branches are the search (see BestOfN)."""

    def score_last_batch(self, run: Run | None = None) -> None:
        """Nothing is left to score (see BestOfN)."""

    def strategy(self, run: Run) -> None:
        seed = run.seed()
        _gate_seed(self, run, seed)
        produced: list[Candidate] = []
        if getattr(self.optimizer, "uses_model", False):
            # A model proposer writes the N branches; the merge below sees them all.
            produced = [run.keep(run.evaluate(candidate)) for candidate in
                        _sample_from_optimizer(self, run, seed, self.width, (
                            f"{self.width} independent lines of attack on the seed, one per "
                            "scientist; a merge then combines the branches, so make each "
                            "branch a different idea"))]
        for index in range(0 if produced or getattr(self.optimizer, "uses_model", False)
                           else self.width):
            if run.budget_left() <= 0:
                break
            edit = BestOfN._variant(self, index, seed)  # the same N-sample shape
            if edit is None:
                continue
            outcome = run.attempt(Proposal(edit=edit, parent=seed.id), seed)
            if isinstance(outcome, list):
                continue
            produced.append(run.keep(run.evaluate(outcome)))
        self.merged = len(produced)
        if self.config.val_gate:
            # The branches are one round of the gate, judged on val against the seed.
            self._gate_population(run)
        if len(produced) >= 2 and run.budget_left() > 0:
            # The merge base is the best branch by what the run selects on (val under
            # the gate).
            best = _fittest(self, produced)
            merge = self._merge(produced, best)
            if merge is not None:
                outcome = run.attempt(Proposal(edit=merge, parent=best.id), best)
                if not isinstance(outcome, list):
                    run.keep(run.evaluate(outcome))
                    if self.config.val_gate:
                        self._gate_population(run)
        run.stop("merged")

    def _merge(self, produced: Sequence[Candidate], best: Candidate) -> dict[str, Any] | None:
        """Combine the branches: take one knob value from a different scientist.

        A merge that sees every branch, which is the whole reason the SRF mode forks
        before it merges rather than sampling N times.
        """
        donors = [c for c in produced if c.id != best.id]
        if not donors:
            return None
        donor = donors[0]
        mine = best.state.get("knobs") or {}
        theirs = donor.state.get("knobs") or {}
        for name in sorted(mine):
            # A knob only one branch has (a structural branch's new step) is not one
            # to cross over.
            if name in theirs and mine[name]["value"] != theirs[name]["value"]:
                return {"op": "set_knob", "name": name, "value": theirs[name]["value"]}
        return None


class StructureStep(Loop):
    """A structure step: try one structural change per candidate.

    The only output is structural candidates: additions that add a new step (with
    at least one unfrozen text knob) and removals that simplify the graph. Each
    candidate is a single logical change whose anchor operator is on the additive
    list (``structure_check``).

    With ``neutral_rules`` (the default) the step's own rules choose nothing between
    changes: an addition is refused only when it is by the same operator at the same
    place, adding the same kind of step, as one already kept in this round
    (`structure_check.change_place`), the
    request states what the checks allow and names the changes kept as facts, and an
    agentic session may answer that no change it tried is worth judging
    (`Workbench.accepts_no_change`). With ``neutral_rules: false``, as before: the kept
    candidates must differ in kind (agent, judge/gate, parallel, loop/retry, route,
    code), with at most one code variant, and the request says so.

    With ``reshape`` (off by default; it needs the neutral rules) a proposal may also be
    one change that replaces steps of the parent with steps it makes, or changes what one
    step is given (`structure_check.RESHAPE_OPS`, `structure_check._check_reshape`),
    filling a slot of the additions. Either way a request and a session's reference
    list only the operators the step accepts a change by (`Loop._catalogue`).
    """

    name = "structure_step"
    requires_model = True
    normal_ends = ("epochs", "structure_complete")
    #: Its result is the kept candidates, not a winner: reaching its end is success.
    names_winner = False
    accepted_options: tuple[str, ...] | None = ("variants", "removals", "memory_from",
                                                "neutral_rules", "reshape")
    #: Whether the step's rules are the neutral ones (class docstring).
    neutral_rules: bool = True
    #: Whether a change may replace steps or change what one is given (class docstring).
    reshape: bool = False
    _variants: int = 3
    _removals: int = 1
    _memory_from: list[str] = []
    #: The structural changes of the ``memory_from`` runs, shown beside this run's own.
    _memory_entries: list[dict[str, Any]] = []

    def configure(self, *, model: Any = None, model_name: str = "",
                  provider: str = "auto", **options: Any) -> None:
        super().configure(model=model, model_name=model_name, provider=provider,
                          **options)
        self._variants = int(options.get("variants", 3))
        self._removals = int(options.get("removals", 1))
        if not 0 <= self._removals <= self._variants:
            raise ValueError(
                f"removals ({self._removals}) must be between 0 and variants "
                f"({self._variants})")
        neutral = options.get("neutral_rules", True)
        if not isinstance(neutral, bool):
            raise ValueError(f"neutral_rules must be true or false, not {neutral!r}")
        self.neutral_rules = neutral
        reshape = options.get("reshape", False)
        if not isinstance(reshape, bool):
            raise ValueError(f"reshape must be true or false, not {reshape!r}")
        if reshape and not neutral:
            raise ValueError("reshape needs the neutral rules: drop neutral_rules: false")
        self.reshape = reshape
        raw = options.get("memory_from", "")
        self._memory_from = [p.strip() for p in str(raw).split(",") if p.strip()] if raw else []
        # Read here, when the strategy is configured, so a missing folder or a journal
        # that cannot be read stops the run before it spends anything.
        from refactory_dsh.history import structural_history_from_paths
        self._memory_entries = structural_history_from_paths(self._memory_from)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Isolated from earlier runs and shown what makes a step pay off; set here so
        # the run's config.json records what it uses.
        self.config.prior_runs = 0
        self.config.structure_guidance = True

    def _seed_population(self, seed: Candidate) -> None:
        """No swept starting population: structural candidates are the search."""

    def score_last_batch(self, run: Run | None = None) -> None:
        """Nothing is left to score."""

    def finish_strategy(self, run: Run) -> None:
        """No post-training evaluation, val gate or not: the kept candidates are
        adopted and tuned, and the tuning runs are the ones scored on val and test."""

    def batch_size(self, run: Run) -> int:
        """One slot at a time, so each kept kind is known before the next is asked."""
        return 1

    @staticmethod
    def _addition_purpose(kept_kinds: set[str]) -> str:
        taken = (f" Kinds already taken: {', '.join(sorted(kept_kinds))}; propose a "
                 "different kind." if kept_kinds else "")
        return ("Propose exactly one structural addition: one new step, with the edges "
                "and knobs it needs. At most one code step per structure step." + taken)

    #: What an addition is, as the checks have it (`structure_check._check_addition`).
    _NEUTRAL_ADDITION = (
        "Propose exactly one structural change that adds to the pipeline: one logical "
        "change, by any operator this run allows for it. It adds at least one step and "
        "removes none of the parent's, and a step it adds has at least one text knob of "
        "its own that is not frozen.")

    #: What a change is with ``reshape``, as the checks have it
    #: (`structure_check._check_addition`, `structure_check._check_reshape`).
    _NEUTRAL_RESHAPE = (
        "Propose exactly one structural change: one logical change, by any operator this "
        "run allows for it. It adds at least one step and removes none of the parent's; "
        "or it replaces steps of the parent with at least one step it makes; or it changes "
        "what one step of the parent is given, making and replacing no step. A step it "
        "makes, or changes what is given to, has at least one text knob of its own that is "
        "not frozen. No protected step is replaced, and every output a step it keeps reads "
        "is still made.")

    @classmethod
    def _neutral_purpose(cls, kept_places: Sequence[Mapping[str, Any]],
                         reshape: bool = False) -> str:
        """The addition's purpose under the neutral rules: what the checks allow, then
        the changes kept so far in this round, as facts, and the one rule about them."""
        if reshape:
            return cls._NEUTRAL_RESHAPE  # its kept changes are a line of their own
        if not kept_places:
            return cls._NEUTRAL_ADDITION
        return f"{cls._NEUTRAL_ADDITION} Kept so far in this round: {cls._kept_said(kept_places)}"

    @staticmethod
    def _kept_said(kept_places: Sequence[Mapping[str, Any]]) -> str:
        """The changes kept so far in this round, as facts, and the one rule about them."""
        kept = "; ".join(f"{place['said']}, candidate `{place['candidate']}`"
                         for place in kept_places)
        return (f"{kept}. A change by "
                "the same operator at the same place that adds the same kind of step as "
                "one already kept is refused; `insert`, `insert_after` and `insert_before` "
                "count as one operator.")

    _REMOVAL_PURPOSE = ("Propose exactly one removal: a single `remove` of one step. "
                        "Add no step.")

    @staticmethod
    def _has_legal_removal(seed: Candidate, protected: tuple[str, ...]) -> bool:
        """Whether at least one non-protected step can be removed."""
        from refactory_dsh.optim.structure_check import _nodes, check_structure
        from refactory_dsh.nn import edits as nn_edits
        from refactory_dsh.nn.core_ops import on_graph_data
        for step in sorted(_nodes(seed.state)):
            if step in protected:
                continue
            edit = {"op": "remove", "step": step}
            with on_graph_data():
                if nn_edits.precheck(edit, seed.state):
                    continue
                try:
                    applied = nn_edits.apply(edit, seed.state)
                except Exception:  # noqa: BLE001 - a refused removal is not legal
                    continue
            if not check_structure([edit], seed.state, applied,
                                   protected=protected, is_removal=True):
                return True
        return False

    def _fill(self, run: Run, seed: Candidate, phase: str, wanted: int,
              kept_kinds: set[str]) -> list[Candidate]:
        """Up to ``wanted`` candidates of one phase, one slot at a time. Each slot is one
        ``install`` (its own bounded retries and repairs). A slot that yields nothing is
        left empty and the next one is asked; at most ``wanted`` slots are asked in all,
        so a stubborn proposer cannot loop, nor spend the other phase's calls."""
        from refactory_dsh.loop.propose import record_refusals
        from refactory_dsh.optim.structure_check import candidate_kind, change_place

        self.structure_step = phase
        kept: list[Candidate] = []
        places: list[dict[str, Any]] = []
        asked = 0
        neutral = self.neutral_rules and phase == "addition"

        def keep(candidate: Candidate) -> None:
            kept.append(candidate)
            kept_kinds.add(candidate_kind(candidate.own_edits(), seed.state,
                                          candidate.state)[1])
            places.append({**change_place(candidate.own_edits(), seed.state, candidate.state),
                           "candidate": candidate.id})

        # The slots a run that was stopped had already asked: each is asked once,
        # whatever it gave (`_slots`).
        for slot in [slot for slot in self._slots if slot["phase"] == phase]:
            asked += 1
            candidate = run.candidate(str(slot.get("candidate") or ""))
            if candidate is not None:
                keep(candidate)
        while asked < wanted and run.budget_left() > 0:
            asked += 1
            self.kept_kinds = kept_kinds if phase == "addition" and not neutral else None
            self.kept_places = list(places) if neutral else None
            # The parent named, so the request shows its train items (and analysts).
            self.strategy_decision = {"parent": seed.id, "purpose": (
                self._neutral_purpose(places, self.reshape) if neutral else
                self._addition_purpose(kept_kinds) if phase == "addition"
                else self._REMOVAL_PURPOSE)}
            if neutral and self.reshape and places:
                # Its own line of the request, so the rules above it are shown whole.
                self.strategy_decision["kept so far in this round"] = self._kept_said(places)
            self._editing_parent = seed.id
            before = len(self.rejections)
            rounds, failed = self.optimizer.proposal_rounds, len(self.optimizer.proposal_failures)
            # A slot the stopped run was in: the candidate it had kept, or what its
            # proposer had answered before the stop, is taken; nothing is asked twice.
            orphan, answered = self._cut_off.pop("candidate", None), self._cut_off.pop("answer", None)
            if orphan is not None:
                got = [orphan]
                self.optimizer.proposal_rounds += 1
            elif answered is not None:
                proposals, failure = answered
                self.optimizer.proposal_rounds += 1
                if failure:
                    self.optimizer.proposal_failures.append(failure)
                got = self.install(run, proposals, [seed])
            else:
                got = self.install(run, self.propose(run, [seed], 1), [seed])
            record_refusals(self, before)
            if got:
                keep(got[0])
                if orphan is None:
                    run.keep(got[0])
            # Saved slot by slot, so a run that is stopped goes on with the next one.
            self._slots.append({
                "phase": phase, "candidate": got[0].id if got else None,
                "rounds": self.optimizer.proposal_rounds - rounds,
                "failures": list(self.optimizer.proposal_failures[failed:])})
            self._strategy_state = {"slots": list(self._slots)}
            run.save_strategy_state()
        return kept

    def _restore_slots(self, seed: Candidate) -> None:
        """Going on after a stop: the slots the run had asked (the strategy state it
        saved after each), with what their proposer calls were counted as; and of the
        slot it was in, the candidate it had already kept, or else what the proposer
        had answered (`Optimizer.ended_round`). A slot whose proposer was cut off by
        the stop left neither, and is asked again."""
        from refactory_dsh.loop.config import JOURNAL

        self._slots = [dict(slot) for slot in getattr(self, "_strategy_state", {}).get("slots") or ()]
        self._cut_off: dict[str, Any] = {}
        for slot in self._slots:
            self.optimizer.proposal_rounds += int(slot.get("rounds") or 0)
            self.optimizer.proposal_failures.extend(slot.get("failures") or ())
        path = self.root / JOURNAL
        events: list[dict[str, Any]] = []
        # The proposal stream before the slot it was in, and whether that slot moved it.
        before: dict[str, Any] = {}
        stepped: dict[str, Any] | None = None
        for line in path.read_text().splitlines() if path.is_file() else ():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                break
            events.append(event)
            if event.get("event") == "strategy_state" and "slots" in (event.get("state") or {}):
                events = []  # what follows the last saved slot is the slot it was in
                before, stepped = stepped or before, None
            elif event.get("event") == "step":
                stepped = event
        held = {slot.get("candidate") for slot in self._slots}
        orphan = next((c for c in self.population
                       if c.parent == seed.id and c.id not in held), None)
        if orphan is not None:
            self._cut_off["candidate"] = orphan
            return
        if stepped is not None:
            # The slot is made again from where it began: its step is not one more.
            self.generation = int(before.get("generation") or 0)
            self._refusal_pressure = float(before.get("refusal_pressure") or 0.0)
        ended = getattr(self.optimizer, "ended_round", None)
        answer = ended(events, seed) if callable(ended) else None
        if answer is not None:
            self._cut_off["answer"] = answer

    def strategy(self, run: Run) -> None:
        from refactory_dsh.optim.structure_check import candidate_kind

        seed = run.seed()
        if not seed.evaluated and run.budget_left() > 0:
            run.evaluate(seed)  # train records, so a repair has evidence

        self._restore_slots(seed)
        additions_wanted = self._variants - self._removals
        kinds: set[str] = set()
        additions = self._fill(run, seed, "addition", additions_wanted, kinds)
        removals: list[Candidate] = []
        no_legal_removal = False
        if self._removals:
            no_legal_removal = not self._has_legal_removal(
                seed, tuple(getattr(self, "protected", ())))
            if no_legal_removal:
                run.log("structure_step: no legal removal exists; additions only")
            else:
                removals = self._fill(run, seed, "removal", self._removals, set())
        self.structure_step = None  # type: ignore[assignment]
        self.kept_kinds = None  # type: ignore[assignment]
        self.kept_places = None  # type: ignore[assignment]

        kept = []
        for candidate in additions + removals:
            anchor, kind = candidate_kind(candidate.own_edits(), seed.state,
                                          candidate.state)
            unaudited = self._unaudited(candidate.id)
            # A kept candidate whose added steps were not audited says so (`_trial_audit`).
            reach = (self._smoke_verdicts.get(candidate.id) or {}).get("reach") or {}
            kept.append({"candidate": candidate.id, "kind": kind, "anchor": anchor,
                         **({"unaudited": unaudited} if unaudited else {}),
                         # No try of its session ran a step it adds (`_reach_item`).
                         **({"trial_reach": reach["note"]} if reach.get("note") else
                            {"trial_reach": f"the trial left out item {reach['item']}: "
                                            f"{reach['left_out']}"}
                            if reach.get("left_out") else {})})
        self._strategy_state = {
            "slots": list(self._slots),
            "kept": kept,
            "no_legal_removal": no_legal_removal,
            "additions_wanted": additions_wanted,
            "additions_kept": len(additions),
            "removals_wanted": self._removals,
            "removals_kept": len(removals),
        }
        run.save_strategy_state()
        run.log(f"structure_step: kept {len(kept)} candidates "
                f"({len(additions)}/{additions_wanted} additions, "
                f"{len(removals)}/{self._removals} removals)"
                + (", no legal removal" if no_legal_removal else ""))
        run.stop("structure_complete")

    def strategy_state_dict(self) -> dict[str, Any]:
        return dict(getattr(self, "_strategy_state", {}))

    def load_strategy_state(self, state: dict[str, Any]) -> None:
        self._strategy_state = dict(state)


# ── selection ──────────────────────────────────────────────────────────────

#: The strategies, by name. `default` is the harness's own loop.
#: Values may be ``Loop`` subclasses (built-in strategies) or pure
#: ``OuterLoop`` subclasses (custom strategies using the custom strategy seam).
STRATEGIES: dict[str, type[OuterLoop]] = {
    "default": Loop,
    BestOfN.name: BestOfN,
    Reflective.name: Reflective,
    ReflectiveSampler.name: ReflectiveSampler,
    AdaptiveMeta.name: AdaptiveMeta,
    TreeSearch.name: TreeSearch,
    StagedCurriculum.name: StagedCurriculum,
    ResearchThenOptimize.name: ResearchThenOptimize,
    Autoscientists.name: Autoscientists,
    StructureStep.name: StructureStep,
}

#: Every SRF mode ported into this repository, counted once: twelve of SRF's thirteen
#: (`ai_sci_v1`, the earlier staged variant, was deleted; `staged_curriculum` is its
#: successor). Four of the twelve are optimizers -- they choose a parent and propose,
#: which is a search policy -- and the rest are outer loops, which change what an
#: iteration is. Asserted by the tests, so a port can be neither quietly dropped nor
#: filed in the wrong bucket.
SRF_PORT_COUNT = 12

#: SRF keeps an optimizer of its own in ``srf/lab/``, beside its thirteen modes:
#: ``map_elites.py``, a multi-emitter MAP-Elites over mode and knob space. It is not
#: one of the modes, so it is counted separately, and it is an optimizer for the same
#: reason the five are: it selects.
SRF_LAB_PORT_COUNT = 1

#: SRF's *modes* that are optimizers rather than loops, by the name they register
#: under. Four of the twelve ported select a parent and propose, which is a search
#: policy; the other eight change what an iteration is. `map_elites` is the fifth
#: optimizer but it is not one of SRF's modes -- it lives in `srf/lab/`, which is why
#: it is counted by `SRF_LAB_PORT_COUNT` and not here.
SRF_OPTIMIZER_PORTS: tuple[str, ...] = (
    "archive",        # scs
    "evolutionary",   # evox
    "islands",        # openevolve
    "hill_climb",     # karpathy
)

#: Strategies that are not SRF ports — added by this repository, not ported from SRF.
NON_SRF_STRATEGIES: tuple[str, ...] = ("structure_step",)


def names() -> list[str]:
    return sorted(STRATEGIES)


def package_strategies(project: Path | None = None) -> dict[str, type[OuterLoop]]:
    """Strategies the discoverable packages contribute, by name.

    A package lists them in ``Package.strategies``, so a strategy shipped as a
    package is selectable by name (``--strategy``) the way a mode is, without a
    registration call and without joining the library's own ports in
    ``STRATEGIES``.
    """
    from refactory_dsh import registry

    return registry.contributed("strategies", project)  # type: ignore[return-value]


def available(project: Path | None = None) -> list[str]:
    """Every selectable strategy: the library's own and the packages'."""
    return sorted(set(STRATEGIES) | set(package_strategies(project)))


def resolve(name: str, project: Path | None = None) -> type[OuterLoop]:
    if name in STRATEGIES:
        return STRATEGIES[name]
    from refactory_dsh import registry

    found, refused, refused_names = registry.survey("strategies", project)
    if name in found:
        return found[name][0]  # type: ignore[return-value]
    if name in refused_names:
        # The package that lists it was left out: the run is refused with why.
        raise registry.PackageError(
            f"strategy {name!r} is not available: {refused[refused_names[name]]}")
    known = sorted(set(STRATEGIES) | set(found))
    raise ValueError(f"unknown strategy {name!r}; known: {known}")


def check_options(name: str, options: dict[str, Any] | None, project: Path | None = None) -> None:
    """Refuse strategy options the named strategy does not read.

    A strategy lists the options it reads in its own ``accepted_options``. One that
    declares none itself, whatever its base class declares, is not checked, since
    nothing says what it reads.
    """
    cls = resolve(name, project)
    accepted = vars(cls).get("accepted_options")
    if accepted is None or not options:
        return
    removed = vars(cls).get("removed_options") or {}
    for key in sorted(set(options) & set(removed)):
        # A run or profile saved before the option was removed: the value the strategy
        # now always behaves as is read and ignored; any other is the old behaviour.
        if options[key] != removed[key]:
            raise ValueError(
                f"the {name} strategy no longer has option {key}: it always behaves as "
                f"{key}={json.dumps(removed[key])}, and {key}={json.dumps(options[key])} is "
                "no longer supported; drop the option (a run started with it cannot be "
                "resumed: start a new run)")
    unknown = sorted(set(options) - set(accepted) - set(removed))
    if unknown:
        raise ValueError(
            f"the {name} strategy has no option {', '.join(unknown)}; "
            + (f"it reads {', '.join(sorted(accepted))}" if accepted else "it takes no strategy options"))


def create(
    name: str,
    mode_id: str,
    config: Any = None,
    *,
    strategy_options: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Loop:
    """Build a strategy by name, failing loud on an unknown one.

    For strategies that subclass ``Loop`` directly, constructs and returns
    them.  For pure ``OuterLoop`` subclasses (the custom strategy seam),
    constructs a ``Loop`` for the infrastructure and attaches the strategy
    via ``set_custom_strategy()``.

    ``strategy_options`` are forwarded to the strategy's ``configure()``
    method.  The ``model`` kwarg is extracted and passed to ``configure()``
    as well.
    """
    project = kwargs.get("project")
    cls = resolve(name, Path(project) if project is not None else None)
    check_options(name, strategy_options, Path(project) if project is not None else None)
    removed = vars(cls).get("removed_options") or {}
    strategy_options = {key: value for key, value in (strategy_options or {}).items()
                        if key not in removed}
    model = kwargs.pop("model", None)
    if issubclass(cls, Loop):
        # A Loop subclass: construct directly, configure with options
        loop = cls(mode_id, config, model=model, **kwargs)
        if strategy_options:
            loop.configure(model=model, **strategy_options)
        return loop
    # A pure OuterLoop subclass: create a Loop for infrastructure, attach
    # the strategy object.
    loop = Loop(mode_id, config, model=model, **kwargs)
    strategy = cls()
    strategy.configure(model=model, **(strategy_options or {}))
    loop.set_custom_strategy(strategy)
    return loop


def register(name: str, cls: type[OuterLoop]) -> None:
    """Add a strategy without editing the library."""
    if not issubclass(cls, OuterLoop):
        raise TypeError(f"{cls.__name__} is not an OuterLoop")
    STRATEGIES[name] = cls
