
from __future__ import annotations

import dataclasses
import functools
import json
import math
import random
import re
import shutil
import statistics
import sys
import threading
import time
from dataclasses import asdict, dataclass
from contextlib import nullcontext
from pathlib import Path
from collections.abc import Mapping
from typing import Any, Iterable, Mapping, Sequence

from refactory_dsh import history as run_history
from refactory_dsh import events
from refactory_dsh import observe as progress_file
from refactory_dsh import task as task_module
from refactory_dsh.evaluators import create as create_evaluator
from refactory_dsh import registry
from refactory_dsh.nn import Knob, PackageError
from refactory_dsh.nn import edits as nn_edits
from refactory_dsh.nn import validate_state
from refactory_dsh.nn import pipeline_view
from refactory_dsh.optim import (
    Candidate,
    Optimizer,
    Proposal,
    ProposalContext,
    Rejection,
    RandomOptimizer,
)
from refactory_dsh.optim import create as create_optimizer
from refactory_dsh.optim.base import (
    MAX_EDITS_PER_PROPOSAL, NEW_STEP_TOOLS_OFF, RunStopped, available_before, edit_level, proposal_refusal,
    refused_entries,
    repair_losses,
    summarise_reasons,
)
from refactory_dsh.optim.memory import report as memory_report
from refactory_dsh.optim.memory import report_lines as memory_report_lines
from refactory_dsh.outerloop import (
    BudgetStopped, EvalRequest, FinalEvaluation, OuterLoop, OuterLoopError, Run,
    SearchBudgetSpent, ValidationGate, train_batch_seed,
)
from refactory_dsh.paths import project_for_nodes, project_root
from refactory_dsh.workers import StepRoutes

from refactory_dsh.loop.config import EpochSummary, NOT_APPLIED, NO_VALIDATION, _candidate_rank_key, _item_sources, _train_key, feasible
from refactory_dsh.loop.report import _codes, _edit_record, _yield


def _val_occasion_mean(occasions: Sequence[dict[str, Any]]) -> float | None:
    """Mean of non-budget-stopped val occasion scores, for reporting only.

    Val uses the same items every occasion (same seed), so when every occasion
    scored every item this equals the mean of per-item means that evidence.py
    computes. An occasion where a harness incident left items out
    (evaluate.py) scores fewer items, and then the two can differ slightly.
    CLI rescores are excluded: they are post-hoc and must not enter reporting.
    """
    scores = [o["score"] for o in occasions
              if not o.get("budget_stopped") and not o.get("rescore")
              and o.get("score") is not None]
    return sum(scores) / len(scores) if scores else None


# ---------------------------------------------------------------------------
# Pluggable selectors — one per ``selection`` value
# ---------------------------------------------------------------------------

class _Selector:
    """How the validation gate accepts or rejects a round of candidates.

    Three selectors map one-to-one to the user-facing ``selection`` values:
    ``latest`` (checkpoint), ``val-better`` (single), ``val-gated`` (pool).
    ``_gate_population`` calls the selector; parent selection reads it.
    """

    def prefetch(self, loop: Any, run: Run, gate: ValidationGate,
                 pending: Sequence[Candidate]) -> None: ...

    def start(self, loop: Any, run: Run, gate: ValidationGate,
              seed: Candidate) -> None:
        gate.start(run, seed)

    def round(self, loop: Any, run: Run, gate: ValidationGate,
              pending: Sequence[Candidate]) -> tuple[list[Candidate], list[Candidate]]:
        raise NotImplementedError

    def parents(self, loop: Any, gate: ValidationGate) -> list[Candidate]:
        board = loop.leaderboard()
        current = next((c for c in board if c.id == gate.current_id), None)
        first = [current] if current is not None else board[:1]
        return first + [c for c in board if c.id in loop.kept and c not in first]


class _LatestSelector(_Selector):
    """``checkpoint``: apply the highest-train, always make it current. A candidate
    that broke a limit of the run's objective, on train or on the val rollout its
    application takes, is not applied (``ValidationGate.eligible``): the next by train
    score is tried instead."""

    def start(self, loop: Any, run: Run, gate: ValidationGate,
              seed: Candidate) -> None:
        loop._journaled_val(run, gate, seed)
        gate.start(run, seed)

    def round(self, loop: Any, run: Run, gate: ValidationGate,
              pending: Sequence[Candidate]) -> tuple[list[Candidate], list[Candidate]]:
        parent = gate.current_id
        order = {c.id: index for index, c in enumerate(pending)}
        records = getattr(loop, "_train_item_records", {})
        trained = [c for c in pending
                   if c.exit_ok and c.score is not None and gate.eligible(c)]
        chosen, best = None, False
        for candidate in sorted(trained, key=lambda c: _candidate_rank_key(
                c, order[c.id], records.get(c.id))):
            loop._journaled_val(run, gate, candidate)
            score, _cached = gate.score(run, candidate)
            if gate.eligible(candidate):  # else it broke a limit on val: the next one
                chosen = candidate
                gate.current_id, gate.current_score = chosen.id, score
                best = gate.offer_best(chosen.id, score, run=run)
                break
        applied = [chosen] if chosen is not None else []
        others = [c for c in pending if c is not chosen]
        loop._journal("checkpoint", epoch=loop.epoch, parent=parent,
                      applied=chosen.id if chosen is not None else None,
                      not_applied=[c.id for c in others],
                      val=gate.cache.get(chosen.id) if chosen is not None else None,
                      new_best=best, best=gate.best_id, best_val=gate.best_score)
        loop._progress("checkpoint", applied=chosen.id if chosen is not None else None,
                       not_applied=len(others),
                       val=gate.cache.get(chosen.id) if chosen is not None else None,
                       new_best=best, best_val=gate.best_score)
        return applied, others


class _ValSelector(_Selector):
    """``single`` / ``pool``: pre-roll on val, use ``judge_round``."""
    def prefetch(self, loop: Any, run: Run, gate: ValidationGate,
                 pending: Sequence[Candidate]) -> None:
        loop._prefetch_val(run, gate, pending)

    def round(self, loop: Any, run: Run, gate: ValidationGate,
              pending: Sequence[Candidate]) -> tuple[list[Candidate], list[Candidate]]:
        from refactory_dsh.outerloop import RoundStopped
        records = getattr(loop, "_train_item_records", None)
        try:
            accepted, rejected = gate.judge_round(run, pending, item_records=records)
        except RoundStopped as stop:
            accepted, rejected = stop.accepted, stop.rejected
            run.log(f"val gate stopped: {stop.error}")
        return list(accepted), list(rejected)


class _ValGatedSelector(_ValSelector):
    """``pool``: same gating as single, parents are the pool."""
    def parents(self, loop: Any, gate: ValidationGate) -> list[Candidate]:
        pool = loop._judged_ranked() if loop._population_policy() else loop._pool()
        judged = set(loop._gate_accepted) | set(loop._gate_rejected)
        return pool + [c for c in loop._evaluated() if c.id in loop.kept and c.id in judged
                       and c not in pool and c.id not in loop.rejected]


def _paired_selector() -> _Selector:
    """Lazy-build the paired selector so ``loop.paired`` is not imported at
    module load (it imports from here)."""
    from refactory_dsh.loop.paired import PairedSelector as _PS

    class _PairedSelectorAdapter(_Selector):
        """Adapt ``PairedSelector`` to the ``_Selector`` interface.

        ``PairedSelector`` is stateful (it carries ``PairedEvidence``), so
        a fresh instance is created for each loop.  The adapter holds the
        loop's current instance and delegates to it.
        """

        def _get(self, loop: Any) -> _PS:
            if not hasattr(loop, "_paired_selector_instance"):
                alpha = float(getattr(loop.config, "paired_alpha", 0.10) or 0.10)
                loop._paired_selector_instance = _PS(alpha=alpha)
            return loop._paired_selector_instance

        def prefetch(self, loop: Any, run: Run, gate: ValidationGate,
                     pending: Sequence[Candidate]) -> None:
            self._get(loop).prefetch(loop, run, gate, pending)

        def start(self, loop: Any, run: Run, gate: ValidationGate,
                  seed: Candidate) -> None:
            self._get(loop).start(loop, run, gate, seed)

        def round(self, loop: Any, run: Run, gate: ValidationGate,
                  pending: Sequence[Candidate]) -> tuple[list[Candidate], list[Candidate]]:
            # A rollout refused part way (a spent budget) keeps the decisions made
            # before it and ends the round, as under ``single``/``pool``; the search
            # then ends on its bound instead of the run crashing.
            from refactory_dsh.outerloop import RoundStopped
            try:
                return self._get(loop).round(loop, run, gate, pending)
            except RoundStopped as stop:
                run.log(f"val gate stopped: {stop.error}")
                return list(stop.accepted), list(stop.rejected)

        def parents(self, loop: Any, gate: ValidationGate) -> list[Candidate]:
            return self._get(loop).parents(loop, gate)

    return _PairedSelectorAdapter()


_SELECTORS: dict[str, _Selector] = {
    "checkpoint": _LatestSelector(),
    "single": _ValSelector(),
    "pool": _ValGatedSelector(),
    "paired": _paired_selector(),
}


class _GatingMixin:

    normal_ends: tuple[str, ...] = ("epochs",)
    _TRAINED = ("epochs", "perfect_val", "patience_exhausted")
    # A spent search budget (``max_rollouts``, ``max_evaluations``) ends the search,
    # not the run: the final val and test scoring run outside those caps.
    _SEARCH_BUDGET_ENDS = SearchBudgetSpent.REASONS

    def strategy(self, run: Run) -> None:
        """The default control flow: repeated epochs, each one step of the loop.

        `should_stop` is consulted first so a strategy can end for a reason of its
        own -- a plateau, a convergence -- without replacing the loop.

        When a custom strategy is attached (``_custom_strategy``), delegates
        to it — the **custom strategy seam**.
        """
        if self._custom_strategy is not None:
            return self._custom_strategy.strategy(run)
        self._search(run)

    def _ended(self, run: Run | None) -> str:
        """Why the search ended: the bound the loop recorded, else the strategy's stop
        reason (a strategy that drives its own epochs stops with ``"epochs"`` whatever
        bound ended them)."""
        return str(self.bound or (run.stopped if run is not None else "") or "")

    def finish_strategy(self, run: Run) -> None:
        """After any built-in strategy: score what the last epoch proposed, when the
        search ended normally. Under ``val_gate`` that is ``_finish_gated_search`` (the
        last proposals scored and gated, then the post-training evaluation); without
        it, ``score_last_batch``. A custom strategy keeps its own ending."""
        if self._custom_strategy is not None:
            return
        if self.config.val_gate:
            self._finish_gated_search(run)
        else:
            self.score_last_batch(run)

    def score_last_batch(self, run: Run | None = None) -> None:
        """Without ``val_gate``: score the last epoch's proposals once the search ends
        on its epoch bound, as ``_finish_gated_search`` does under the gate.

        Each epoch scores the batch the one before proposed and then proposes the
        next, so a run of N epochs makes N proposal rounds; without this the last
        round was paid for and never scored. ``forward`` keeps the evaluation and
        rollout caps and charges what it runs. After any other bound (a person's
        stop, a spent evaluation, rollout, time or token budget) the proposals stay
        unscored and the report names them.

        Public because the loop is also a graph (``loop_mode``): its report node runs
        this, so the graph scores what the loop scores.
        """
        if self.config.val_gate:
            return
        if self._ended(run) in self.normal_ends and self._unevaluated():
            self.forward(epoch=self.epoch + 1)

    def _search(self, run: Run) -> None:
        """Epochs until a bound, a stop reason or a person's stop/abort."""
        from refactory_dsh.control import PERSON_ABORT, PERSON_STOP

        while True:
            action = self._apply_control()
            if action == "stop":
                run.stop(PERSON_STOP)
                return
            if action == "abort":
                run.stop(PERSON_ABORT)
                return
            reason = self.should_stop(run)
            if reason:
                run.stop(reason)
                return
            if not self.epoch_step(run):
                return

    def _apply_control(self) -> str | None:
        """Honor what another process asked for, at the boundary.

        A pause blocks here until the request changes, so a person can hold a search
        between generations without killing it. The poll interval is configuration
        only so a test does not have to wait a second for each step.

        The population acts -- keep, reject, adopt -- are honored here too and then
        consumed, because this is the only place a request is safe (never inside an
        evaluation) and because one act is one act: a boundary that adopted the same
        winner every epoch would be a bug that looks like enthusiasm.
        """
        from refactory_dsh.control import Control, ONE_SHOT

        control = Control(self.root)
        paused_budget = None
        while True:
            request = control.read_request()
            action = str(request["action"]) if request is not None else ""
            if action != "pause" and paused_budget is not None:
                paused_budget.resume()
                paused_budget = None
            if request is None:
                return None
            if action == "pause":
                # Only the allocation's owner can stop its clock: a nested search
                # may share resources with enclosing work that is still running.
                if self.budget and self._owns_resource_budget and paused_budget is None:
                    self.budget.pause()
                    paused_budget = self.budget
                self._progress("paused")
                time.sleep(max(0.01, float(self.config.control_poll_s)))
                continue
            if action == "resume":
                # The pause it released is over; clearing keeps "absent means run"
                # the only reading of the file.
                control.clear()
                return None
            if action in ("stop", "abort"):
                self._progress("control", action=action)
                return action
            outcome = self._honor(request)
            if action in ONE_SHOT:
                control.clear()
            self._progress("control", **outcome)
            return None

    def _honor(self, request: dict[str, Any]) -> dict[str, Any]:
        """Carry out one population act, and say what it did.

        Every outcome is a fact rather than an exception. A run that dies because a
        person asked it to keep a candidate they mistyped has turned their control
        into a way to lose the search, and the file the request travels in has no
        way to say "that id was wrong" other than the journal.
        """
        action = str(request.get("action") or "")
        target = str(request.get("target") or "")
        lineage = bool(request.get("lineage"))
        known = {candidate.id for candidate in self.population}
        from refactory_dsh.control import request_identity

        outcome: dict[str, Any] = {"action": action, "request": request_identity(request)}
        if request.get("recovered"):
            outcome.update(recovered=True, requested_at=request.get("at"), status="applied")
        if target:
            outcome["target"] = target
        if lineage:
            outcome["lineage"] = True

        if action not in ("keep", "reject"):
            return self._adopt_now(str(request.get("as") or ""), outcome)

        targets = self._lineage_ids(target) if lineage else [target]
        outcome["targets"] = targets
        unknown = [candidate_id for candidate_id in targets if candidate_id not in known]
        applied: list[str] = []
        if action == "reject":
            for candidate_id in targets:
                if candidate_id in known and candidate_id not in self.rejected:
                    self.rejected.append(candidate_id)
                    applied.append(candidate_id)
                if candidate_id in self.kept:
                    self.kept.remove(candidate_id)
        else:
            # A keep is also the undo of a reject: a candidate is in and protected,
            # or out, and two flags saying both would be a state no reader can act on.
            for candidate_id in targets:
                if candidate_id in self.rejected:
                    self.rejected.remove(candidate_id)
                if candidate_id in known and candidate_id not in self.kept:
                    self.kept.append(candidate_id)
                    applied.append(candidate_id)

        outcome["applied"] = applied
        if unknown:
            outcome["unknown"] = unknown
        if applied and self.config.val_gate and self._custom_strategy is None:
            self._recompute_gate(outcome)
        self._journal("control", **outcome, kept=list(self.kept), rejected=list(self.rejected))
        self._write_state()
        return outcome

    def _recompute_gate(self, outcome: dict[str, Any]) -> None:
        """Recompute best from the shared eligible set.  Current changes only when
        the current candidate was rejected (fall to best) or when a keep restores
        the candidate a reject displaced from current."""
        gate = self._gate()
        if self.selection_mode() == "pool":
            judged = set(self._gate_accepted) | set(self._gate_rejected)
        else:
            judged = set(self._gate_accepted)
        order = {c.id: i for i, c in enumerate(self.population)}
        records = getattr(self, "_train_item_records", {})
        eligible = [c for c in self.population
                    if c.id in judged and c.id not in self.rejected
                    and c.id in gate.cache and gate.eligible(c)]
        old_current = gate.current_id
        if eligible:
            best = min(eligible, key=lambda c: _candidate_rank_key(
                c, order[c.id], records.get(c.id), val_score=gate.cache[c.id]))
            gate.best_id, gate.best_score = best.id, gate.cache[best.id]
            eligible_ids = {c.id for c in eligible}
            if old_current not in eligible_ids:
                self._displaced_current_id = old_current
                gate.current_id, gate.current_score = best.id, gate.cache[best.id]
            else:
                displaced = getattr(self, "_displaced_current_id", None)
                if displaced is not None and displaced in eligible_ids:
                    gate.current_id = displaced
                    gate.current_score = gate.cache[displaced]
                    self._displaced_current_id = None
        else:
            gate.best_id = gate.current_id = None
            gate.best_score = gate.current_score = 0.0
            self._displaced_current_id = None
        outcome["gate_best"] = gate.best_id
        outcome["gate_current"] = gate.current_id
        self._store_gate_state()
        self._save_strategy_state()

    def _lineage_ids(self, target: str) -> list[str]:
        """The candidate and every descendant of it, in population order.

        "Stop spending budget around this branch" means the branch: rejecting one
        point while its descendants keep proposing from it is not what a person who
        read the lineage asked for.
        """
        children: dict[str, list[str]] = {}
        for candidate in self.population:
            if candidate.parent:
                children.setdefault(candidate.parent, []).append(candidate.id)
        found = [target]
        queue = [target]
        while queue:
            for child in children.get(queue.pop(0), ()):
                if child not in found:
                    found.append(child)
                    queue.append(child)
        return found

    def _adopt_now(self, as_name: str, outcome: dict[str, Any]) -> dict[str, Any]:
        """Write the current winner as a package, without ending the search.

        The winner is read from the journal the run is writing right now, which is
        the only artifact that carries a candidate's *state*, so this works while the
        run is live. An explicit live adoption audits that winner first; ordinary
        search evaluations remain training-only. A refusal is recorded as an event:
        adopting never overwrites, and
        a second adopt is a person's mistake rather than a reason to lose the search.
        """
        from refactory_dsh.adopt import adopt as adopt_winner

        # The identifier's package part, not `self.package`: that is the loaded
        # `Package` object, and its `str()` is a dataclass repr -- which became a
        # default name the filesystem refused with "File name too long" the first
        # time the panel adopted without naming a package.
        name = as_name or f"{self.mode_id.split('/', 1)[0]}_adopted"
        outcome["as"] = name
        try:
            self.audit_holdout()
            written = adopt_winner(
                self.root, as_name=name, project=self.project, mode=self.mode_id
            )
            outcome.update(
                package=written["package"],
                mode=written["mode"],
                candidate=written["candidate"],
                score=written["score"],
                package_root=written["package_root"],
            )
        except Exception as exc:  # a refusal is a fact, not the end of the run
            outcome["error"] = f"{type(exc).__name__}: {exc}"
        self.adoptions.append(outcome)
        self._journal("control", **outcome, kept=list(self.kept), rejected=list(self.rejected))
        self._write_state()
        return outcome

    def should_stop(self, run: Run) -> str | None:
        """A reason to stop before the bound, or ``None``. The bound is the default."""
        if run.stopped:
            return run.stopped
        if self.budget:
            from refactory_dsh.budgets import BudgetExhausted
            try:
                self.budget.checkpoint("work" if self._owns_resource_budget else None)
            except BudgetExhausted as exc:
                return str(exc)
        # A resumed completed epoch must not buy another proposal round. An
        # interrupted open epoch may still finish its bookkeeping at this limit.
        if not self._epoch_open and self.config.val_gate:
            early = self._early_stop_reason()
            if early:
                return early
        if not self._epoch_open and self.epoch >= self.config.epochs:
            return "epochs"
        if not self._epoch_open and self.evaluations >= self.config.max_evaluations:
            return "max_evaluations"
        return None

    def accepts(self, run: Run, candidate: Candidate) -> bool:
        """Whether a validated candidate is kept. A loser can still be archived."""
        return True

    def update(self, run: Run, candidate: Candidate) -> None:
        """Record a kept candidate. This is where an archive lives."""
        self.archive.add(candidate) if hasattr(self, "archive") else None

    def on_epoch_end(self, run: Run) -> None:
        """Called once per iteration, after the scheduler."""

    def open_epoch(self) -> None:
        """Open the epoch the following steps belong to. Idempotent.

        Public because the eight steps are also the nodes of a graph: an executor
        that runs one node per process has to open the epoch in the node that
        begins it, and reaching for the flag would make the graph depend on private
        state instead of on this method.
        """
        if self._epoch_open:
            return
        self.epoch += 1
        self._journal("epoch_open", epoch=self.epoch)
        self._epoch_open = True

    def close_epoch(self) -> None:
        """Close the epoch, so the next step opens the next one."""
        self._epoch_open = False
        self._journal("epoch_end", epoch=self.epoch)

    def strategy_state_dict(self) -> dict[str, Any]:
        if self._custom_strategy is not None:
            return self._custom_strategy.strategy_state_dict()
        return super().strategy_state_dict()

    def load_strategy_state(self, state: dict[str, Any]) -> None:
        if self._custom_strategy is not None:
            return self._custom_strategy.load_strategy_state(state)
        super().load_strategy_state(state)
        self._val_gate = None  # rebuilt from the restored state by _gate()

    def _gate(self) -> ValidationGate:
        """The default loop's validation gate, restored from the strategy state.

        Its state, with the ids it accepted and rejected, is the ``val_gate`` entry of
        the loop's strategy state, journaled after every decision.
        """
        if self._val_gate is None:
            saved = dict(self._strategy_state.get("val_gate") or {})
            gate = ValidationGate(seed=self.config.seed)
            gate.load_state_dict(saved)
            self._gate_accepted = list(saved.get("accepted") or [])
            self._gate_rejected = list(saved.get("rejected") or [])
            self._gate_rounds = [list(r) for r in saved.get("rounds") or []]
            self._displaced_current_id = saved.get("displaced_current_id")
            self._val_gate = gate
        return self._val_gate

    def _selector(self) -> _Selector:
        return _SELECTORS.get(self.selection_mode(), _ValGatedSelector())

    def _gate_population(self, run: Run) -> None:
        """Judge each candidate evaluated on train that the gate has not judged.

        Delegates prefetching, seed start, round decisions and parent selection
        to the pluggable ``_Selector`` for the current ``selection_mode``.
        """
        gate = self._gate()
        selector = self._selector()
        judged = set(self._gate_accepted) | set(self._gate_rejected)
        pending = [c for c in self.population if c.evaluated and c.id not in judged]
        cached = len(gate.cache)
        selector.prefetch(self, run, gate, pending)
        if len(gate.cache) != cached:
            self._store_gate_state()
            self._save_strategy_state()
        if pending and gate.best_id is None:
            try:
                selector.start(self, run, gate, pending[0])
            except OuterLoopError as error:
                run.log(f"val gate stopped: {error}")
                return
            self._strategy_state["gate_start_epoch"] = self.epoch
            self._gate_accepted.append(pending[0].id)
            self._gate_rounds.append([pending[0].id])
            self._store_gate_state()
            self._save_strategy_state()
            pending = pending[1:]
        if not pending:
            return
        try:
            accepted, rejected = selector.round(self, run, gate, pending)
        except OuterLoopError as error:
            run.log(f"val gate stopped: {error}")
            return
        decided = {c.id for c in accepted} | {c.id for c in rejected}
        for candidate in pending:
            if candidate.id in decided:
                (self._gate_accepted if candidate in accepted else self._gate_rejected).append(
                    candidate.id)
        if decided:
            self._gate_rounds.append([c.id for c in pending if c.id in decided])
        self._store_gate_state()
        self._save_strategy_state()

    def _journaled_val(self, run: Run, gate: ValidationGate, candidate: Candidate) -> None:
        """Under ``checkpoint``, a val score the journal already holds for ``candidate``
        (rolled out beside its train run, or a run killed after the rollout and before
        the decision) goes into the gate's cache, so it is not rolled out again. A
        rollout beside the train run that a budget stopped in this process is the
        refused rollout: ``BudgetStopped``, as the gate's own rollout would raise."""
        if candidate.id in gate.cache:
            return
        stopped = self._val_stopped_beside.pop(candidate.id, None)
        if stopped is not None:
            raise BudgetStopped(stopped, reason=self.bound or stopped)
        held = [s for s in (self._part_results.get(candidate.id) or {}).get(task_module.VAL) or ()
                if not s.get("budget_stopped")]
        if held:
            gate.cache[candidate.id] = gate.val_score(run, candidate)

    def _prefetch_val(self, run: Run, gate: ValidationGate, pending: Sequence[Candidate]) -> None:
        """Roll the candidates the gate will judge out on val concurrently
        (``ValidationGate.prefetch``), so the in-order decisions read cached scores.
        Each val rollout depends only on its candidate and the run's seed, so the
        scores are the ones the decisions would have rolled.

        All eligible candidates go into one prefetch call: a slot freed by one
        candidate's item is immediately available to any other.  With
        ``max_rollouts`` only rollouts whose budget fits are started; whatever the
        batch leaves is rolled out by the decisions, one at a time.
        """
        manifest = self._parts_manifest or {}
        each = len(manifest.get(task_module.VAL) or ())
        todo = [c for c in pending if c.id not in gate.cache]
        while len(todo) > 1:
            size = self._batch_runnable_count(len(todo), each)
            if size < 2 or (self.config.max_rollouts is not None
                            and self.rollouts >= self.config.max_rollouts):
                return
            wave, todo = todo[:size], todo[size:]
            gate.prefetch(run, wave)
            if any(c.id not in gate.cache for c in wave):
                return

    def _val_mean(self, candidate_id: str) -> float | None:
        """Mean of a candidate's non-budget-stopped val occasion scores, for reporting
        (`_val_occasion_mean`). Selection still uses the gate's own comparisons,
        unchanged."""
        return _val_occasion_mean(
            (self._part_results.get(candidate_id) or {}).get(task_module.VAL) or ()
        )

    def reported_val(self, candidate_id: str | None, fallback: float | None) -> float | None:
        """The val score the report and the run's events give for ``candidate_id``:
        under ``paired``, which re-scores the incumbent on val, the mean of its
        measurements; otherwise (or with none recorded) ``fallback``, the gate's
        own score. One function, so every reported figure for the best agrees."""
        if candidate_id is None or self.selection_mode() != "paired":
            return fallback
        mean = self._val_mean(candidate_id)
        return fallback if mean is None else mean

    def best_score_fields(self, winner: Candidate) -> dict[str, Any]:
        """The report's ``best_score`` for ``winner``: with ``val_gate`` its val score,
        said so, with its train score (none when its train run failed) beside it;
        otherwise its train score, as before."""
        if not self.config.val_gate or self._custom_strategy is not None:
            return {"best_score": winner.score}
        gate = self._gate()
        val = self.reported_val(winner.id, gate.cache.get(
            winner.id, gate.best_score if winner.id == gate.best_id else None))
        return {"best_score": val, "best_score_basis": "val: the validation gate's score",
                "best_train_score": winner.score}

    def _gated_parents(self) -> list[Candidate]:
        """The parents under ``val_gate``, delegated to the current selector."""
        return self._selector().parents(self, self._gate())

    def _population_policy(self) -> bool:
        """Whether this run's parents are picked by a population policy (the optimizer
        itself, or its parent picker), which gets every judged candidate."""
        policy = getattr(self.optimizer, "picker", self.optimizer)
        return bool(getattr(policy, "population", False))

    def selection_mode(self) -> str:
        """How the validation average selects in this run (``LoopConfig.selection``):
        ``checkpoint``, ``single``, ``pool`` or ``paired`` under the default loop's
        ``val_gate``; empty without it (train scores select) or with a custom strategy
        (which keeps its own gate). An explicit setting wins; then the one the run's
        gate state recorded (so a reader that rebuilds a finished run as a plain
        ``Loop`` reads the run's own rule); then ``default_selection``."""
        if not self.config.val_gate or self._custom_strategy is not None:
            return ""
        if self.config.selection:
            return self.config.selection
        stored = (self._strategy_state.get("val_gate") or {}).get("selection")
        if stored in ("single", "pool", "checkpoint", "paired"):
            return str(stored)
        return self._default_selection

    def _pool(self) -> list[Candidate]:
        """The pool under ``selection`` ``pool``: the judged candidates with the
        ``pool_size`` best val scores, plus any tied with the last of them, minus what a
        person rejected. Ranked by val score, a tie by the higher train score (a failed
        train run lowest), then the earlier candidate; the incumbent (the gate's current
        candidate) is first, since it changes only on a strictly higher val score.

        Rebuilt from the gate's cache each time it is read: a val score never changes,
        so the pool is the same set a pool updated round by round would hold, and a
        resumed run holds it again without storing it.
        """
        gate = self._gate()
        ranked = self._top(self._judged_ranked())
        incumbent = next((c for c in ranked if c.id == gate.current_id), None)
        if incumbent is not None:
            ranked = [incumbent] + [c for c in ranked if c is not incumbent]
        return ranked

    def _top(self, ranked: list[Candidate]) -> list[Candidate]:
        """``ranked`` (best val first) cut to the pool: the ``pool_size`` best val
        scores, plus any tied with the last of them."""
        gate = self._gate()
        size = max(1, int(self.config.pool_size))

        def cut(members: list[Candidate], room: int) -> list[Candidate]:
            if room <= 0:
                return []
            if len(members) > room:
                edge = gate.cache[members[room - 1].id]
                members = [c for c in members if gate.cache[c.id] >= edge]
            return members

        # A candidate over a limit takes a place only one within the limits leaves free.
        within = [c for c in ranked if feasible(c)]
        over = [c for c in ranked if not feasible(c)]
        return cut(within, size) + cut(over, size - len(within))

    def _pool_entered(self) -> set[str]:
        """The judged candidates that were in the pool after the gating that judged them.

        A val score never changes and later gatings only add candidates, so a candidate
        out of the pool now either entered it then and was pushed out since (``left
        pool``) or never entered it. Rebuilt gating by gating from the gate's cache and
        the ids each gating judged (``rounds`` in the gate state). Every judged
        candidate counts, one a person rejected later included: it held its place when
        the others were judged, so a later rejection does not turn them into ``left
        pool``. A run recorded before ``rounds`` existed groups by proposal epoch.
        """
        gate = self._gate()
        key = (len(self.population), len(self._gate_accepted), len(self._gate_rejected),
               len(gate.cache), len(self._gate_rounds), int(self.config.pool_size))
        cached = getattr(self, "_pool_entered_memo", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        judged = set(self._gate_accepted) | set(self._gate_rejected)
        by_id = {c.id: c for c in self.population}
        order = {c.id: index for index, c in enumerate(self.population)}
        rounds = [[cid for cid in r if cid in by_id and cid in gate.cache]
                  for r in self._gate_rounds]
        if not self._gate_rounds:
            members = [c for c in self._evaluated() if c.id in judged and c.id in gate.cache]
            rounds, last = [], object()
            for candidate in members:
                epoch = (self.proposals.get(candidate.id) or {}).get("epoch")
                if rounds and epoch is not None and epoch == last:
                    rounds[-1].append(candidate.id)
                else:
                    rounds.append([candidate.id])
                last = epoch
        entered: set[str] = set()
        seen: list[Candidate] = []
        records = getattr(self, "_train_item_records", {})
        for ids in rounds:
            seen.extend(by_id[cid] for cid in ids)
            top = {c.id for c in self._top(sorted(
                seen, key=lambda c: _candidate_rank_key(
                    c, order[c.id], records.get(c.id),
                    val_score=gate.cache[c.id])))}
            entered |= {cid for cid in ids if cid in top}
        self._pool_entered_memo = (key, entered)
        return entered

    def _judged_ranked(self) -> list[Candidate]:
        """Every judged candidate a person has not rejected (each has a val score),
        ranked as the pool ranks: val score, a tie by train score (a failed train run
        lowest), speed, cost, then the earlier; the incumbent first."""
        gate = self._gate()
        judged = set(self._gate_accepted) | set(self._gate_rejected)
        order = {c.id: index for index, c in enumerate(self.population)}
        records = getattr(self, "_train_item_records", {})
        ranked = sorted(
            (c for c in self._evaluated()
             if c.id in judged and c.id in gate.cache and c.id not in self.rejected),
            key=lambda c: _candidate_rank_key(
                c, order[c.id], records.get(c.id),
                val_score=gate.cache[c.id]))
        incumbent = next((c for c in ranked if c.id == gate.current_id), None)
        if incumbent is not None:
            ranked = [incumbent] + [c for c in ranked if c is not incumbent]
        return ranked

    def _incumbent_id(self) -> str | None:
        """The candidate a parent counts as "the incumbent" for (``selection`` report):
        the gate's current candidate under ``val_gate``, else the train leader."""
        if self.config.val_gate and self._custom_strategy is None:
            return self._gate().current_id
        board = self.leaderboard(1)
        return board[0].id if board else None

    def _store_gate_state(self) -> None:
        """Put the gate's state and decisions in the strategy state (not journaled)."""
        displaced = getattr(self, "_displaced_current_id", None)
        self._strategy_state["val_gate"] = {
            **self._gate().state_dict(),
            "accepted": list(self._gate_accepted), "rejected": list(self._gate_rejected),
            "rounds": [list(r) for r in self._gate_rounds],
            # Which rule ranked the winner, so adopt names the one the report names.
            "selection": self.selection_mode(), "pool_size": int(self.config.pool_size),
            **({"displaced_current_id": displaced} if displaced is not None else {}),
        }

    # ── val_gate: SkillOpt's early stop and post-training evaluation ────────

    def _count_stale_epoch(self) -> None:
        """SkillOpt's stale-epoch count, once per epoch after its gating: an epoch
        whose gating did not raise the best val score above the best seen so far is
        stale; one that did resets the count.

        The epoch that started the gate gated the starting population, which is
        SkillOpt's initial val score: it sets the best the count measures from and
        is not counted. Each later epoch gates the batch the one before proposed,
        so it is counted as SkillOpt counts the epoch that proposed that batch.
        """
        if not (self.config.early_stop_patience or self.config.early_stop_at_full_val):
            return
        state = self._strategy_state
        if state.get("stale_counted_epoch") == self.epoch:
            return
        gate = self._gate()
        state["stale_counted_epoch"] = self.epoch
        if state.get("gate_start_epoch", self.epoch) == self.epoch:
            state["early_stop_best"] = gate.best_score
            return
        best = float(state.get("early_stop_best", gate.best_score))
        if gate.best_score > best + 1e-9:
            state["early_stop_best"] = gate.best_score
            state["stale_epochs"] = 0
        else:
            state["stale_epochs"] = int(state.get("stale_epochs", 0)) + 1

    def _early_stop_reason(self) -> str:
        """SkillOpt's early stop: ``perfect_val`` once the best val score is 1.0 (with
        ``early_stop_at_full_val``), ``patience_exhausted`` after
        ``early_stop_patience`` stale epochs in a row; empty otherwise.

        Checked only once an epoch that gated a proposed batch has been counted, as
        SkillOpt checks at an epoch's end: a seed already at 1.0 on val still gets
        one batch proposed and gated."""
        state = self._strategy_state
        counted = state.get("stale_counted_epoch")
        if counted is None or counted == state.get("gate_start_epoch"):
            return ""
        if self.config.early_stop_at_full_val and self._gate().best_score >= 1.0 - 1e-9:
            return "perfect_val"
        patience = self.config.early_stop_patience
        if patience > 0 and int(state.get("stale_epochs", 0)) >= patience:
            return "patience_exhausted"
        return ""

    def _final(self) -> FinalEvaluation:
        """The post-training evaluation, restored from the strategy state."""
        final = FinalEvaluation(
            record=lambda step_type, **fields: self._journal(
                "final_evaluation", step_type=step_type, **fields),
            label="default loop",
            test_passes=getattr(self.config, "test_passes", 1),
        )
        final.load_state_dict(self._strategy_state.get("final_evaluation") or {})
        return final

    def _finish_gated_search(self, run: Run) -> None:
        """What SkillOpt does once training ends normally, under ``val_gate``.

        The last epoch's proposals are evaluated on train and gated, so a run of N
        epochs gates every batch it proposed. Then, with a test part,
        ``FinalEvaluation`` runs: the final candidate's val check, then the seed,
        the best and the final candidate on test with the run seed. Each phase is
        saved, so a resumed run continues where it stopped; a search resumed with
        more epochs evaluates again. A search stopped by a time or token budget that
        held a validation reserve back (``validation_reserve_s``/``_tokens``) leaves
        its last proposals unscored and runs the final evaluation on the reserve.
        A spent search budget (``max_rollouts``, ``max_evaluations``) ends the search
        and runs the final evaluation, outside those caps (``Run.final_scoring``).
        A person's stop (``control.PERSON_STOP``) ends the search and runs the
        final evaluation; a person's abort (``control.PERSON_ABORT``) skips it.
        A search that ended any other way is not scored further, and the evaluation
        records why it was skipped.
        """
        from refactory_dsh.budgets import RESERVE_RETAINED
        from refactory_dsh.control import PERSON_STOP

        ended = self._ended(run)
        reserved = ended.endswith(RESERVE_RETAINED)
        person_stop = ended == PERSON_STOP
        state = self._strategy_state
        if (state.get("final_evaluation") or {}).get("search_epoch") != self.epoch:
            state.pop("final_evaluation", None)
        final = self._final()

        def save() -> None:
            self._store_gate_state()
            state["final_evaluation"] = {**final.state_dict(), "search_epoch": self.epoch}
            self._save_strategy_state()

        if final.result.get("status") == "done":
            return
        if (ended not in self._TRAINED + self.normal_ends + self._SEARCH_BUDGET_ENDS
                and not reserved and not person_stop):
            final.result = {"status": "skipped",
                            "reason": f"the search did not finish: it ended on {ended!r}"}
            save()
            return
        # The last batch is scored on train and then gated. Which search epoch it is
        # open for is saved before it starts, so a run killed between its train scores
        # and its gate still gates it when it goes on.
        if (self._unevaluated() or state.get("last_batch_open") == self.epoch) and not reserved:
            if state.get("last_batch_open") != self.epoch:
                state["last_batch_open"] = self.epoch
                self._save_strategy_state()
            if self._unevaluated():
                self.forward(epoch=self.epoch + 1)
            self._gate_population(run)
            # The last batch's scores and gate decisions, which no later epoch's
            # scheduler writes: without this state.json shows them "not gated".
            self._write_state()
            state.pop("last_batch_open", None)
            self._save_strategy_state()
        if not run.has_part(task_module.TEST):
            final.skip(run, run.empty_part_reason(task_module.TEST), save)
            return
        if not getattr(self.config, "final_test", True):
            final.skip(run, "final_test is off: only the experiment's final winner is "
                       "scored on test (rescore --part test)", save)
            return
        self._reuse_final_selection(final, save)
        final.run(run, self._gate(), seed=self.config.seed, save=save)

    def _reuse_final_selection(self, final: FinalEvaluation, save: Any) -> None:
        """Under ``checkpoint`` the final candidate is a checkpoint, already scored on
        val once: ``final_selection`` takes that score from the gate's cache rather than
        a second rollout (``FinalEvaluation`` would roll it again when it is not the
        best)."""
        gate = self._gate()
        if (self.selection_mode() != "checkpoint" or final.completed
                or gate.current_id not in gate.cache):
            return
        score = gate.cache[gate.current_id]
        final.result = {"status": "running", "final_selection": score}
        final.record("final_selection_eval", action="reused", score=score,
                     best_score=gate.best_score)
        final.completed.add("final_selection")
        save()

    def final_evaluation(self) -> dict[str, Any]:
        """The post-training evaluation's figures, for the report (``val_gate``)."""
        result = self._final().result
        if not result and self.bound:
            # The search stopped before the gated search could finish (a spent budget
            # raised out of a measurement).
            result = {"status": "skipped",
                      "reason": f"the search did not finish: it ended on {self.bound!r}"}
        gate = self._gate()
        report: dict[str, Any] = {
            "best_selection": (self.reported_val(gate.best_id, gate.best_score)
                               if gate.best_id else None),
            "test_eval": result.get("status") or "not_run",
        }
        if result.get("reason"):
            report["test_eval_reason"] = result["reason"]
        for key in ("final_selection", "baseline_test", "best_test", "final_test",
                    "best_test_delta", "final_test_delta"):
            report[key] = result.get(key)
        # The final candidate reused the best's val score (FinalEvaluation): report it
        # the same way as the best's, so the two figures agree.
        if (report["final_selection"] is not None and gate.best_id is not None
                and gate.current_id == gate.best_id):
            report["final_selection"] = self.reported_val(gate.best_id,
                                                          report["final_selection"])
        # A delta taken on the items both were scored on (a harness incident left one
        # out): the raw delta and the items left out, beside it.
        for key in ("best_test_delta", "final_test_delta"):
            for extra in (f"{key}_raw", f"{key}_left_out"):
                if extra in result:
                    report[extra] = result[extra]
        if result.get("test_statistics"):
            report["test_statistics"] = result["test_statistics"]
        return report

    def _save_strategy_state(self) -> None:
        """Journal the strategy's current state unconditionally.

        Called after close_epoch and by run.save_strategy_state(). Journals
        even when empty, because skipping empty dicts would let a resume
        restore a stale non-empty state from an earlier epoch.
        """
        strategy_state = self.strategy_state_dict()
        self._journal("strategy_state", state=strategy_state)

    def epoch_step(self, run: Run | None = None) -> bool:
        """One iteration, and whether there is another.

        The epoch is opened here and closed by the scheduler, and both are journaled.
        A run that died inside an iteration therefore resumes *into* it rather than
        opening it again, which would count the same epoch twice.
        """
        cut_off = self._epoch_open  # the journal holds it as open: a stop cut it off
        self.open_epoch()
        if cut_off:
            self._withdraw_cut_off_round()
        evaluated = self.forward()
        early = ""
        before = (len(self._gate_accepted), len(self._gate_rejected))
        if self.config.val_gate:
            self._gate_population(run or Run(_loop=self))
            # What this epoch's gating decided, for the epoch's progress line.
            self._epoch_gate = {"kept": len(self._gate_accepted) - before[0],
                                "rejected": len(self._gate_rejected) - before[1],
                                **({"selection": "checkpoint"}
                                   if self.selection_mode() == "checkpoint" else {})}
            # SkillOpt's early stop, checked right after the epoch's gating so a
            # stopping run proposes nothing it will not score.
            self._count_stale_epoch()
            early = self._early_stop_reason()
        self.loss_step()
        self.backward()
        self._pre_propose(run or Run(_loop=self))
        candidates: list[Candidate] = []
        rejections: list[Rejection] = []
        if not early:
            candidates, rejections = self.optimizer_step(run)
            kept = self.step([c for c in candidates if self.accepts(run, c)], run=run)
            for candidate in kept:
                self.update(run, candidate)
        refused = [r for r in rejections if not r.repaired]
        another = self.scheduler(
            evaluated=evaluated, proposed=len(candidates) + len(refused),
            accepted=len(candidates), refused=len(refused),
        )
        if early:
            # A budget a measurement found spent stays the reason (the scheduler kept
            # it); an early stop replaces only the epoch bound.
            if self.bound in ("", "epochs"):
                self.bound = early
                self._journal("bound", bound=early)
            another = False
        self.on_epoch_end(run)
        self.close_epoch()
        self._save_strategy_state()
        return another

    def _pre_propose(self, run: Run) -> None:
        """Hook for strategies to set their decision after evidence is available.

        Called after ``forward`` and ``_gate_population`` have updated the
        evidence, and before ``optimizer_step`` reads it. The base class does
        nothing; a strategy that decides from val scores overrides this."""
