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
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

if TYPE_CHECKING:
    from refactory_dsh.nn.mode import RunResult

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
    BudgetStopped, EvalRequest, FinalEvaluation, OuterLoop, OuterLoopError, Run, ValidationGate, train_batch_seed,
)
from refactory_dsh.paths import project_for_nodes, project_root
from refactory_dsh.workers import StepRoutes

from refactory_dsh.loop.config import EpochSummary, NOT_APPLIED, NO_VALIDATION, _item_sources, _train_key
from refactory_dsh.loop.report import _codes, _edit_record, _yield

#: How often the heartbeat fires while the optimizer is proposing (seconds).
#: Tests patch this to a short value.
HEARTBEAT_INTERVAL_S: float = 120.0


def record_refusals(loop: Any, before: int) -> list[Rejection]:
    """Keep and journal the refusals ``loop`` made since its ``rejections`` held
    ``before`` of them (one ``install``), so a resumed run and a later run's
    ``memory_from`` read them; returns them. A function, not a method: it needs only
    the loop's ``rejections``, ``_round_refusals``, ``epoch`` and ``_journal``."""
    rejections = loop.rejections[before:]
    loop._round_refusals.setdefault(loop.epoch, []).extend(rejections)  # noqa: SLF001
    for rejection in rejections:
        loop._journal(  # noqa: SLF001
            "rejection",
            attempt=rejection.attempt,
            edit=rejection.edit,
            reasons=rejection.reasons,
            epoch=loop.epoch,
            **({"repaired": rejection.repaired} if rejection.repaired else {}),
            **({"dropped": rejection.dropped} if rejection.dropped else {}),
        )
    return rejections


class _ProposeMixin:

    def _proposer_model_name(self) -> str:
        """The model the optimizer's calls are routed to, via the loop's public client."""
        route_for = getattr(self.model, "for_node", None)
        client = route_for("optimizer", role="optimizer") if callable(route_for) else self.model
        route = client.route() if callable(getattr(client, "route", None)) else {}
        return str((route or {}).get("model") or "")

    # ── optimizer ──────────────────────────────────────────────────────────
    def optimizer_step(
        self, run: Run | None = None
    ) -> tuple[list[Candidate], list[Rejection]]:
        """Propose a batch and turn it into candidates, through the overridable steps.

        Going through ``propose`` and ``install`` rather than straight to the
        optimizer is what lets a strategy change one of them and keep the other.
        """
        run = run or Run(_loop=self)
        # The pair a proposer is handed, and why it is the whole population rather
        # than the elite: `describe()` carries a score and the edits that produced
        # it, not the state, so a candidate the loop does not hand over cannot be
        # bred from. Passing only the elite made parent selection impossible inside
        # an optimizer, which is why every SRF method that selects parents had to be
        # a loop instead. Selection is part of "how to search", so the optimizer gets
        # the pool and chooses from it (issue #32).
        parents = [candidate for candidate in self.population if candidate.evaluated]
        if self.config.val_gate:
            parents = self._gated_parents()
        if not parents:
            parents = self.select_parents(self.config.elite)
        if not parents:
            return [], []
        # The parent this step edits, so ProposalContext.item_records carries its
        # records, not board[0]'s (brief ask 5). Recomputed every step: the leader
        # moves between steps, and a parent fixed at the first step would hand every
        # later proposal a stale candidate's records. A strategy may name the parent
        # in strategy_decision; otherwise select_parents(1) -- which respects kept
        # candidates and is overridable -- decides. Kept out of strategy_decision,
        # which reaches the proposal as the strategy's own choice.
        explicit = self.strategy_decision.get("parent")
        # An optimizer that picks its own parent (a parent picker paired with a
        # proposer) picks it here, before the request is built, so the request
        # describes the candidate its proposals are applied to.
        # When the round will be split into per-slot calls, skip the pick here:
        # _propose_per_slot picks per slot, and an extra pick here would waste
        # a picker call and advance the picker's RNG/explore state.
        n = self.batch_size(run)
        will_split = self._split_proposal_calls(n)
        choose = getattr(self.optimizer, "choose_parent", None)
        picked = (None if explicit or will_split or not callable(choose)
                  else choose(
            ProposalContext(epoch=self.epoch, generation=self.generation,
                            mode_name=self.mode_id, elite=int(self.config.elite),
                            val_scores=self._val_scores(),
                            val_item_scores=self._val_item_scores()), parents))
        if explicit:
            self._editing_parent = str(explicit)
        elif picked is not None:
            self._editing_parent = picked.id
        else:
            # A default for the round; _propose_per_slot overrides it per slot.
            selected = self.select_parents(1)
            self._editing_parent = selected[0].id if selected else None
        self._refresh_edited_records()
        # A retry's wait inside an optimizer call ends early on a person's stop.
        try:
            self.optimizer.stop_check = self._stop_requested
        except AttributeError:  # an optimizer that takes no attribute keeps plain waits
            pass
        self._memory_pass()
        before = len(self.rejections)
        self._levels_wanted, self._levels_done = self._round_levels(), []
        self._proposal_attempt = 0
        uses_model = getattr(self.optimizer, "uses_model", False)
        if uses_model:
            model_name = self._proposer_model_name()
            self._progress("proposing", model=model_name, batch_size=n,
                           runs_root=str(self.config.runs_root))
        heartbeat_stop = threading.Event()
        heartbeat_start = time.monotonic()
        def _heartbeat() -> None:
            while not heartbeat_stop.wait(HEARTBEAT_INTERVAL_S):
                elapsed = int(time.monotonic() - heartbeat_start)
                self._progress("proposing_heartbeat", elapsed_s=elapsed)
        heartbeat_thread: threading.Thread | None = None
        if uses_model:
            heartbeat_thread = threading.Thread(target=_heartbeat, daemon=True)
            heartbeat_thread.start()
        try:
            proposals = self.propose(run, parents, n)
        finally:
            heartbeat_stop.set()
            if heartbeat_thread is not None:
                heartbeat_thread.join(timeout=5)
        candidates = self.install(run, proposals, parents)
        rejections = record_refusals(self, before)
        known = {c.id: c for c in (*self.population, *parents)}
        for candidate in candidates:
            self._journal_candidate(candidate)
            notes = self._proposal_notes.get(candidate.id) or {}
            parent = known.get(candidate.parent or "")
            record = self.proposals.setdefault(candidate.id, {
                "id": candidate.id,
                "parent": candidate.parent,
                # Every edit its proposal applied: one, or a compound proposal's list.
                "edits": candidate.own_edits(),
                "rationale": str(notes.get("rationale") or ""),
                "prediction": str(notes.get("prediction") or ""),
                "confidence": float(notes.get("confidence") or 0.0),
                # A structural proposal's reasoning (`REASONING_FIELDS`), and which of it
                # was left out (marked, never refused).
                **({"addresses": str(notes["addresses"])} if notes.get("addresses") else {}),
                **({"flow_change": str(notes["flow_change"])} if notes.get("flow_change")
                   else {}),
                **({"reasoning_missing": list(notes["reasoning_missing"])}
                   if notes.get("reasoning_missing") else {}),
                "origin": "optimizer",
                # Its edits counted as the per-proposal cap counts them (`optim.edit_count`).
                "edit_count": self._edit_count(candidate),
                # The mechanical fixes the attempt path made, and what it could not check.
                **({"repairs": list(candidate.repairs)} if candidate.repairs else {}),
                **({"checks": list(candidate.notes)} if candidate.notes else {}),
                # What the edit built: its pipeline view's new and changed lines against
                # its parent's (`nn.pipeline_view`), whatever the prose says.
                **({"wiring": built} if parent is not None
                   and (built := pipeline_view.changed_lines(
                       parent.state, candidate.state, self.protected, self.graders)) else {}),
                **({"repaired_from": list(notes["repaired_from"])}
                   if notes.get("repaired_from") else {}),
                **({"level": notes["level"]} if notes.get("level") else {}),
                "diagnosis": str(notes.get("diagnosis")
                                 or getattr(self.optimizer, "last_diagnosis", "") or ""),
                # The kinds of change its own answer weighed, when it said (optional);
                # never the optimizer's latest, which may be a later retry's.
                **({"considered": str(notes["considered"])} if notes.get("considered")
                   else {}),
                **({"ranker": getattr(self, "_ranker", None) and self._ranker.name}
                   if int(getattr(self.config, "proposal_drafts", 1) or 1) > 1 else {}),
                "epoch": self.epoch,
            })
            # Journaled, so a resumed run still shows the optimizer its own reasoning.
            self._journal("proposal", **record)
        self._write_analysis()
        self._append_rejections(rejections)
        # A proposal a slim repair fixed was refused, then accepted as its fix: counted
        # once, among the accepted, and said as repaired (`optim.repair`).
        repaired = [r for r in rejections if r.repaired]
        still = [r for r in rejections if not r.repaired]
        self._progress(
            "optimizer",
            # This epoch's proposals, every round `install` asked for: each one was either
            # accepted for evaluation or refused, so the three counts add up (dm-265).
            proposed=len(candidates) + len(still),
            accepted=len(candidates),
            refused=len(still),
            repaired=len(repaired),
            repair_calls=self.optimizer.repairs_used(self.epoch)
            if hasattr(self.optimizer, "repairs_used") else 0,
            fixed=sum(1 for c in candidates if c.repairs),
            # Why this epoch's were refused, beside the count it explains.
            epoch_refusal_codes=_codes(still),
            **({"repaired_codes": _codes(repaired)} if repaired else {}),
            # The running tally, so a watcher sees which rule is dominating without
            # opening the run directory. Same derivation as the report's.
            refusal_codes=self._rejection_codes(),
            children=[c.id for c in candidates],
        )
        return candidates, rejections

    def _exam_moved(self, candidate: Candidate) -> str | None:
        """Whether a candidate changed which items it would be graded on.

        The seed names the class of work. A candidate that rebinds a data node's Task
        or source chooses a different exam, and the held-out split is derived from the
        items a candidate actually has, so it would be graded on its own choice. A
        person's route to other items is a run's ``--source``.
        """
        if not self.population:
            return None
        before = _item_sources(self.population[0].state)
        after = _item_sources(candidate.state)
        changed = sorted(
            node for node in set(before) | set(after) if before.get(node) != after.get(node)
        )
        if not changed:
            return None
        return (
            f"E-exam: the candidate changed which items it would be graded on "
            f"({', '.join(changed)}); the class of work is the seed's, and a run points "
            f"a harness at other items with --source"
        )

    # ── item-ownership verification ──────────────────────────────────────

    def _expected_item_ids(self, state: dict[str, Any], part: str) -> tuple[set[str], bool]:
        """The item ids the loop expects a trial to grade, and whether item_scores is declared.

        Computed from the loop root and the seed's state — the loop-owned channel
        the candidate cannot write. Falls back silently when the mode cannot build
        or has no data nodes with items.

        When a loop-level manifest exists, val/test ids are read from it instead
        of calling ``partition().get(part)`` (which is always empty for val/test).
        """
        # When a manifest exists, read the part's ids directly from it.
        listed = task_module.resolve_part_ids(
            [], part, manifest=self._parts_manifest,
        ) if self._parts_manifest is not None else None
        if listed is not None:
            manifest_ids = set(listed)
            # Still need to determine seed_declares_item_scores
            declares = False
            if state:
                try:
                    graph = self.mode_class(state=state).build()
                    for node in graph.nodes.values():
                        if node.kind == "data" and "item_scores" in node.produces:
                            declares = True
                            break
                except Exception:
                    pass
            return manifest_ids, declares

        if not state:
            return set(), False
        try:
            graph = self.mode_class(state=state).build()
        except Exception:
            return set(), False

        from refactory_dsh.nn.executor import full_items

        ids: set[str] = set()
        seed_declares_item_scores = False
        nodes = sorted(
            (node for node in graph.nodes.values() if node.kind == "data"),
            key=lambda node: node.id,
        )
        for node in nodes:
            if "item_scores" in node.produces:
                seed_declares_item_scores = True
            try:
                items = full_items(node, self.root)
            except Exception:
                continue
            if not items:
                continue
            part_ids = task_module.resolve_part_ids(
                items, part, holdout=self.config.holdout)
            if part_ids is not None:
                ids.update(part_ids)
        return ids, seed_declares_item_scores

    def _verify_item_set(
        self,
        expected_ids: set[str],
        seed_declares_item_scores: bool,
        trial_dir: Path,
        part: str,
        result: "RunResult",
    ) -> None:
        """Post-trial check: verify the actually-graded ids match the expected set.

        Three sub-checks:
        1. Subset integrity (backstop): the trial-dir subset.json must match the
           loop's part and holdout.
        2. Skip-loophole closure: when the seed declares item_scores, a trial that
           produces none is refused as E-exam.
        3. Item-set comparison: extra ids are refused; missing ids are refused only
           when they have no recorded per-item failure.
        """
        # 1. Subset integrity backstop
        subset = task_module.read_subset(trial_dir)
        expected_subset = {"part": part, "holdout": self.config.holdout}
        if subset and (subset.get("part") != expected_subset["part"]
                       or subset.get("holdout") != expected_subset["holdout"]):
            result.exit_ok = False
            result.error = (
                f"E-exam: subset.json was tampered with: expected {expected_subset}, "
                f"got {{'part': {subset.get('part')!r}, 'holdout': {subset.get('holdout')!r}}}"
            )
            return

        # 2. Skip-loophole closure
        has_item_scores = result.facts is not None and "item_scores" in result.facts
        item_scores = result.facts.get("item_scores") if has_item_scores else None
        if seed_declares_item_scores and not has_item_scores:
            result.exit_ok = False
            result.error = (
                "E-exam: the seed declares item_scores but the trial produced none; "
                "a trial may not avoid grading by producing no item_scores"
            )
            return

        # 3. Item-set comparison
        if not result.exit_ok or item_scores is None or not expected_ids:
            return

        graded_ids = {str(s["id"]) for s in item_scores if isinstance(s, dict) and "id" in s}

        extra = graded_ids - expected_ids
        if extra:
            result.exit_ok = False
            result.error = (
                f"E-exam: the trial graded ids outside the allowed set: "
                f"{sorted(extra)}"
            )
            return

        missing = expected_ids - graded_ids
        if missing:
            # A missing item that has a recorded per-item failure is accepted
            # (consistent with F4: failed items score 0 and keep their error).
            # A missing item with no failure record is refused.
            if result.error is not None:
                # The run had an error; missing items are attributed to it.
                return
            result.exit_ok = False
            result.error = (
                f"E-exam: expected ids were not graded and have no recorded failure: "
                f"{sorted(missing)}"
            )

    # ── step ───────────────────────────────────────────────────────────────
    def step(
        self, candidates: Sequence[Candidate], run: Run | None = None
    ) -> list[Candidate]:
        """Add offspring that are genuinely new points in the search."""
        known = {candidate.id for candidate in self.population}
        added: list[Candidate] = []
        for candidate in candidates:
            moved = self._exam_moved(candidate)
            if moved is not None:
                self.rejections.append(
                    Rejection(
                        attempt=0,
                        edit=_edit_record(candidate),
                        reasons=[moved],
                    )
                )
                continue
            if candidate.id in known:
                # The optimizer's loop refuses these now, so reaching here means a
                # strategy bypassed it. Record it rather than losing the slot in
                # silence: a batch that tried fewer points than it claimed is a
                # result nobody can trust.
                self.rejections.append(
                    Rejection(
                        attempt=0,
                        edit=_edit_record(candidate),
                        reasons=[
                            f"E-duplicate: the candidate's state already exists as "
                            f"candidate {candidate.id}, so its batch slot was lost"
                        ],
                    )
                )
                continue
            known.add(candidate.id)
            if candidate.parent and self._custom_strategy is None:
                # Whether its parent was the incumbent when it was added, for the
                # report's pool diversity; in the strategy state, so a resume keeps it.
                self._strategy_state.setdefault("parent_from_incumbent", {})[candidate.id] = (
                    candidate.parent == self._incumbent_id())
            self.population.append(candidate)
            added.append(candidate)
        self.generation += 1
        self._journal(
            "step",
            generation=self.generation,
            # Journaled, not derived: the adaptive k depends on it, so a resumed
            # run that guessed it would propose something else.
            refusal_pressure=round(self._refusal_pressure, 6),
        )
        self._write_state()
        self._progress("step", added=len(added), population=len(self.population))
        return added

    # ── scheduler ──────────────────────────────────────────────────────────
    def scheduler(self, *, evaluated: int = 0, proposed: int = 0, accepted: int = 0,
                  refused: int = 0) -> bool:
        """Close the epoch, and say whether there is another.

        The epoch is opened by the loop, not here: a resume has to know which
        iteration it is in, and an epoch that is only counted once it is finished
        cannot say that.
        """
        batch = [c for c in self._evaluated() if c.score is not None]
        scores = [c.score for c in batch if c.exit_ok and c.score is not None]
        summary = EpochSummary(
            epoch=self.epoch,
            evaluated=evaluated,
            best=max(scores) if scores else None,
            mean=(sum(scores) / len(scores)) if scores else None,
            improved=bool(self.loss.get("improved")),
            proposed=proposed,
            accepted=accepted,
            refused=refused,
            population=len(self.population),
            refused_total=sum(1 for r in self.rejections if not r.repaired),
            structural_in_population=sum(1 for c in self.population if c.lineage_is_structural()),
        )
        self.epochs.append(summary)
        self._write_state()

        if self.config.val_gate and self.bound:
            # A budget a measurement found spent is why the run stops; with the
            # validation gate that reason decides whether the run is scored further.
            pass
        elif self.epoch >= self.config.epochs:
            self.bound = "epochs"
        elif self.evaluations >= self.config.max_evaluations:
            self.bound = "evaluations"
        elif self.config.max_rollouts is not None and self.rollouts >= self.config.max_rollouts:
            self.bound = "rollouts"
        if self.bound:
            # Journaled, not derived: the report states what bound the run, and a
            # run whose steps are separate processes reads that from the log.
            self._journal("bound", bound=self.bound)
        gate_fields: dict[str, Any] = {}
        if self.config.val_gate and self._custom_strategy is None:
            # A person reads this line: say what the gate decided, with its val scores,
            # rather than a train-score "improved" the gate may have rejected.
            gate = self._gate()
            gate_fields = {"gate": dict(getattr(self, "_epoch_gate", {}) or {}),
                           "val_best": gate.best_score if gate.best_id else None,
                           "val_current": gate.current_score if gate.current_id else None}
        self._progress(
            "scheduler",
            epoch=self.epoch,
            best=summary.best,
            mean=summary.mean,
            improved=summary.improved,
            proposed=proposed,
            accepted=accepted,
            bound=self.bound,
            another=not self.bound,
            **gate_fields,
        )
        return not self.bound

    # ── the loop ───────────────────────────────────────────────────────────
    # ── the steps a strategy may override ──────────────────────────────────
    def select_parents(self, n: int, *, by: str = "score") -> list[Candidate]:
        """The candidates a proposal is made against. Overridable, not fixed.

        Falls back to the population when nothing has been scored yet: a strategy
        that asks for parents before the first epoch must get the seed, not an empty
        list, or the only way to write a strategy is to know the order of the loop.

        A kept candidate is always among them, whether or not it is still in the top
        `n`. That is the whole of `keep`: without it, elite selection is a cull and a
        person's "follow this one up" would be silently dropped the moment a newer
        batch outscores it.

        Under ``checkpoint`` the current candidate comes first (``_gated_parents``): it is
        the one being trained, while the leaderboard's first, the best checkpoint, is
        only the winner.
        """
        chosen = (self._gated_parents()[:n]
                  if self.config.val_gate and self.selection_mode() == "checkpoint"
                  else self.leaderboard(n))
        pinned = [
            candidate
            for candidate in self.leaderboard()
            if candidate.id in self.kept and candidate not in chosen
        ]
        if chosen or pinned:
            return chosen + pinned
        return [c for c in self.population[:n] if c.id not in self.rejected]

    def _split_proposal_calls(self, n: int) -> bool:
        """Whether this round makes N independent single-proposal calls instead of one
        call asking for N.  True when the optimizer uses a model and ``n > 1``, unless
        the strategy signalled a deliberate multi-sample call (BestOfN, Autoscientists)
        via ``strategy_decision["samples"]``."""
        return (n > 1
                and getattr(self.optimizer, "uses_model", False)
                and not self.strategy_decision.get("samples"))

    def propose(self, run: Run, parents: Sequence[Candidate], n: int) -> list[Proposal]:
        """One round of proposals. The default delegates to the optimizer.

        A failed round is survived and recorded rather than raised. The run is the
        only place the evaluations so far are reported, so letting a model
        exception escape loses the whole run to a fact about the machine -- and a
        run that ends with no report looks, from outside, exactly like one that
        never started. What was refused and why is the optimizer's business;
        whether the optimizer answered at all is the loop's, and it is recorded in
        ``Optimizer.proposal_failures`` so the report can say which happened.

        When :meth:`_split_proposal_calls` is true, makes *n* sequential single-
        proposal calls instead of one call asking for *n*.  Each call gets its own
        parent (via the picker, when present), its own per-parent context, and the
        earlier proposals of the round as facts.  The analysts run once and are
        shared.
        """
        if self._split_proposal_calls(n):
            return self._propose_per_slot(run, parents, n)
        return self._propose_single(run, parents, n)

    def rank_drafts(
        self, run: Run, ctx: ProposalContext, drafts: Any, n: int
    ) -> Any:
        """Rank a set of drafts through the configured ranker.

        In the loop so a future evaluate-on-minibatch ranker has ``run``.
        """
        return self._ranker.rank(ctx, drafts, n)

    def _propose_single(self, run: Run, parents: Sequence[Candidate], n: int) -> list[Proposal]:
        """One optimizer call asking for ``n`` proposals (the original path)."""
        from refactory_dsh.budgets import BudgetExhausted

        K = int(getattr(self.config, "proposal_drafts", 1) or 1)

        self.optimizer.proposal_rounds += 1
        # Which attempt of this generation's proposal round this is: a retry after a
        # refusal reads another sample of the parent's trajectories.
        self._proposal_attempt += 1
        try:
            context = self._context()
            context.attempt = self._proposal_attempt
            if hasattr(self.optimizer, "last_analysis"):
                self.optimizer.last_analysis = None
            try:
                if K > 1:
                    draft_set = self.optimizer.propose_drafts(context, K, n, parents)
                else:
                    proposals = self.optimizer.propose(context, n, parents)
            finally:
                # Journaled whether or not the proposal call succeeded: the analysts'
                # calls were paid either way.
                self._keep_analysis()
            if K > 1:
                if not draft_set or not draft_set.drafts:
                    return []
                ranked = self.rank_drafts(run, context, draft_set, n)
                if not ranked.chosen:
                    return []
                proposals = [
                    ranked.drafts[i].proposal
                    for i in ranked.chosen if i < len(ranked.drafts)
                ]
                self.optimizer.record_call(
                    kind="ranked_drafts", epoch=context.epoch,
                    generation=context.generation,
                    draft_set=ranked.to_dict())
            return proposals
        except BudgetExhausted as exc:
            self.optimizer.proposal_failures.append(f"{type(exc).__name__}: {exc}")
            raise
        except RunStopped:
            # A person's stop during a retry wait is a stop, not a failed round (nor a
            # round counted): it is made again on resume (the epoch stays open).
            self.optimizer.proposal_rounds -= 1
            raise
        except Exception as exc:  # a proposer that is down is not a crash
            detail = f"{type(exc).__name__}: {exc}"
            self.optimizer.proposal_failures.append(detail)
            run.log(f"{self.optimizer.name} could not propose: {detail}")
            # In the progress stream too, where a person watching the run looks: a
            # round that never reached the model otherwise reads as one that did and
            # proposed nothing.
            self._progress("proposal_failed", optimizer=self.optimizer.name,
                           parent=self.strategy_decision.get("parent") or self._editing_parent,
                           attempt=self._proposal_attempt,
                           error=type(exc).__name__, detail=str(exc)[:500])
            return []

    def _propose_per_slot(self, run: Run, parents: Sequence[Candidate], n: int) -> list[Proposal]:
        """N sequential single-proposal calls, one per candidate slot.

        Each call gets its own parent (via the picker, when present), its own per-
        parent context (pipeline view, knobs, trajectories), and a list of the
        earlier proposals of the round as facts.  The analysts and memory run once
        and are shared across slots.
        """
        from refactory_dsh.budgets import BudgetExhausted

        K = int(getattr(self.config, "proposal_drafts", 1) or 1)
        choose = getattr(self.optimizer, "choose_parent", None)
        all_proposals: list[Proposal] = []
        shared_analysis: dict[str, Any] | None = None
        original_parent = self._editing_parent
        slot_levels: list[str] = []

        for slot in range(n):
            # --- pick the parent for this slot ---
            if callable(choose) and not self.strategy_decision.get("parent"):
                picked = choose(
                    ProposalContext(epoch=self.epoch, generation=self.generation,
                                   mode_name=self.mode_id, elite=int(self.config.elite),
                                   val_scores=self._val_scores(),
                                   val_item_scores=self._val_item_scores()), parents)
                if picked is not None:
                    self._editing_parent = picked.id
            self._refresh_edited_records()

            self.optimizer.proposal_rounds += 1
            self._proposal_attempt += 1

            try:
                context = self._context()
                context.attempt = self._proposal_attempt
                # The first slot runs the analysts; later slots reuse its analysis.
                if shared_analysis is not None:
                    context = dataclasses.replace(
                        context, analysis=shared_analysis, analysts={})
                    if hasattr(self.optimizer, "last_analysis"):
                        self.optimizer.last_analysis = shared_analysis
                elif hasattr(self.optimizer, "last_analysis"):
                    self.optimizer.last_analysis = None
                # Facts about what this round already holds.
                if all_proposals:
                    context = dataclasses.replace(context, prior_proposals=[
                        {"edits": list(p.steps), "rationale": p.rationale,
                         "parent": p.parent or ""}
                        for p in all_proposals])
                # Under portfolio, narrow the edit levels to what this slot should propose.
                # Use slot_levels (assigned this round) alongside _levels_done (installed
                # in prior rounds) so each slot gets a different level.
                if self._levels_wanted:
                    assigned = set(self._levels_done) | set(slot_levels)
                    missing = [l for l in self._levels_wanted if l not in assigned]
                    if missing:
                        slot_levels.append(missing[0])
                        context = dataclasses.replace(context, edit_levels=[missing[0]])
                try:
                    if K > 1:
                        draft_set = self.optimizer.propose_drafts(context, K, 1, parents)
                    else:
                        proposals = self.optimizer.propose(context, 1, parents)
                finally:
                    self._keep_analysis()
                    # Capture the first slot's analysis for sharing.
                    if slot == 0 and shared_analysis is None:
                        shared_analysis = getattr(self.optimizer, "last_analysis", None)
                if K > 1:
                    if draft_set and draft_set.drafts:
                        ranked = self.rank_drafts(run, context, draft_set, 1)
                        if ranked.chosen:
                            proposals = [
                                ranked.drafts[i].proposal
                                for i in ranked.chosen if i < len(ranked.drafts)
                            ]
                        else:
                            proposals = []
                        self.optimizer.record_call(
                            kind="ranked_drafts", epoch=context.epoch,
                            generation=context.generation, slot=slot + 1,
                            draft_set=ranked.to_dict())
                    else:
                        proposals = []
                all_proposals.extend(proposals or [])
            except BudgetExhausted as exc:
                self.optimizer.proposal_failures.append(f"{type(exc).__name__}: {exc}")
                raise
            except RunStopped:
                self.optimizer.proposal_rounds -= 1
                raise
            except Exception as exc:
                detail = f"{type(exc).__name__}: {exc}"
                self.optimizer.proposal_failures.append(detail)
                run.log(f"{self.optimizer.name} could not propose slot {slot + 1}/{n}: {detail}")
                self._progress("proposal_failed", optimizer=self.optimizer.name,
                               parent=self.strategy_decision.get("parent") or self._editing_parent,
                               attempt=self._proposal_attempt, slot=slot + 1,
                               error=type(exc).__name__, detail=str(exc)[:500])
                # A failed slot stays empty; continue to the next.
                continue

        self._editing_parent = original_parent
        return all_proposals

    def batch_size(self, run: Run) -> int:
        levels = self._round_levels()
        return len(levels) if levels else int(self.config.batch_size)

    def _round_levels(self) -> list[str]:
        """The edit levels this round asks for under ``portfolio``: every level, or the
        one a strategy decided for the round; none without a portfolio."""
        from refactory_dsh.optim.base import EDIT_LEVELS

        if not self.config.portfolio:
            return []
        kind = self.strategy_decision.get("edit_kind")
        return [kind] if kind in EDIT_LEVELS else list(EDIT_LEVELS)

    def install(
        self, run: Run, proposals: Sequence[Proposal], parents: Sequence[Candidate]
    ) -> list[Candidate]:
        """Turn proposals into candidates, asking again with the reasons.

        This is the validating loop the whole design rests on: apply, refuse with a
        coded reason, feed the reasons back, and only ever hand a candidate to
        evaluation. Overriding it is how a strategy changes how many times it asks.

        With ``batch_size`` > 1 (and no custom strategy), the smoke check is deferred:
        every candidate passes validation and integrity first, then the batch is smoked
        concurrently through ``_smoke_check_batch``.
        """
        accepted: list[Candidate] = []
        accepted_ids: set[str] = set()
        wanted = self.batch_size(run)
        defer_smoke = wanted > 1 and self._custom_strategy is None
        smoke_meta: dict[str, tuple[Proposal, Candidate]] = {}
        self._defer_smoke = defer_smoke
        # `k` adapts: one more round when the last batch was refused more than it was
        # accepted, because that is the signal that the optimizer is close to
        # something legal rather than out of ideas.
        cap = max(1, self.config.attempts) + (1 if self._refusal_pressure >= 0.5 else 0)
        rounds = 0
        before_all = len(self.rejections)
        for _attempt in range(1, cap + 1):
            rounds += 1
            if len(accepted) >= wanted:
                break
            before = len(self.rejections)
            for proposal in proposals:
                if len(accepted) >= wanted:
                    break
                # An op that is not in the catalogue at all is a different fact from
                # one that exists but is outside this run's permitted edits. Calling
                # both E-policy hides which fix the refusal is asking for. Each edit of
                # a compound proposal is checked, and a refusal names the one.
                parent = next((p for p in parents if p.id == proposal.parent), parents[0])
                refused = proposal_refusal(proposal, permitted=self.permitted_ops(),
                                           max_edits=MAX_EDITS_PER_PROPOSAL,
                                           parent_state=parent.state)
                level = edit_level(proposal.steps)
                missing = [l for l in self._levels_wanted if l not in self._levels_done]
                if not refused and self._levels_wanted and level not in missing:
                    refused = [f"E-level: this round asks for one candidate per edit level "
                               f"({', '.join(self._levels_wanted)}); this proposal is a {level} "
                               f"change, which is "
                               + ("already covered" if level in self._levels_done
                                  else "not asked for")
                               + (f"; still missing: {', '.join(missing)}" if missing else "")]
                # A refused proposal goes to the slim repair call (`_repair`); its fix,
                # when accepted, is the candidate, and the refusal says so.
                # Correction 9: set _IN_PROPOSAL so _strip_unseen refuses for proposals.
                from refactory_dsh.nn.core_ops._common import _IN_PROPOSAL
                proposal_token = _IN_PROPOSAL.set(True)
                repaired_from: list[str] = []
                try:
                    if refused:
                        self.rejections.append(Rejection(rounds, proposal.edit, refused))
                        repaired_from = list(refused)
                        outcome = self._repair(run, proposal, parent, refused)
                    else:
                        outcome = run.attempt(proposal, parent)
                        if isinstance(outcome, list):
                            repaired_from = list(outcome)
                            outcome = self._repair(run, proposal, parent, outcome)
                    # _revise runs inside the _IN_PROPOSAL scope so placeholder
                    # stripping is refused there too (fix 6).
                    if outcome is None and repaired_from:
                        outcome = self._revise(run, proposal, parent, repaired_from)
                finally:
                    _IN_PROPOSAL.reset(proposal_token)
                if isinstance(outcome, Candidate):
                    if outcome.id in accepted_ids:
                        # Two proposals in one batch that reach the same state. The
                        # population does not hold the first one yet, so the attempt
                        # above could not see it, and `step` would drop the second
                        # without saying why. Refused here, where the optimizer is
                        # still listening.
                        self.rejections.append(
                            Rejection(
                                attempt=rounds,
                                edit=proposal.edit,
                                reasons=[
                                    f"E-duplicate: this state is candidate {outcome.id}, "
                                    "already accepted from the same batch, so evaluating it "
                                    "again would spend a batch slot on a point already scored"
                                ],
                                rationale=proposal.rationale,
                            )
                        )
                        continue
                    accepted_ids.add(outcome.id)
                    accepted.append(outcome)
                    if defer_smoke:
                        smoke_meta[outcome.id] = (proposal, parent)
                    if repaired_from and getattr(self, "_repaired_level", ""):
                        level = self._repaired_level  # the fix's level, as E-level judged it
                    if self._levels_wanted:
                        self._levels_done.append(level)
                    # Its own words, for "Your earlier reasoning" in later requests.
                    # The diagnosis of the call that produced this proposal: a later
                    # retry in the same round replaces the optimizer's last one.
                    self._proposal_notes[outcome.id] = {
                        "rationale": proposal.rationale, "prediction": proposal.prediction,
                        "confidence": proposal.confidence,
                        "addresses": proposal.addresses, "flow_change": proposal.flow_change,
                        "reasoning_missing": proposal.missing_reasoning(),
                        "diagnosis": str(getattr(self.optimizer, "last_diagnosis", "") or ""),
                        "considered": str(getattr(self.optimizer, "last_considered", "") or ""),
                        **({"level": level} if self._levels_wanted else {}),
                        **({"repaired_from": repaired_from} if repaired_from else {})}
            # Another response is useful only if a validation round remains.
            if len(accepted) >= wanted or len(self.rejections) == before or _attempt >= cap:
                break
            if not getattr(self.optimizer, "asks_again", True):
                # A proposer whose every ask is a whole session (`optim.agentic`) is asked
                # once per round: a refused proposal is recorded, and the round has none.
                break
            proposals = self.propose(run, parents, wanted - len(accepted))
            if not proposals:
                break
        if defer_smoke and accepted:
            self._defer_smoke = False
            accepted = self._smoke_check_batch(run, accepted, smoke_meta)
        self._defer_smoke = False
        refused = sum(1 for r in self.rejections[before_all:] if not r.repaired)
        self._refusal_pressure = refused / max(1, refused + len(accepted))
        self.attempts_used.append(rounds)
        return accepted

    def _repair(self, run: Run, proposal: Proposal, parent: Candidate,
                reasons: list[str]) -> Candidate | None:
        """A refused proposal sent to the optimizer's slim repair call
        (`Optimizer.repair_refused`), each fix validated as a proposal is (this round's
        refusals first, then ``Run.attempt``): the candidate, or ``None``.

        On success the proposal's rejection, just recorded, names the candidate it became,
        and ``_repaired_level`` the fix's edit level. When the fixes are refused, the last
        refusal is added to the rejection's reasons (marked as after a slim repair), so a
        refusal of the fix (an integrity verdict, say) reaches later requests too. Each
        epoch's call count is journaled (``repair_calls``), so a resumed run keeps the
        bound."""
        index = len(self.rejections) - 1
        if index < 0:
            return None
        self._repaired_level = ""

        def attempt(fixed: Proposal) -> Candidate | list[str]:
            refused = proposal_refusal(fixed, permitted=self.permitted_ops(),
                                       max_edits=MAX_EDITS_PER_PROPOSAL,
                                       parent_state=parent.state)
            level = edit_level(fixed.steps)
            missing = [l for l in self._levels_wanted if l not in self._levels_done]
            if not refused and self._levels_wanted and level not in missing:
                refused = [f"E-level: this round asks for a {', '.join(missing) or 'different'} "
                           f"change; the repaired proposal is a {level} change"]
            outcome = refused or run.attempt(fixed, parent, record=False)
            if isinstance(outcome, Candidate):
                self._repaired_level = level
            return outcome

        before = self.optimizer.repairs_used(self.epoch) if hasattr(self.optimizer, "repairs_used") else 0
        fixed = self.optimizer.repair_refused(self._repair_context(), proposal, reasons, parent,
                                              attempt)
        used = self.optimizer.repairs_used(self.epoch) if hasattr(self.optimizer, "repairs_used") else 0
        if used != before:
            self._journal("repair_calls", epoch=self.epoch, calls=used)
        if fixed is not None:
            self.rejections[index] = dataclasses.replace(
                self.rejections[index], repaired=fixed.id,
                dropped=str(getattr(self.optimizer, "last_repair_lost", "") or ""))
        else:
            after = list(getattr(self.optimizer, "last_repair_refusal", None) or ())
            if after:
                self.rejections[index] = dataclasses.replace(
                    self.rejections[index],
                    reasons=[*self.rejections[index].reasons,
                             *(f"{reason} [the proposal as a slim repair call fixed it]"
                               for reason in after)])
        return fixed

    def _repair_context(self) -> ProposalContext:
        """What a slim repair call is written from: the epoch, the operations, whether code
        nodes are offered, the protected nodes and the change cap. Not a whole request."""
        return ProposalContext(
            epoch=self.epoch, generation=self.generation, mode_name=self.mode_id,
            catalogue=[op for op in nn_edits.catalogue(self.config.edit_preset)
                       if not self.config.allowed_ops or op["op"] in self.config.allowed_ops],
            protected=list(self.protected), preset=self.config.edit_preset,
            code_nodes=self._code_nodes_offered(self._sandbox_answer()),
            person_gates=False, max_edits=MAX_EDITS_PER_PROPOSAL)

    def _revise(self, run: Run, proposal: Proposal, parent: Candidate,
                reasons: list[str]) -> Candidate | None:
        """One revision attempt for an idea-level refusal (``E-integrity``
        with ``train_overfit`` or ``answer_leak``). The revised proposal goes through
        every check the original had to (`Run.attempt`). At most one revision per
        proposal; if refused again, the proposal falls through to a fresh one.

        On success the proposal's rejection names the candidate it became (``revised``).
        When the revision is refused, the revision's refusal is appended to the
        rejection's reasons. Each epoch's call count is journaled
        (``revision_calls``)."""
        index = len(self.rejections) - 1
        if index < 0:
            return None

        def attempt(revised: Proposal) -> Candidate | list[str]:
            refused = proposal_refusal(revised, permitted=self.permitted_ops(),
                                       max_edits=MAX_EDITS_PER_PROPOSAL,
                                       parent_state=parent.state)
            return refused or run.attempt(revised, parent, record=False)

        before = self.optimizer.revisions_used(self.epoch) if hasattr(self.optimizer, "revisions_used") else 0
        revised = self.optimizer.revise_refused(self._repair_context(), proposal, reasons, parent,
                                                attempt)
        used = self.optimizer.revisions_used(self.epoch) if hasattr(self.optimizer, "revisions_used") else 0
        if used != before:
            self._journal("revision_calls", epoch=self.epoch, calls=used)
        if revised is not None:
            self.rejections[index] = dataclasses.replace(
                self.rejections[index], repaired=revised.id)
        else:
            after = list(getattr(self.optimizer, "last_revision_refusal", None) or ())
            if after:
                self.rejections[index] = dataclasses.replace(
                    self.rejections[index],
                    reasons=[*self.rejections[index].reasons,
                             *(f"{reason} [the proposal as a revision fixed it]"
                               for reason in after)])
        return revised
