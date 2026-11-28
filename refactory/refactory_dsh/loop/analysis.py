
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
    BudgetStopped, EvalRequest, FinalEvaluation, OuterLoop, OuterLoopError, Run, ValidationGate, train_batch_seed,
)
from refactory_dsh.paths import project_for_nodes, project_root
from refactory_dsh.workers import StepRoutes

from refactory_dsh.loop.config import EpochSummary, NOT_APPLIED, NO_VALIDATION, _item_sources, _train_key
from refactory_dsh.loop.report import _codes, _edit_record, _yield



class _AnalysisMixin:

    def loss_step(self) -> dict[str, Any]:
        evaluated = self._evaluated()
        scored = [c for c in evaluated if c.exit_ok and c.score is not None]
        scores = [c.score for c in scored]
        raw_scores = [c.raw_score for c in scored if c.raw_score is not None]
        best = max(scores) if scores else None
        mean = (sum(scores) / len(scores)) if scores else None
        # What this epoch is compared with: the last epoch's best, or for the first epoch
        # the seed's score, the point the search started from (dm-265).
        previous = self.loss.get("best") if self.loss else self._seed_score()
        self.loss = {
            "epoch": self.epoch,
            "batch": len(evaluated),
            # The scores the search compared, and the evaluator's own numbers beside
            # them, so an epoch's numbers can be read either way.
            "scores": scores,
            "raw_scores": raw_scores,
            "mean": mean,
            "best": best,
            "raw_best": max(raw_scores) if raw_scores else None,
            "parsimony": self.config.parsimony,
            "best_ever": max([s for s in (previous, best) if s is not None], default=None),
            "improved": bool(best is not None and previous is not None and best > previous),
            "run_failures": [c.id for c in self.population if c.evaluated and not c.exit_ok],
        }
        self._write("loss.json", self.loss)
        self._journal("loss", **self.loss)
        self._progress("loss", **self.loss)
        return self.loss

    # ── backward ───────────────────────────────────────────────────────────
    def backward(self) -> dict[str, Any]:
        """Turn the traces into the gradient the optimizer reads."""
        evaluated = [c for c in self._evaluated() if c.exit_ok and c.score is not None]
        self.gradient = {
            "epoch": self.epoch,
            "scoring": self.scoring(),
            "knob_attribution": self._knob_attribution(evaluated),
            "cost": self._cost(),
            "measurement_summary": self._measurement_summary(),
            "run_failures": self.loss.get("run_failures", []),
            "rejection_codes": self._rejection_codes(),
            "rejection_reasons": [r for rej in self.rejections[-8:] for r in rej.reasons],
            "accepted_op_mix": self._op_mix(),
            "structural": self._structural_stats(),
            "leaderboard": [self._row(c) for c in self.leaderboard(8)],
        }
        self._write("gradient.json", self.gradient)
        self._progress(
            "backward",
            knobs=len(self.gradient["knob_attribution"]),
            failures=len(self.gradient["run_failures"]),
        )
        return self.gradient

    def _knob_attribution(self, evaluated: Sequence[Candidate]) -> dict[str, Any]:
        """What each parameter value was worth, over everything evaluated so far.

        The score attributed here is the one the search compares -- the evaluator's
        number minus the run's size cost -- so a value is credited with what choosing
        it did to the search's objective rather than to the raw measurement.

        ``untried`` is part of the gradient, not decoration: an optimizer reading
        only the values that have run has no way to tell a value that failed from
        one nobody has tried, and will keep re-proposing what it already knows.
        """
        buckets: dict[str, dict[str, list[float]]] = {}
        # With the validation gate, what it decided about the candidates behind each
        # value, so a value whose candidates were all rejected is not read as a gain.
        decisions: dict[str, dict[str, dict[str, int]]] = {}
        # Each knob's declaration as the candidates carry it (the latest wins), so a
        # knob an edit added is enumerated like one the mode declares.
        specs: dict[str, dict[str, Any]] = {}
        # A frozen knob (the mode's run settings, or one the operator froze) is not the
        # optimizer's to move, so its values are not attributed, nor its untried ones offered.
        # The candidate each value was first evaluated in, which names a long text value
        # in a request (`optim.base._attribution_key`).
        first: dict[str, dict[str, str]] = {}
        frozen = set(self.config.frozen) | {
            name for name, knob in self.parameters.items() if getattr(knob, "frozen", False)}
        # Under ``checkpoint`` a change is not rejected: it is applied or not.
        refused = NOT_APPLIED if self.selection_mode() == "checkpoint" else "rejected"
        for candidate in evaluated:
            decision = self._gate_decision(candidate.id)
            for name, entry in (candidate.state.get("knobs") or {}).items():
                if isinstance(entry.get("spec"), dict):
                    specs[name] = entry["spec"]
                    if entry["spec"].get("frozen"):
                        frozen.add(name)
                first.setdefault(name, {}).setdefault(str(entry["value"]), candidate.id)
                buckets.setdefault(name, {}).setdefault(str(entry["value"]), []).append(
                    float(candidate.score)
                )
                if decision is not None:
                    counts = decisions.setdefault(name, {}).setdefault(
                        str(entry["value"]), {"kept": 0, refused: 0, "not gated": 0})
                    counts["kept" if decision in ("kept", "current") else decision] += 1
        attribution: dict[str, Any] = {}
        for name, values in sorted(buckets.items()):
            if name in frozen:
                continue
            attribution[name] = {
                "tried": {
                    value: {
                        "n": len(scores),
                        "mean": round(sum(scores) / len(scores), 6),
                        "max": round(max(scores), 6),
                        "first": first[name][value],
                        **({"gate": decisions[name][value]} if name in decisions else {}),
                    }
                    for value, scores in sorted(values.items())
                },
                "untried": self._untried(name, values, specs.get(name)),
            }
        return attribution

    def _untried(self, name: str, tried: dict[str, list[float]],
                 spec: Mapping[str, Any] | None = None) -> list[Any]:
        """The declared values of a knob that have not been evaluated.

        A knob with a finite set -- an enum, or a ``str`` with declared values --
        enumerates it. An ``int`` with both bounds declared is just as finite and
        just as readable, so it enumerates its range too. An open-ended numeric
        knob has no set to enumerate and answers empty. ``spec`` is the declaration
        the candidates carry, read before the mode's: a knob an edit added has no
        declaration in the mode.
        """
        knob = Knob.from_spec(dict(spec)) if spec else self.parameters.get(name)
        if knob is None:
            return []
        finite = knob.accepted()
        if finite:
            return [member for member in finite if str(member) not in tried]
        if knob.kind == "int" and knob.lo is not None and knob.hi is not None:
            return [
                value
                for value in range(int(knob.lo), int(knob.hi) + 1)
                if str(value) not in tried
            ]
        return []

    def _efficiency(self) -> dict[str, Any]:
        """How many attempts it took per candidate that could actually run."""
        proposed = len(self.proposals)
        attempts = sum(self.attempts_used)
        return {
            "rounds": attempts,
            "batches": len(self.attempts_used),
            "effective_k": sorted(set(self.attempts_used)),
            "candidates": proposed,
            "attempts_per_candidate": (
                round(attempts / proposed, 3) if proposed else None
            ),
            "why": "k starts at the configured attempts and rises by one when the "
                   "previous batch was refused more than it was accepted, because "
                   "that is the signal that the optimizer is close to something "
                   "legal rather than out of ideas",
        }

    def _proposer_health(self) -> dict[str, Any]:
        """Whether the proposer answered at all, said where a reader will see it.

        A failed round is caught and the run continues, which is right: a model
        that is down should not kill a run. But the run then looks exactly like one
        where the model answered and had nothing useful, because both end with a
        score that did not move and no rejections. That reads as a finding about
        the mode when it is a fact about the machine, so the count is reported and
        a run that never got an answer says so in one line.
        """
        failures = list(getattr(self.optimizer, "proposal_failures", []))
        rounds = int(getattr(self.optimizer, "proposal_rounds", 0))
        all_failed = bool(rounds) and len(failures) >= rounds
        if all_failed:
            finding = (
                f"every one of the {rounds} proposal round(s) failed, so this run is "
                "not a search result: nothing was proposed, and the score did not "
                "move because the proposer never answered."
            )
        elif failures:
            finding = (
                f"{len(failures)} of {rounds} proposal round(s) failed; the rest "
                "were proposed and evaluated normally."
            )
        else:
            finding = ""
        return {
            "optimizer": self.optimizer.name,
            "rounds": rounds,
            "failures": failures[:5],
            "failure_count": len(failures),
            "all_failed": all_failed,
            "finding": finding,
        }

    def _dominant_refusal(self) -> dict[str, Any]:
        """The commonest refusal, and what it says about the catalogue.

        A rule that refuses most of what the optimizer proposes is a finding about
        the ops it was offered, not about the optimizer. Counting the codes and
        stopping there leaves that unsaid.
        """
        counts = self._rejection_codes()
        if not counts:
            return {"code": None, "count": 0, "share": 0.0, "finding": ""}
        code, count = max(counts.items(), key=lambda item: item[1])
        total = sum(counts.values())
        share = round(count / total, 3)
        finding = ""
        if share >= 0.5 and code.startswith("E-"):
            finding = (
                f"{share:.0%} of refusals were {code}. That is a statement about the "
                "operations the optimizer was offered, not about the optimizer: the "
                "catalogue asks for something these proposals cannot satisfy, so the "
                "field descriptions or the preconditions are the thing to fix."
            )
        elif share >= 0.5 and code.startswith("V"):
            finding = (
                f"{share:.0%} of refusals were {code}. The optimizer is proposing edits "
                "that break a rule it does not have to guess at -- the rules are in its "
                "prompt -- so either the mode's graph invites that edit or the rule needs "
                "stating more plainly."
            )
        return {"code": code, "count": count, "share": share, "finding": finding}

    def _convergence(self) -> dict[str, Any]:
        """Whether the optimizer has run out of ideas within the surface it sees.

        A no-op or a duplicate means the same thing: every edit it can think of
        lands on a point that is already the case. That is a convergence symptom,
        not one more refusal.
        """
        counts = self._rejection_codes()
        spent = {code: counts.get(code, 0) for code in ("E-noop", "E-duplicate")}
        total = sum(spent.values())
        if not total:
            return {"reason": None, "detail": ""}
        accepted = sum(1 for c in self.population if c.edits)
        if total > accepted:
            return {
                "reason": "surface_exhausted",
                "detail": (
                    f"{total} proposal(s) landed on a state that already exists and "
                    f"{accepted} produced something new, so the optimizer is out of "
                    "ideas within the surface it can see; the surface needs widening, "
                    "not more attempts"
                ),
            }
        return {"reason": None, "detail": "", "noops": total}

    def _cost(self) -> dict[str, Any]:
        durations = [c.duration_s for c in self._evaluated()]
        if not durations:
            return {"n": 0}
        calls = sum(c.model_calls for c in self._evaluated())
        return {
            "n": len(durations),
            "mean_s": round(statistics.fmean(durations), 4),
            "max_s": round(max(durations), 4),
            "total_s": round(sum(durations), 4),
            "inner_model_calls": calls,
        }

    def _measurement_summary(self) -> dict[str, Any]:
        """The evaluations' trials in a few numbers, for the optimizer: how many ran,
        how many failed, and the failures by cause. No receipts and no paths."""
        trials = [trial for c in self._evaluated()
                  for trial in (c.measurements or {}).get("trials") or ()]
        causes: dict[str, int] = {}
        for trial in trials:
            if not trial.get("exit_ok"):
                cause = " ".join(str(trial.get("error") or "unknown").split())[:120]
                causes[cause] = causes.get(cause, 0) + 1
        return {
            "trial_runs": len(trials),
            "failed": sum(causes.values()),
            "timeouts": sum(n for cause, n in causes.items() if "timeout" in cause.lower()
                            or "timed out" in cause.lower()),
            "failures_by_cause": dict(sorted(causes.items(), key=lambda kv: -kv[1])[:6]),
        }

    def _rejection_codes(self) -> dict[str, int]:
        """Each rule's refusals that stood: a refusal a slim repair fixed is counted in
        `_repaired_codes` instead."""
        return _codes([r for r in self.rejections if not r.repaired])

    def _repaired_codes(self) -> dict[str, int]:
        """Each rule's refusals a slim repair call fixed (`optim.repair`)."""
        return _codes([r for r in self.rejections if r.repaired])

    def _op_mix(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for candidate in self.population:
            for edit in candidate.edits:
                op = str(edit.get("op", "?"))
                counts[op] = counts.get(op, 0) + 1
        return dict(sorted(counts.items()))

    def _structural_stats(self) -> dict[str, Any]:
        structural = [c for c in self.population if c.is_structural()]
        knob_only = [c for c in self.population if not c.is_structural()]
        structural_rejections = [
            r for r in self.rejections
            if not r.repaired and any(isinstance(step, dict) and nn_edits.is_macro(step.get("op", ""))
                   for step in Proposal(edit=r.edit).steps)
        ]
        return {
            "structural_candidates": len(structural),
            "knob_candidates": len(knob_only),
            "structural_refusals": len(structural_rejections),
            "structural_yield": _yield(len(structural), len(structural_rejections)),
            "accepted_ops": self._op_mix(),
        }

    def _portfolio_report(self) -> dict[str, Any]:
        """What ``portfolio`` cost and produced, from the journaled proposal records.

        ``by_level``: candidates proposed, evaluated and kept by the validation gate
        (``kept``: accepted, under ``pool`` as the incumbent; with ``in_pool`` under
        ``pool``: in the pool now), and the evaluations they cost (a train run, plus
        each val or test occasion).
        ``rounds``: each round's candidates in the order they were proposed, with the
        gate's decision (``_gate_decision``) and whether it was ``accepted``; a
        candidate the gate did not accept although its val score beat its parent's,
        because a sibling of the same round scored higher on val (or tied and won the
        tie), is ``shadowed``.
        ``extra_evaluations``: what the candidates beyond ``batch_size`` in each round
        cost."""
        from refactory_dsh.optim.base import EDIT_LEVELS

        by_id = {c.id: c for c in self.population}
        order = {c.id: index for index, c in enumerate(self.population)}
        records = sorted((r for r in self.proposals.values() if r.get("level")),
                         key=lambda r: order.get(r["id"], len(order)))
        cache = self._gate().cache if self.config.val_gate and self._custom_strategy is None else {}

        def cost(candidate: Candidate | None) -> int:
            if candidate is None or not candidate.evaluated:
                return 0
            return 1 + sum((self._occasion_counters.get(candidate.id) or {}).values())

        pool = self.selection_mode() == "pool"
        accepted = set(self._gate_accepted)
        fields = ("proposed", "evaluated", "kept", *(("in_pool",) if pool else ()), "evaluations")
        by_level = {level: dict.fromkeys(fields, 0) for level in EDIT_LEVELS}
        rounds: dict[Any, list[dict[str, Any]]] = {}
        for record in records:
            candidate = by_id.get(record["id"])
            entry = by_level.setdefault(str(record["level"]), dict.fromkeys(fields, 0))
            entry["proposed"] += 1
            decision = self._gate_decision(record["id"], detail=True)
            if candidate is not None and candidate.evaluated:
                entry["evaluated"] += 1
            entry["evaluations"] += cost(candidate)
            # Accepted by the gate: under single, kept; under pool, made the incumbent
            # (a pool member that was never the incumbent was not accepted).
            kept = record["id"] in accepted
            if kept:
                entry["kept"] += 1
            if pool and decision in ("current", "in pool"):
                entry["in_pool"] += 1
            siblings = rounds.setdefault(record.get("epoch"), [])
            val, parent_val = cache.get(record["id"]), cache.get(record.get("parent") or "")
            shadowed = (record["id"] in self._gate_rejected and val is not None
                        and parent_val is not None and val > parent_val and any(
                            r["id"] in accepted
                            for r in records if r.get("epoch") == record.get("epoch")
                            and r["id"] != record["id"]))
            siblings.append({"id": record["id"], "level": record["level"],
                             "evaluated": bool(candidate is not None and candidate.evaluated),
                             "gate": decision, "kept": kept, "shadowed": shadowed,
                             "val": val, "parent_val": parent_val,
                             "evaluations": cost(candidate)})
        base = int(self.config.batch_size)
        return {"setting": self.config.portfolio, "batch_size": base,
                "selection": self.selection_mode(),
                "rounds": len(rounds), "by_level": by_level,
                "per_round": [{"epoch": epoch, "candidates": entries}
                              for epoch, entries in rounds.items()],
                "extra_evaluations": sum(entry["evaluations"] for entries in rounds.values()
                                         for entry in entries[base:])}

    def _selection_report(self) -> dict[str, Any]:
        """How this run selected, what its pool holds, and what the search cost.

        ``setting``: ``checkpoint``, ``single`` or ``pool`` under ``val_gate``, ``train``
        without it. ``pool``: the candidates the next round would choose parents from (the
        pool; under ``single`` and ``checkpoint`` the current candidate and what a person
        kept; without the gate the ``pool_size`` best by train score).
        ``lines_of_descent``: how many distinct lines the pool holds, a line being the
        seed's child a candidate descends from
        (the seed is a line of its own), with ``largest_line_share``. ``edit_kinds``:
        the pool's candidates by the level of the edit that made each one (``seed``,
        ``prompt_knob``, ``pipeline``). ``parents_from_incumbent``: of the candidates
        the run added, the share whose parent was the incumbent when they were added.
        ``budget``: train scorings (evaluations, re-scores included), val and test
        scorings, tokens and wall-clock, so arms are compared at equal cost rather
        than equal rounds.
        """
        from refactory_dsh.optim.base import edit_level

        setting = self.selection_mode() or ("train" if self._custom_strategy is None else "")
        # Without the gate a built-in strategy's run has no val items: it selects on train.
        warning = NO_VALIDATION if setting == "train" else ""
        if setting == "pool":
            members = self._judged_ranked() if self._population_policy() else self._pool()
        elif setting in ("single", "checkpoint"):
            members = self._gated_parents()
        else:
            members = self.leaderboard(int(self.config.pool_size))
        by_id = {c.id: c for c in self.population}

        def line(candidate: Candidate) -> str:
            seen: set[str] = set()
            while candidate.parent and candidate.parent in by_id and candidate.id not in seen:
                seen.add(candidate.id)
                parent = by_id[candidate.parent]
                if not parent.parent:
                    return candidate.id
                candidate = parent
            return candidate.id

        lines: dict[str, int] = {}
        kinds: dict[str, int] = {}
        for candidate in members:
            lines[line(candidate)] = lines.get(line(candidate), 0) + 1
            kind = edit_level(candidate.own_edits()) if candidate.parent else "seed"
            kinds[kind] = kinds.get(kind, 0) + 1
        choices = dict(self._strategy_state.get("parent_from_incumbent") or {})
        counters = [counts for counts in self._occasion_counters.values()]
        snapshot = self.budget.snapshot() if self.budget else {}
        return {
            "setting": setting,
            **({"warning": warning} if warning else {}),
            "val_gate": bool(self.config.val_gate),
            "val_gate_basis": self._val_gate_basis,
            "pool_size": int(self.config.pool_size) if setting == "pool" else None,
            # What ``pool`` lists: the top pool_size, or every judged candidate for a
            # population optimizer or picker.
            "parent_set": ("every judged candidate" if setting == "pool" and self._population_policy()
                           else setting),
            "pool": [c.id for c in members],
            "lines_of_descent": len(lines),
            "largest_line_share": (round(max(lines.values()) / len(members), 3)
                                   if members else None),
            "edit_kinds": dict(sorted(kinds.items())),
            "parents_from_incumbent": (round(sum(1 for v in choices.values() if v) / len(choices), 3)
                                       if choices else None),
            "children": len(choices),
            "budget": {
                "train_scorings": self.evaluations,
                "val_scorings": sum(int(c.get(task_module.VAL, 0)) for c in counters),
                "test_scorings": sum(int(c.get(task_module.TEST, 0)) for c in counters),
                "rollouts": self.rollouts,
                "tokens": snapshot.get("tokens"),
                "known_tokens": snapshot.get("known_tokens"),
                "elapsed_s": snapshot.get("elapsed_s"),
            },
        }

    def _write_analysis(self) -> None:
        diagnosis = str(getattr(self.optimizer, "last_diagnosis", "") or "")
        if not diagnosis:
            return
        considered = str(getattr(self.optimizer, "last_considered", "") or "")
        path = self.root / "analysis" / f"generation-{self.generation}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            f"# Generation {self.generation} — {self.optimizer.name}\n\n{diagnosis}\n"
            + (f"\n## Considered\n\n{considered}\n" if considered else "")
        )

    def _append_rejections(self, rejections: Sequence[Rejection]) -> None:
        if not rejections:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / "rejections.jsonl").open("a") as handle:
            for rejection in rejections:
                handle.write(
                    json.dumps(
                        {
                            "attempt": rejection.attempt,
                            "edit": rejection.edit,
                            "rationale": rejection.rationale,
                            "reasons": rejection.reasons,
                            "codes": rejection.codes(),
                            # The candidate a slim repair call made of it, or empty.
                            "repaired": rejection.repaired,
                        },
                        default=str,
                    )
                    + "\n"
                )
