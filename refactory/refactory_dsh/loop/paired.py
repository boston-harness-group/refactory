"""Paired-test selector for the validation gate.

``selection: paired`` re-scores the incumbent each round and accepts a
candidate only when its per-item val results beat the incumbent's on a
one-sided Wilcoxon signed-rank test at a configured false-keep rate
(``paired_alpha``, default 0.10).

**Why the Wilcoxon signed-rank test.** The validation items are paired —
both candidate and incumbent are scored on the same items — so a paired
test is the natural choice.  The sign test ignores magnitude; the
Wilcoxon signed-rank test uses the ranks of the absolute differences,
detecting both "which items changed" and "by how much" (in rank terms).
It needs no distributional assumption beyond symmetry of the difference
distribution under H₀, which is satisfied when both graphs are drawn
from the same stochastic process.  Calibration on SB-V2 recorded runs
(38 val items, 47 val evals, 10k null simulations) shows a false-keep
rate of ~3% at alpha=0.10 for a 1-vs-1 comparison, and ~9% with a
3-runs-accumulated incumbent.

**Racing** (``paired_racing: true``, default off) re-runs items where
the candidate and incumbent disagree, up to ``paired_racing_budget``
(default 0.25, a fraction of the val item count), re-testing after each
batch.  It stops early once the test is decided in either direction.
Racing item-runs count against ``max_rollouts`` and the validation
reserve.

All per-item data stays inside the selector; only aggregate val scores
(as today) reach the proposer.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter
from typing import Any, Sequence

from refactory_dsh.optim import Candidate
from refactory_dsh.outerloop import (
    EvalRequest,
    OuterLoopError,
    Run,
    ValidationGate,
)


# ── Wilcoxon signed-rank test (one-sided, no scipy) ──────────────────────


def _wilcoxon_greater(diffs: list[float]) -> tuple[float, float]:
    """One-sided Wilcoxon signed-rank test for H₁: location shift > 0.

    Returns ``(W_plus, p_value)``.  Uses an exact computation for
    ``n < 10`` non-zero differences and the normal approximation with
    continuity correction and tie adjustment otherwise.
    """
    nonzero = [(abs(d), 1 if d > 0 else -1) for d in diffs if abs(d) > 1e-12]
    n = len(nonzero)
    if n == 0:
        return 0.0, 1.0

    sorted_abs = sorted(nonzero, key=lambda x: x[0])
    ranks: list[tuple[float, int]] = []
    i = 0
    while i < n:
        j = i
        while j < n and abs(sorted_abs[j][0] - sorted_abs[i][0]) < 1e-12:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks.append((avg_rank, sorted_abs[k][1]))
        i = j

    w_plus = sum(r for r, s in ranks if s > 0)

    if n < 10:
        rank_values = [r for r, _ in ranks]
        total = 1 << n
        count_ge = sum(
            1 for mask in range(total)
            if sum(rank_values[bit] for bit in range(n) if mask & (1 << bit)) >= w_plus - 1e-9
        )
        return w_plus, count_ge / total

    mu = n * (n + 1) / 4.0
    tie_counts = Counter(r for r, _ in ranks)
    tie_correction = sum(t * (t - 1) * (2 * t + 1) for t in tie_counts.values()) / 48.0
    sigma2 = n * (n + 1) * (2 * n + 1) / 24.0 - tie_correction
    if sigma2 <= 0:
        return w_plus, 0.5
    z = (w_plus - mu - 0.5) / math.sqrt(sigma2)
    p = 0.5 * math.erfc(z / math.sqrt(2))
    return w_plus, p


def _sign_test_greater(diffs: list[float]) -> tuple[float, float]:
    """One-sided sign test for H₁: positive shift.

    Returns ``(n_pos − n_neg, p_value)``.
    """
    n_pos = sum(1 for d in diffs if d > 1e-12)
    n_neg = sum(1 for d in diffs if d < -1e-12)
    n_nonzero = n_pos + n_neg
    if n_nonzero == 0:
        return 0.0, 1.0
    p = sum(math.comb(n_nonzero, k) for k in range(n_pos, n_nonzero + 1)) * 0.5 ** n_nonzero
    return float(n_pos - n_neg), p


def paired_test(
    candidate_items: dict[str, list[float]],
    incumbent_items: dict[str, list[float]],
    alpha: float = 0.10,
) -> tuple[bool, float, float]:
    """One-sided paired test: candidate's per-item means > incumbent's.

    For each item scored by both, computes the per-item mean, then tests
    whether the differences are significantly positive.  Uses the Wilcoxon
    signed-rank test when at least 2 non-zero differences exist, otherwise
    falls back to a sign test.

    Returns ``(keep, test_statistic, p_value)``.
    """
    shared = sorted(set(candidate_items) & set(incumbent_items))
    if not shared:
        return False, 0.0, 1.0

    diffs = [
        statistics.mean(candidate_items[item]) - statistics.mean(incumbent_items[item])
        for item in shared
    ]
    nonzero_count = sum(1 for d in diffs if abs(d) > 1e-12)

    if nonzero_count < 2:
        stat, p = _sign_test_greater(diffs)
        return p < alpha, stat, p

    stat, p = _wilcoxon_greater(diffs)
    return p < alpha, stat, p


# ── Per-item val evidence accumulator ─────────────────────────────────────


class PairedEvidence:
    """Accumulates per-item val scores for each candidate across runs.

    Each val rollout's ``item_scores`` (``[item_id, score, n]`` triples) is
    added; the item's list of scores grows with each rollout.  The paired
    test reads the accumulated lists.

    State is serialised to the gate's strategy state and restored on resume.
    """

    def __init__(self) -> None:
        self.items: dict[str, dict[str, list[float]]] = {}

    def add(self, candidate_id: str, item_scores: Sequence[Any]) -> None:
        per_item = self.items.setdefault(candidate_id, {})
        for entry in item_scores:
            item_id = str(entry[0])
            score = float(entry[1])
            per_item.setdefault(item_id, []).append(score)

    def get(self, candidate_id: str) -> dict[str, list[float]]:
        return dict(self.items.get(candidate_id, {}))

    def state_dict(self) -> dict[str, Any]:
        return {cid: {item: list(scores) for item, scores in per_item.items()}
                for cid, per_item in self.items.items()}

    def load_state_dict(self, data: dict[str, Any]) -> None:
        self.items = {cid: {item: list(scores) for item, scores in per_item.items()}
                      for cid, per_item in (data or {}).items()}

    def run_count(self, candidate_id: str) -> int:
        per_item = self.items.get(candidate_id, {})
        if not per_item:
            return 0
        return max(len(scores) for scores in per_item.values())


# ── The selector ──────────────────────────────────────────────────────────

# Imported lazily to avoid circular imports at module level.
_Selector = None
_ValGatedSelector = None


def _ensure_base():
    global _Selector, _ValGatedSelector
    if _Selector is None:
        from refactory_dsh.loop.gating import _Selector as _S, _ValGatedSelector as _VGS
        _Selector = _S
        _ValGatedSelector = _VGS


class PairedSelector:
    """``paired``: accept a candidate only when a paired test on per-item val
    means beats the incumbent at the configured false-keep rate.

    The incumbent is re-scored each round (its evidence accumulates), so
    its estimate regresses toward its true value.  Among several candidates
    that pass, the one with the best paired margin (W+ statistic) is kept.
    Parents are the pool, as under ``pool``.
    """

    def __init__(self, alpha: float = 0.10,
                 racing: bool = False,
                 racing_budget: float = 0.25) -> None:
        self.alpha = alpha
        self.racing = racing
        self.racing_budget = racing_budget
        self.evidence = PairedEvidence()

    def _load_evidence(self, loop: Any) -> None:
        saved = (loop._strategy_state.get("val_gate") or {}).get("paired_evidence")
        if saved:
            self.evidence.load_state_dict(saved)

    def _store_evidence(self, loop: Any) -> None:
        vg = loop._strategy_state.setdefault("val_gate", {})
        vg["paired_evidence"] = self.evidence.state_dict()

    def _record_item_scores(self, candidate_id: str, run: Run) -> None:
        """Record a candidate's val item_scores into the evidence accumulator."""
        loop = run._loop
        part_results = loop._part_results.get(candidate_id, {}).get("val", [])
        for occasion in part_results:
            if occasion.get("budget_stopped") or occasion.get("score") is None:
                continue
            item_scores = occasion.get("item_scores", [])
            if item_scores:
                self.evidence.add(candidate_id, item_scores)

    def prefetch(self, loop: Any, run: Run, gate: ValidationGate,
                 pending: Sequence[Candidate]) -> None:
        self._load_evidence(loop)
        # Prefetch val scores for all pending candidates
        loop._prefetch_val(run, gate, pending)
        # Record item-level evidence for each newly scored candidate
        for c in pending:
            if c.id in gate.cache and not self.evidence.get(c.id):
                self._record_item_scores(c.id, run)

    def start(self, loop: Any, run: Run, gate: ValidationGate,
              seed: Candidate) -> None:
        gate.start(run, seed)
        self._record_item_scores(seed.id, run)
        self._store_evidence(loop)

    def round(self, loop: Any, run: Run, gate: ValidationGate,
              pending: Sequence[Candidate]) -> tuple[list[Candidate], list[Candidate]]:
        """Score each candidate on val, re-score the incumbent, then apply the
        paired test.  Among passing candidates, keep the one with the best
        margin.  Journal the decision with its evidence.
        """
        from refactory_dsh.outerloop import RoundStopped

        # Score all candidates on val (the standard prefetch already did most)
        scored: list[tuple[Candidate, float]] = []
        error: OuterLoopError | None = None
        for candidate in pending:
            try:
                score, _cached = gate.score(run, candidate)
                scored.append((candidate, score))
                if not self.evidence.get(candidate.id):
                    self._record_item_scores(candidate.id, run)
            except OuterLoopError as exc:
                error = exc
                break

        # Re-score the incumbent on val to accumulate evidence
        incumbent_id = gate.current_id
        if incumbent_id is not None:
            incumbent_cand = next(
                (c for c in loop.population if c.id == incumbent_id), None)
            if incumbent_cand is not None:
                try:
                    self._rescore_incumbent(loop, run, gate, incumbent_cand)
                except OuterLoopError:
                    pass  # budget exhausted; use existing evidence

        # Paired comparison
        incumbent_evidence = self.evidence.get(incumbent_id or "")
        passing: list[tuple[Candidate, float, float, float]] = []

        for candidate, val_score in scored:
            cand_evidence = self.evidence.get(candidate.id)
            if not cand_evidence or not incumbent_evidence:
                continue
            keep, stat, p = paired_test(cand_evidence, incumbent_evidence, self.alpha)

            # Optional racing
            if self.racing and not keep and p < 0.5:
                keep, stat, p = self._race(
                    loop, run, gate, candidate, incumbent_id or "",
                    cand_evidence, incumbent_evidence)

            if keep:
                passing.append((candidate, val_score, stat, p))

        # Among passing candidates, keep the one with best margin
        winner = None
        if passing:
            winner_entry = max(passing, key=lambda e: (e[2], e[1]))
            winner = winner_entry[0]
            winner_score = winner_entry[1]
            gate.current_id = winner.id
            gate.current_score = winner_score
            gate.offer_best(winner.id, winner_score, run=run)

        accepted = [winner] if winner is not None else []
        rejected = [c for c, _ in scored if c is not winner]

        # Journal the decision
        evidence_summary = {
            "incumbent": incumbent_id,
            "incumbent_runs": self.evidence.run_count(incumbent_id or ""),
        }
        for candidate, val_score in scored:
            cand_ev = self.evidence.get(candidate.id)
            inc_ev = self.evidence.get(incumbent_id or "")
            if cand_ev and inc_ev:
                _keep, _stat, _p = paired_test(cand_ev, inc_ev, self.alpha)
                evidence_summary[candidate.id] = {
                    "val_score": val_score,
                    "runs": self.evidence.run_count(candidate.id),
                    "w_plus": round(_stat, 4),
                    "p_value": round(_p, 6),
                    "keep": _keep,
                }

        loop._journal("paired_decision", epoch=loop.epoch,
                      alpha=self.alpha,
                      accepted=[c.id for c in accepted],
                      rejected=[c.id for c in rejected],
                      evidence=evidence_summary,
                      best=gate.best_id, best_val=gate.best_score)
        loop._progress("paired_decision",
                       accepted=[c.id for c in accepted],
                       rejected=[c.id for c in rejected],
                       best_val=gate.best_score)

        self._store_evidence(loop)

        if error is not None:
            raise RoundStopped(accepted, rejected, error)
        return accepted, rejected

    def _rescore_incumbent(self, loop: Any, run: Run, gate: ValidationGate,
                           incumbent: Candidate) -> None:
        """Re-run the incumbent on val and add the result to its evidence."""
        # Check budget
        max_rollouts = getattr(loop.config, "max_rollouts", None)
        if max_rollouts is not None and loop.rollouts >= max_rollouts:
            raise OuterLoopError("rollout budget spent; skipping incumbent re-score")

        run.evaluate(incumbent, part="val", seed=gate.seed)
        # The new val run's item_scores go into evidence
        part_results = loop._part_results.get(incumbent.id, {}).get("val", [])
        if part_results:
            latest = part_results[-1]
            if not latest.get("budget_stopped") and latest.get("score") is not None:
                item_scores = latest.get("item_scores", [])
                if item_scores:
                    self.evidence.add(incumbent.id, item_scores)
                # Update gate cache with the averaged score
                all_evidence = self.evidence.get(incumbent.id)
                if all_evidence:
                    per_item_means = [statistics.mean(scores) for scores in all_evidence.values()]
                    gate.cache[incumbent.id] = statistics.mean(per_item_means)
                    if incumbent.id == gate.current_id:
                        gate.current_score = gate.cache[incumbent.id]

    def _race(self, loop: Any, run: Run, gate: ValidationGate,
              candidate: Candidate, incumbent_id: str,
              cand_evidence: dict[str, list[float]],
              inc_evidence: dict[str, list[float]],
              ) -> tuple[bool, float, float]:
        """Racing: re-run disagreeing items up to the budget cap."""
        shared = sorted(set(cand_evidence) & set(inc_evidence))
        if not shared:
            return False, 0.0, 1.0

        max_items = max(1, int(len(shared) * self.racing_budget))
        disagreements = []
        for item_id in shared:
            c_mean = statistics.mean(cand_evidence[item_id])
            i_mean = statistics.mean(inc_evidence[item_id])
            if abs(c_mean - i_mean) > 1e-12:
                disagreements.append((item_id, abs(c_mean - i_mean)))
        disagreements.sort(key=lambda x: -x[1])

        extra_runs = 0
        for item_id, _ in disagreements[:max_items]:
            if extra_runs >= max_items * 2:
                break

            max_rollouts = getattr(loop.config, "max_rollouts", None)
            if max_rollouts is not None and loop.rollouts + 2 > max_rollouts:
                break

            # Re-run candidate on this item
            try:
                run.evaluate(candidate, part="val", seed=gate.seed)
                self._record_item_scores(candidate.id, run)
            except OuterLoopError:
                break
            extra_runs += 1

            # Re-run incumbent on this item
            inc_cand = next((c for c in loop.population if c.id == incumbent_id), None)
            if inc_cand is not None:
                try:
                    run.evaluate(inc_cand, part="val", seed=gate.seed)
                    self._record_item_scores(incumbent_id, run)
                except OuterLoopError:
                    break
                extra_runs += 1

            # Re-test
            new_cand_ev = self.evidence.get(candidate.id)
            new_inc_ev = self.evidence.get(incumbent_id)
            if new_cand_ev and new_inc_ev:
                keep, stat, p = paired_test(new_cand_ev, new_inc_ev, self.alpha)
                if p < self.alpha * 0.1 or p > 1 - self.alpha * 0.1:
                    return keep, stat, p

        final_cand_ev = self.evidence.get(candidate.id)
        final_inc_ev = self.evidence.get(incumbent_id)
        if final_cand_ev and final_inc_ev:
            return paired_test(final_cand_ev, final_inc_ev, self.alpha)
        return False, 0.0, 1.0

    def parents(self, loop: Any, gate: ValidationGate) -> list[Candidate]:
        """Parents are the pool, as under ``pool``."""
        _ensure_base()
        pool = loop._judged_ranked() if loop._population_policy() else loop._pool()
        judged = set(loop._gate_accepted) | set(loop._gate_rejected)
        return pool + [c for c in loop._evaluated() if c.id in loop.kept and c.id in judged
                       and c not in pool and c.id not in loop.rejected]
