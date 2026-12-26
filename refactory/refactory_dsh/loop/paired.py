"""Paired-test selector for the validation gate.

``selection: paired`` re-scores the incumbent each round and accepts a
candidate only when a one-sided paired test on same-round per-item val
scores beats the incumbent, with Holm-Bonferroni correction across the
round's candidates at ``paired_alpha`` (default 0.10).

**How the test works.**  Each round, every candidate and the incumbent
are scored on val once.  The test compares the candidate's per-item
scores from that round against the incumbent's per-item scores from the
same round — a proper paired comparison on the same val items.

For binary outcomes (all scores in {0, 1}), the test is an exact
one-sided McNemar test on the discordant pairs.  For graded scores, it
is an exact (n ≤ 20) or Monte Carlo (n > 20) one-sided sign-flip
permutation test on per-item differences.

Both tests are valid by construction: under H₀ (candidate and incumbent
drawn from the same process), discordant-pair directions (McNemar) or
difference signs (sign-flip) are equally likely, so the test has the
correct size for any item-score distribution.

**Holm-Bonferroni correction.**  When a round has *k* candidates, raw
p-values are adjusted by the Holm step-down procedure, controlling the
family-wise error rate at alpha.

Accumulated incumbent evidence is stored for reporting only and does not
enter the test.

All per-item data stays inside the selector; only aggregate val scores
(as today) reach the proposer.
"""

from __future__ import annotations

import math
import random
import statistics
from typing import Any, Sequence

from refactory_dsh.optim import Candidate
from refactory_dsh.outerloop import (
    EvalRequest,
    OuterLoopError,
    Run,
    ValidationGate,
)
from refactory_dsh.loop.gating import _val_occasion_mean


# ── McNemar exact one-sided test (binary outcomes) ─────────────────────


def _mcnemar_greater(
    cand_scores: dict[str, float],
    inc_scores: dict[str, float],
) -> tuple[float, float]:
    """Exact one-sided McNemar test on discordant pairs.

    H₁: candidate solves more items than incumbent.
    Returns ``(b − c, p_value)`` where *b* is candidate-only successes
    and *c* is incumbent-only successes.
    """
    b = c = 0
    for item_id in sorted(set(cand_scores) & set(inc_scores)):
        cs, is_ = cand_scores[item_id], inc_scores[item_id]
        if cs > 0.5 and is_ <= 0.5:
            b += 1
        elif cs <= 0.5 and is_ > 0.5:
            c += 1
    n = b + c
    if n == 0:
        return 0.0, 1.0
    p = sum(math.comb(n, k) for k in range(b, n + 1)) * 0.5 ** n
    return float(b - c), p


# ── Sign-flip permutation test (graded scores) ────────────────────────


def _signflip_greater(
    diffs: list[float],
    n_mc: int = 10000,
    rng_seed: int = 0,
) -> tuple[float, float]:
    """One-sided sign-flip permutation test for paired differences.

    H₁: positive location shift.  Returns ``(sum_diffs, p_value)``.
    Exact for *n* ≤ 20 non-zero differences, Monte Carlo otherwise.
    """
    nonzero = [d for d in diffs if abs(d) > 1e-12]
    n = len(nonzero)
    if n == 0:
        return 0.0, 1.0

    observed = sum(nonzero)
    abs_diffs = [abs(d) for d in nonzero]

    if n <= 20:
        total = 1 << n
        count_ge = 0
        for mask in range(total):
            t = sum(abs_diffs[i] * (1 if mask & (1 << i) else -1)
                    for i in range(n))
            if t >= observed - 1e-9:
                count_ge += 1
        return observed, count_ge / total

    rng = random.Random(rng_seed)
    count_ge = 1
    for _ in range(n_mc):
        t = sum(a * rng.choice((-1, 1)) for a in abs_diffs)
        if t >= observed - 1e-9:
            count_ge += 1
    return observed, count_ge / (n_mc + 1)


# ── Two-sided sign-flip test, item-keyed ─────────────────────────────


def signflip_twosided(
    scores_a: dict[str, float | list[float]],
    scores_b: dict[str, float | list[float]],
    *,
    n_mc: int = 10000,
    rng_seed: int = 42,
) -> dict[str, Any]:
    """Two-sided item-keyed sign-flip permutation test.

    Each input maps item id to a score (or a list of per-seed scores,
    averaged per item first).  Only ids present in both are paired;
    the rest are dropped.

    Returns ``{"mean_diff", "p_value", "n_paired", "n_dropped"}``.
    Exact enumeration for n_nonzero ≤ 20, Monte Carlo above that
    with a pinned ``rng_seed``.
    """
    shared = sorted(set(scores_a) & set(scores_b))
    n_dropped = len(set(scores_a) | set(scores_b)) - len(shared)
    if not shared:
        return {"mean_diff": 0.0, "p_value": 1.0, "n_paired": 0, "n_dropped": n_dropped}

    def _mean(v: float | list[float]) -> float:
        if isinstance(v, list):
            return sum(v) / len(v) if v else 0.0
        return float(v)

    diffs = [_mean(scores_a[k]) - _mean(scores_b[k]) for k in shared]
    nonzero = [d for d in diffs if abs(d) > 1e-12]
    n = len(nonzero)
    mean_diff = sum(diffs) / len(diffs)
    if n == 0:
        return {"mean_diff": mean_diff, "p_value": 1.0,
                "n_paired": len(shared), "n_dropped": n_dropped}

    observed = abs(sum(nonzero))
    abs_diffs = [abs(d) for d in nonzero]

    if n <= 20:
        total = 1 << n
        count_ge = 0
        for mask in range(total):
            t = abs(sum(abs_diffs[i] * (1 if mask & (1 << i) else -1)
                        for i in range(n)))
            if t >= observed - 1e-9:
                count_ge += 1
        p_value = count_ge / total
    else:
        rng = random.Random(rng_seed)
        count_ge = 1
        for _ in range(n_mc):
            t = abs(sum(a * rng.choice((-1, 1)) for a in abs_diffs))
            if t >= observed - 1e-9:
                count_ge += 1
        p_value = count_ge / (n_mc + 1)

    return {"mean_diff": mean_diff, "p_value": p_value,
            "n_paired": len(shared), "n_dropped": n_dropped}


def holm_adjust(raw_pvalues: list[float]) -> list[float]:
    """Holm step-down adjusted p-values.

    Returns adjusted p-values (monotonically non-decreasing in the sorted
    order, capped at 1.0).  An adjusted p below alpha means the null is
    rejected at family-wise rate alpha.
    """
    k = len(raw_pvalues)
    if k == 0:
        return []
    indexed = sorted(range(k), key=lambda i: raw_pvalues[i])
    adjusted = [0.0] * k
    running_max = 0.0
    for rank, orig_idx in enumerate(indexed):
        adj = raw_pvalues[orig_idx] * (k - rank)
        running_max = max(running_max, adj)
        adjusted[orig_idx] = min(running_max, 1.0)
    return adjusted


# ── Paired test dispatch ──────────────────────────────────────────────


def _is_binary(scores: dict[str, float]) -> bool:
    return all(abs(v) < 1e-9 or abs(v - 1.0) < 1e-9 for v in scores.values())


def paired_test(
    cand_scores: dict[str, float],
    inc_scores: dict[str, float],
    alpha: float = 0.10,
) -> tuple[bool, float, float]:
    """One-sided paired test: candidate's same-round per-item scores > incumbent's.

    Uses an exact McNemar test for binary outcomes, or an exact/Monte Carlo
    sign-flip permutation test for graded scores.

    Returns ``(keep, test_statistic, p_value)``.
    """
    shared = sorted(set(cand_scores) & set(inc_scores))
    if not shared:
        return False, 0.0, 1.0

    cand_shared = {k: cand_scores[k] for k in shared}
    inc_shared = {k: inc_scores[k] for k in shared}

    if _is_binary(cand_shared) and _is_binary(inc_shared):
        stat, p = _mcnemar_greater(cand_shared, inc_shared)
    else:
        diffs = [cand_scores[item] - inc_scores[item] for item in shared]
        stat, p = _signflip_greater(diffs)

    return p < alpha, stat, p


# ── Holm-Bonferroni correction ────────────────────────────────────────


def holm_bonferroni(
    raw_pvalues: list[float],
    alpha: float,
) -> list[bool]:
    """Holm step-down correction for family-wise error control.

    Returns a boolean for each p-value: ``True`` when the null is
    rejected at the family-wise rate *alpha*.
    """
    k = len(raw_pvalues)
    if k == 0:
        return []
    indexed = sorted(range(k), key=lambda i: raw_pvalues[i])
    rejected = [False] * k
    for rank, orig_idx in enumerate(indexed):
        if raw_pvalues[orig_idx] <= alpha / (k - rank):
            rejected[orig_idx] = True
        else:
            break
    return rejected


# ── Per-item val evidence accumulator (reporting only) ─────────────────


class PairedEvidence:
    """Accumulates per-item val scores for each candidate across runs.

    Used for reporting and journaling only — the paired test itself
    compares same-round single-run scores, not accumulated means.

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


# ── The selector ──────────────────────────────────────────────────────

_Selector = None
_ValGatedSelector = None


def _ensure_base():
    global _Selector, _ValGatedSelector
    if _Selector is None:
        from refactory_dsh.loop.gating import _Selector as _S, _ValGatedSelector as _VGS
        _Selector = _S
        _ValGatedSelector = _VGS


class PairedSelector:
    """``paired``: accept a candidate only when a one-sided paired test on
    same-round per-item val scores beats the incumbent, with Holm-Bonferroni
    correction across the round's candidates.

    The incumbent is re-scored each round for a proper paired comparison.
    Among several candidates that pass, the one with the best paired margin
    is kept.  Parents are the pool, as under ``pool``.
    """

    def __init__(self, alpha: float = 0.10) -> None:
        self.alpha = alpha
        self.evidence = PairedEvidence()

    def _load_evidence(self, loop: Any) -> None:
        saved = (loop._strategy_state.get("val_gate") or {}).get("paired_evidence")
        if saved:
            self.evidence.load_state_dict(saved)

    def _store_evidence(self, loop: Any) -> None:
        vg = loop._strategy_state.setdefault("val_gate", {})
        vg["paired_evidence"] = self.evidence.state_dict()

    def _record_latest_item_scores(self, candidate_id: str, loop: Any) -> None:
        """Record the latest val occasion's item_scores into evidence."""
        part_results = loop._part_results.get(candidate_id, {}).get("val", [])
        if not part_results:
            return
        latest = next(
            (o for o in reversed(part_results)
             if not o.get("budget_stopped") and not o.get("rescore")
             and o.get("score") is not None),
            None,
        )
        if latest is None:
            return
        item_scores = latest.get("item_scores", [])
        if item_scores:
            self.evidence.add(candidate_id, item_scores)

    @staticmethod
    def _latest_item_scores(loop: Any, candidate_id: str) -> dict[str, float]:
        """Item scores from the most recent completed val occasion.
        CLI rescores are excluded: they are post-hoc."""
        for occasion in reversed(
            loop._part_results.get(candidate_id, {}).get("val", [])
        ):
            if occasion.get("budget_stopped") or occasion.get("rescore") or occasion.get("score") is None:
                continue
            item_scores = occasion.get("item_scores", [])
            if item_scores:
                return {str(entry[0]): float(entry[1]) for entry in item_scores}
        return {}

    def prefetch(self, loop: Any, run: Run, gate: ValidationGate,
                 pending: Sequence[Candidate]) -> None:
        self._load_evidence(loop)
        loop._prefetch_val(run, gate, pending)
        for c in pending:
            if c.id in gate.cache and not self.evidence.get(c.id):
                self._record_latest_item_scores(c.id, loop)

    def start(self, loop: Any, run: Run, gate: ValidationGate,
              seed: Candidate) -> None:
        gate.start(run, seed)
        self._record_latest_item_scores(seed.id, loop)
        self._store_evidence(loop)

    def round(self, loop: Any, run: Run, gate: ValidationGate,
              pending: Sequence[Candidate]) -> tuple[list[Candidate], list[Candidate]]:
        """Score each candidate on val, re-score the incumbent, then apply the
        paired test with Holm-Bonferroni correction.  Among passing candidates,
        keep the one with the best margin.
        """
        from refactory_dsh.outerloop import RoundStopped

        scored: list[tuple[Candidate, float]] = []
        error: OuterLoopError | None = None
        for candidate in pending:
            try:
                score, _cached = gate.score(run, candidate)
                scored.append((candidate, score))
                if not self.evidence.get(candidate.id):
                    self._record_latest_item_scores(candidate.id, loop)
            except OuterLoopError as exc:
                error = exc
                break

        cand_round_scores: dict[str, dict[str, float]] = {}
        for candidate, _ in scored:
            cand_round_scores[candidate.id] = self._latest_item_scores(
                loop, candidate.id)

        incumbent_id = gate.current_id
        if incumbent_id is not None:
            incumbent_cand = next(
                (c for c in loop.population if c.id == incumbent_id), None)
            if incumbent_cand is not None:
                try:
                    self._rescore_incumbent(loop, run, gate, incumbent_cand)
                except OuterLoopError:
                    pass

        inc_round_scores = (
            self._latest_item_scores(loop, incumbent_id)
            if incumbent_id else {}
        )

        test_results: list[tuple[Candidate, float, float, float]] = []
        raw_pvalues: list[float] = []

        for candidate, val_score in scored:
            cs = cand_round_scores.get(candidate.id, {})
            if not cs or not inc_round_scores:
                test_results.append((candidate, val_score, 0.0, 1.0))
                raw_pvalues.append(1.0)
                continue
            _, stat, p = paired_test(cs, inc_round_scores, alpha=self.alpha)
            test_results.append((candidate, val_score, stat, p))
            raw_pvalues.append(p)

        rejections = holm_bonferroni(raw_pvalues, self.alpha)

        passing: list[tuple[Candidate, float, float, float]] = []
        # A candidate that broke a limit of the run's objective never passes, and one
        # within them replaces an incumbent that is not, whatever the test says.
        replaces = not gate.eligible(gate.held(run, incumbent_id))
        for i, (candidate, val_score, stat, p) in enumerate(test_results):
            if gate.eligible(candidate) and (rejections[i] or replaces):
                passing.append((candidate, val_score, stat, p))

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

        evidence_summary: dict[str, Any] = {
            "incumbent": incumbent_id,
            "incumbent_runs": self.evidence.run_count(incumbent_id or ""),
            "holm_k": len(scored),
        }
        for i, (candidate, val_score, stat, p) in enumerate(test_results):
            evidence_summary[candidate.id] = {
                "val_score": val_score,
                "stat": round(stat, 4),
                "p_value": round(p, 6),
                "holm_reject": rejections[i],
            }

        best_val = loop.reported_val(gate.best_id, gate.best_score)
        loop._journal("paired_decision", epoch=loop.epoch,
                      alpha=self.alpha,
                      accepted=[c.id for c in accepted],
                      rejected=[c.id for c in rejected],
                      evidence=evidence_summary,
                      best=gate.best_id, best_val=best_val)
        loop._progress("paired_decision",
                       accepted=[c.id for c in accepted],
                       rejected=[c.id for c in rejected],
                       best_val=best_val)

        self._store_evidence(loop)

        if error is not None:
            raise RoundStopped(accepted, rejected, error)
        return accepted, rejected

    def _rescore_incumbent(self, loop: Any, run: Run, gate: ValidationGate,
                           incumbent: Candidate) -> None:
        """Re-run the incumbent on val and record evidence."""
        max_rollouts = getattr(loop.config, "max_rollouts", None)
        if max_rollouts is not None and loop.rollouts >= max_rollouts:
            raise OuterLoopError("rollout budget spent; skipping incumbent re-score")

        run.evaluate(incumbent, part="val", seed=gate.seed)
        self._record_latest_item_scores(incumbent.id, loop)
        part_results = loop._part_results.get(incumbent.id, {}).get("val", [])
        if part_results:
            latest = part_results[-1]
            if not latest.get("budget_stopped") and latest.get("score") is not None:
                gate.cache[incumbent.id] = latest["score"]
                if incumbent.id == gate.current_id:
                    gate.current_score = latest["score"]

    def parents(self, loop: Any, gate: ValidationGate) -> list[Candidate]:
        """Parents are the pool, as under ``pool``."""
        _ensure_base()
        pool = loop._judged_ranked() if loop._population_policy() else loop._pool()
        judged = set(loop._gate_accepted) | set(loop._gate_rejected)
        return pool + [c for c in loop._evaluated() if c.id in loop.kept and c.id in judged
                       and c not in pool and c.id not in loop.rejected]
