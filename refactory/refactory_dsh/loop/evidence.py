"""Accumulated score evidence across repeated evaluations of one candidate.

A candidate may be evaluated more than once: its initial train scoring, then
re-scores on later epochs' train samples (fresh evidence).  This module
aggregates every evaluation's per-item results into a single estimate:

- **Aggregate per item first** so that different train samples/minibatches
  combine correctly: each item's score is averaged over every evaluation that
  scored it, then the candidate's aggregate score is the mean of those per-item
  means.  This is the standard "average over items, not over batches" estimator.
- **n** is the number of distinct evaluations (initial + re-scores).
- **Standard error** (n >= 2):
  ``SE = sample_stdev(per_evaluation_means) / sqrt(n)``
  where each per-evaluation mean is the mean of that evaluation's item scores.
  This measures how much the candidate's score varies across different train
  samples.

Nothing here changes any selection decision.  ``Candidate.score`` and the
leaderboard ranking stay as they are; this module only adds statistics for
display in the report and the proposer's request.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class ScoreEvidence:
    """Accumulated evidence for one candidate's train score."""
    candidate_id: str
    aggregate_score: float
    n: int
    se: float | None
    per_eval_means: tuple[float, ...]

    def fmt(self, parsimony_cost: float = 0.0) -> str:
        """Format as ``'0.270 ± 0.030 (n=4)'`` or ``'0.318 (n=1)'``.

        ``parsimony_cost`` is subtracted from the aggregate, matching
        ``Candidate.score = raw - parsimony * nodes``.
        """
        adj = self.aggregate_score - parsimony_cost
        base = f"{adj:.3f}"
        if self.se is not None:
            return f"{base} ± {self.se:.3f} (n={self.n})"
        return f"{base} (n={self.n})"


def compute_evidence(
    candidate_id: str,
    train_item_records: Mapping[str, Sequence[Mapping[str, Any]]],
    records_by_epoch: Mapping[str, Mapping[int, Sequence[Mapping[str, Any]]]],
) -> ScoreEvidence | None:
    """Aggregate a candidate's scores across all its evaluations.

    Returns ``None`` when the candidate has no scored items at all.
    """
    all_evals = _collect_evaluations(candidate_id, train_item_records,
                                     records_by_epoch)
    if not all_evals:
        return None

    per_eval_means: list[float] = []
    per_item_totals: dict[str, list[float]] = {}

    for records in all_evals:
        scores = []
        for r in records:
            s = r.get("score")
            if isinstance(s, (int, float)) and not isinstance(s, bool):
                scores.append(float(s))
                item_id = str(r.get("id", ""))
                if item_id:
                    per_item_totals.setdefault(item_id, []).append(float(s))
        if scores:
            per_eval_means.append(sum(scores) / len(scores))

    if not per_eval_means:
        return None

    if per_item_totals:
        per_item_means = [sum(vs) / len(vs) for vs in per_item_totals.values()]
        aggregate = sum(per_item_means) / len(per_item_means)
    else:
        aggregate = sum(per_eval_means) / len(per_eval_means)

    n = len(per_eval_means)
    se = None
    if n >= 2:
        mean_of_means = sum(per_eval_means) / n
        variance = sum((m - mean_of_means) ** 2 for m in per_eval_means) / (n - 1)
        se = round(math.sqrt(variance / n), 6)

    return ScoreEvidence(
        candidate_id=candidate_id,
        aggregate_score=round(aggregate, 6),
        n=n,
        se=se,
        per_eval_means=tuple(round(m, 6) for m in per_eval_means),
    )


def _collect_evaluations(
    candidate_id: str,
    train_item_records: Mapping[str, Sequence[Mapping[str, Any]]],
    records_by_epoch: Mapping[str, Mapping[int, Sequence[Mapping[str, Any]]]],
) -> list[list[Mapping[str, Any]]]:
    """All distinct evaluation record lists for one candidate.

    ``records_by_epoch`` holds the records keyed by epoch (each re-score and,
    when fresh evidence is on, the initial evaluation).  ``train_item_records``
    holds the latest records (the most recent evaluation).  When the initial
    evaluation is not in ``records_by_epoch`` (no minibatch, fresh evidence
    off), the latest records are the only evaluation and ``records_by_epoch``
    holds only re-scores.  We collect all epoch-keyed evaluations plus, if the
    latest records differ from every epoch-keyed set, the latest as the initial.
    """
    epochs = records_by_epoch.get(candidate_id) or {}
    latest = list(train_item_records.get(candidate_id) or ())

    if not epochs and not latest:
        return []

    result: list[list[Mapping[str, Any]]] = []

    epoch_ids_sets: list[frozenset[str]] = []
    for epoch in sorted(epochs):
        recs = list(epochs[epoch])
        if recs:
            result.append(recs)
            epoch_ids_sets.append(frozenset(str(r.get("id", "")) for r in recs))

    if latest and not _same_records(latest, result):
        result.append(latest)

    return result


def _same_records(
    records: Sequence[Mapping[str, Any]],
    existing: Sequence[Sequence[Mapping[str, Any]]],
) -> bool:
    """Whether ``records`` is already represented in ``existing``."""
    if not existing:
        return False
    ids = frozenset(str(r.get("id", "")) for r in records)
    scores = {str(r.get("id", "")): r.get("score") for r in records}
    for other in existing:
        other_ids = frozenset(str(r.get("id", "")) for r in other)
        if ids == other_ids:
            other_scores = {str(r.get("id", "")): r.get("score") for r in other}
            if scores == other_scores:
                return True
    return False


def compute_all_evidence(
    train_item_records: Mapping[str, Sequence[Mapping[str, Any]]],
    records_by_epoch: Mapping[str, Mapping[int, Sequence[Mapping[str, Any]]]],
) -> dict[str, ScoreEvidence]:
    """Evidence for every candidate that has records."""
    result: dict[str, ScoreEvidence] = {}
    all_ids = set(train_item_records) | set(records_by_epoch)
    for cid in all_ids:
        ev = compute_evidence(cid, train_item_records, records_by_epoch)
        if ev is not None:
            result[cid] = ev
    return result


def noise_annotation(
    child_evidence: ScoreEvidence | None,
    parent_evidence: ScoreEvidence | None,
    child_score: float | None,
    parent_score: float | None,
    run_evidence: Mapping[str, ScoreEvidence] | None = None,
) -> str:
    """Annotate a score delta as within or outside noise.

    When both have n >= 2, uses 2 * SE_diff where
    ``SE_diff = sqrt(SE_child^2 + SE_parent^2)``.  When either is n=1,
    estimates noise from the run's other repeated evaluations if any exist
    (the median SE across all candidates with n >= 2), otherwise states plainly
    that the comparison is from single runs.
    """
    if child_score is None or parent_score is None:
        return ""
    delta = abs(child_score - parent_score)

    child_se = child_evidence.se if child_evidence else None
    parent_se = parent_evidence.se if parent_evidence else None

    if child_se is not None and parent_se is not None:
        se_diff = math.sqrt(child_se ** 2 + parent_se ** 2)
        if delta <= 2 * se_diff:
            return "within noise"
        return ""

    if run_evidence:
        ses = [ev.se for ev in run_evidence.values()
               if ev.se is not None and ev.n >= 2]
        if ses:
            median_se = sorted(ses)[len(ses) // 2]
            se_diff = median_se * math.sqrt(2)
            if delta <= 2 * se_diff:
                return "within noise (estimated)"
            return ""

    return "single run"


def noise_label(
    child_id: str | None,
    parent_id: str | None,
    child_score: float | None,
    parent_score: float | None,
    evidence_map: Mapping[str, Mapping[str, Any]],
) -> str:
    """Noise annotation from the serialised evidence map (``ProposalContext.score_evidence``).

    Returns a short label: ``"within noise"``, ``"within noise (estimated)"``,
    ``"single run"``, or ``""`` (outside noise / not applicable).
    """
    if not evidence_map or child_score is None or parent_score is None:
        return ""
    child_ev = _ev_from_map(evidence_map.get(child_id or ""))
    parent_ev = _ev_from_map(evidence_map.get(parent_id or ""))
    run_ev = {cid: ScoreEvidence(cid, d.get("aggregate", 0), d.get("n", 1),
                                  d.get("se"), ())
              for cid, d in evidence_map.items()
              if d.get("se") is not None and d.get("n", 1) >= 2}
    return noise_annotation(child_ev, parent_ev, child_score, parent_score,
                            run_ev or None)


def _ev_from_map(d: Mapping[str, Any] | None) -> ScoreEvidence | None:
    if d is None:
        return None
    return ScoreEvidence(
        candidate_id="",
        aggregate_score=d.get("aggregate", 0),
        n=d.get("n", 1),
        se=d.get("se"),
        per_eval_means=(),
    )
