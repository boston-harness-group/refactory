"""Confidence intervals and paired comparisons for the final test evaluation.

Domain-free: nothing here reaches a proposer or selection decision; the numbers
are for a person reading the report.
"""

from __future__ import annotations

import math
import random
from typing import Sequence


# -- confidence intervals ---------------------------------------------------

_Z95 = 1.96  # normal quantile for a 95% two-sided CI


def wilson_interval(successes: int, total: int) -> tuple[float, float]:
    """Wilson score interval for a proportion (95%).

    Works with as few as one trial and never produces an interval outside [0, 1].
    """
    if total <= 0:
        return (0.0, 1.0)
    z2 = _Z95 ** 2
    p = successes / total
    denom = 1 + z2 / total
    centre = (p + z2 / (2 * total)) / denom
    half = _Z95 * math.sqrt((p * (1 - p) + z2 / (4 * total)) / total) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    n_resamples: int = 10_000,
    rng: random.Random | None = None,
) -> tuple[float, float, float]:
    """Bootstrap 95% CI of the mean.

    Returns ``(mean, ci_low, ci_high)``.
    """
    rng = rng or random.Random(42)
    n = len(values)
    if n == 0:
        return (0.0, 0.0, 0.0)
    if n == 1:
        return (values[0], values[0], values[0])
    overall = sum(values) / n
    means = sorted(
        sum(rng.choices(values, k=n)) / n for _ in range(n_resamples)
    )
    lo = means[int(n_resamples * 0.025)]
    hi = means[int(n_resamples * 0.975)]
    return (overall, lo, hi)


# -- paired comparisons -----------------------------------------------------

def paired_bootstrap_ci(
    a_scores: Sequence[float],
    b_scores: Sequence[float],
    *,
    n_resamples: int = 10_000,
    rng: random.Random | None = None,
) -> tuple[float, float, float]:
    """Bootstrap 95% CI of the paired difference (a - b) over items.

    Returns ``(mean_diff, ci_low, ci_high)``.
    Both sequences must have the same length (paired items).
    """
    rng = rng or random.Random(42)
    n = len(a_scores)
    if n == 0:
        return (0.0, 0.0, 0.0)
    diffs = [a - b for a, b in zip(a_scores, b_scores)]
    overall = sum(diffs) / n
    if n == 1:
        return (overall, overall, overall)
    means = sorted(
        sum(rng.choices(diffs, k=n)) / n for _ in range(n_resamples)
    )
    lo = means[int(n_resamples * 0.025)]
    hi = means[int(n_resamples * 0.975)]
    return (overall, lo, hi)


def mcnemar_exact_p(
    a_scores: Sequence[float],
    b_scores: Sequence[float],
    *,
    threshold: float = 0.5,
) -> float | None:
    """Exact McNemar p-value (two-sided) for binary item outcomes.

    An item is a success when its score >= ``threshold``.
    Returns ``None`` when outcomes are not binary (scores not in {0, 1} or
    close to 0 or 1) or the discordant count is 0.
    """
    n = len(a_scores)
    if n == 0 or any(min(abs(s), abs(s - 1.0)) > 1e-9 for s in (*a_scores, *b_scores)):
        return None
    b_plus = 0  # a wrong, b right
    c_plus = 0  # a right, b wrong
    for a, b in zip(a_scores, b_scores):
        a_ok = a >= threshold
        b_ok = b >= threshold
        if a_ok and not b_ok:
            c_plus += 1
        elif b_ok and not a_ok:
            b_plus += 1
    total = b_plus + c_plus
    if total == 0:
        return None
    k = min(b_plus, c_plus)
    p = 2.0 * _binom_cdf(k, total, 0.5)
    return min(p, 1.0)


def _binom_cdf(k: int, n: int, p: float) -> float:
    """Cumulative binomial probability P(X <= k) for X ~ Bin(n, p)."""
    total = 0.0
    for i in range(k + 1):
        total += _binom_pmf(i, n, p)
    return total


def _binom_pmf(k: int, n: int, p: float) -> float:
    """Binomial probability mass function."""
    return math.comb(n, k) * (p ** k) * ((1 - p) ** (n - k))


# -- aggregation for FinalEvaluation ----------------------------------------

def score_summary(
    item_scores_per_pass: list[list[float]],
) -> dict:
    """Summarise multiple test passes into mean, CI and item-level outcomes.

    ``item_scores_per_pass`` is a list of passes, each a list of per-item
    scores (same items in the same order across passes).

    Returns a dict with ``mean``, ``ci_low``, ``ci_high`` and
    ``item_means`` (per-item mean across passes).
    """
    n_passes = len(item_scores_per_pass)
    if n_passes == 0:
        return {"mean": None, "ci_low": None, "ci_high": None, "item_means": []}
    n_items = len(item_scores_per_pass[0])
    if n_items == 0:
        return {"mean": None, "ci_low": None, "ci_high": None, "item_means": []}

    item_means = []
    for i in range(n_items):
        vals = [item_scores_per_pass[p][i] for p in range(n_passes)]
        item_means.append(sum(vals) / len(vals))

    overall_mean = sum(item_means) / n_items

    if n_passes == 1:
        binary = all(s in (0.0, 1.0) for s in item_means)
        if binary:
            successes = sum(1 for s in item_means if s >= 0.5)
            ci_low, ci_high = wilson_interval(successes, n_items)
        else:
            _, ci_low, ci_high = bootstrap_mean_ci(item_means)
    else:
        _, ci_low, ci_high = bootstrap_mean_ci(item_means)

    return {
        "mean": overall_mean,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "item_means": item_means,
    }


def paired_comparison(
    candidate_items: list[float],
    seed_items: list[float],
) -> dict:
    """Paired comparison of a candidate vs the seed on the same items.

    Returns ``diff``, ``ci_low``, ``ci_high`` (bootstrap 95% CI of the
    per-item difference) and ``mcnemar_p`` (exact McNemar when outcomes
    are binary, else ``None``).
    """
    if not candidate_items or not seed_items:
        return {"diff": None, "ci_low": None, "ci_high": None, "mcnemar_p": None}
    diff, ci_low, ci_high = paired_bootstrap_ci(candidate_items, seed_items)
    p = mcnemar_exact_p(candidate_items, seed_items)
    return {"diff": diff, "ci_low": ci_low, "ci_high": ci_high, "mcnemar_p": p}
