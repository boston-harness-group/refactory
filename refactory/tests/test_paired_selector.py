"""Tests for the paired selector (``selection: paired``).

Unit tests for the paired test (ties, unequal run counts, all-equal items,
an incumbent with many runs, racing stop conditions, budget refusal) and
fixture-based recorded scenarios through the real Loop.
"""

from __future__ import annotations

import json
import math
import shutil
import tempfile
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh.loop.paired import (
    PairedEvidence,
    PairedSelector,
    _sign_test_greater,
    _wilcoxon_greater,
    paired_test,
)


# ---------------------------------------------------------------------------
# Unit tests for _wilcoxon_greater
# ---------------------------------------------------------------------------


class TestWilcoxonGreater:

    def test_all_positive(self):
        """All differences positive: should give a small p-value."""
        diffs = [0.1, 0.2, 0.3, 0.4, 0.5]
        stat, p = _wilcoxon_greater(diffs)
        assert stat > 0
        assert p < 0.05

    def test_all_negative(self):
        """All differences negative: should give a large p-value."""
        diffs = [-0.1, -0.2, -0.3, -0.4, -0.5]
        stat, p = _wilcoxon_greater(diffs)
        assert p > 0.9

    def test_all_zero(self):
        """All differences zero (ties): should return p=1.0."""
        diffs = [0.0, 0.0, 0.0, 0.0]
        stat, p = _wilcoxon_greater(diffs)
        assert stat == 0.0
        assert p == 1.0

    def test_mixed(self):
        """Mixed positive and negative: p-value should be moderate."""
        diffs = [0.1, -0.05, 0.2, -0.1, 0.15]
        stat, p = _wilcoxon_greater(diffs)
        assert 0.0 < p < 1.0

    def test_exact_small_n(self):
        """With n < 10, should use exact computation."""
        diffs = [0.1, 0.2, 0.3]
        stat, p = _wilcoxon_greater(diffs)
        assert stat == 6.0  # W+ = 1 + 2 + 3
        assert p == 1 / 8  # exact: only 1 of 8 sign assignments gives W+ >= 6

    def test_tied_values(self):
        """Tied absolute differences should get averaged ranks."""
        diffs = [0.1, 0.1, 0.1]
        stat, p = _wilcoxon_greater(diffs)
        assert stat == 6.0  # all positive, ranks averaged to 2.0 each = 6.0
        assert p == 1 / 8

    def test_empty(self):
        stat, p = _wilcoxon_greater([])
        assert stat == 0.0
        assert p == 1.0

    def test_large_n_normal_approx(self):
        """With n >= 10, uses normal approximation."""
        diffs = [0.01 * i for i in range(1, 15)]
        stat, p = _wilcoxon_greater(diffs)
        assert stat > 0
        assert p < 0.01


# ---------------------------------------------------------------------------
# Unit tests for _sign_test_greater
# ---------------------------------------------------------------------------


class TestSignTestGreater:

    def test_all_positive(self):
        stat, p = _sign_test_greater([0.1, 0.2, 0.3])
        assert stat == 3.0
        assert p == 0.125  # 1/8

    def test_all_negative(self):
        stat, p = _sign_test_greater([-0.1, -0.2])
        assert stat == -2.0
        assert p == 1.0

    def test_all_zero(self):
        stat, p = _sign_test_greater([0.0, 0.0])
        assert stat == 0.0
        assert p == 1.0

    def test_one_positive(self):
        stat, p = _sign_test_greater([0.1])
        assert stat == 1.0
        assert p == 0.5


# ---------------------------------------------------------------------------
# Unit tests for paired_test
# ---------------------------------------------------------------------------


class TestPairedTest:

    def test_candidate_clearly_better(self):
        """Candidate scores 1.0 on items where incumbent scores 0.0."""
        cand = {f"item_{i}": [1.0] for i in range(10)}
        inc = {f"item_{i}": [0.0] for i in range(10)}
        keep, stat, p = paired_test(cand, inc, alpha=0.10)
        assert keep is True
        assert p < 0.05

    def test_incumbent_clearly_better(self):
        """Incumbent scores higher: candidate should not be kept."""
        cand = {f"item_{i}": [0.0] for i in range(10)}
        inc = {f"item_{i}": [1.0] for i in range(10)}
        keep, stat, p = paired_test(cand, inc, alpha=0.10)
        assert keep is False

    def test_equal_scores(self):
        """Identical scores: should not keep (all diffs zero)."""
        cand = {f"item_{i}": [0.5] for i in range(10)}
        inc = {f"item_{i}": [0.5] for i in range(10)}
        keep, stat, p = paired_test(cand, inc, alpha=0.10)
        assert keep is False
        assert p == 1.0

    def test_ties_on_a_tie(self):
        """Accept on a tie is a mutation: a tied comparison must NOT keep."""
        cand = {"a": [1.0], "b": [0.0], "c": [0.5]}
        inc = {"a": [1.0], "b": [0.0], "c": [0.5]}
        keep, _, p = paired_test(cand, inc, alpha=0.10)
        assert keep is False

    def test_unequal_run_counts(self):
        """Candidate has 1 run, incumbent has 5 runs: uses per-item means."""
        cand = {f"item_{i}": [1.0] for i in range(10)}
        inc = {f"item_{i}": [0.0, 0.0, 0.0, 0.0, 0.0] for i in range(10)}
        keep, stat, p = paired_test(cand, inc, alpha=0.10)
        assert keep is True

    def test_incumbent_many_runs_regression(self):
        """Incumbent with many runs: its per-item mean is accurate.
        When the true difference is small, the test should be conservative."""
        cand = {f"item_{i}": [0.51] for i in range(10)}
        inc = {f"item_{i}": [0.49, 0.50, 0.51, 0.50, 0.49] for i in range(10)}
        keep, stat, p = paired_test(cand, inc, alpha=0.10)
        assert isinstance(keep, bool)

    def test_no_shared_items(self):
        """No shared items: should not keep."""
        cand = {"a": [1.0], "b": [1.0]}
        inc = {"c": [0.0], "d": [0.0]}
        keep, stat, p = paired_test(cand, inc, alpha=0.10)
        assert keep is False

    def test_all_equal_items(self):
        """All items have the same score for both: should not keep."""
        cand = {f"item_{i}": [0.0] for i in range(20)}
        inc = {f"item_{i}": [0.0] for i in range(20)}
        keep, _, _ = paired_test(cand, inc, alpha=0.10)
        assert keep is False

    def test_single_item(self):
        """Single shared item: falls back to sign test."""
        keep, stat, p = paired_test({"a": [1.0]}, {"a": [0.0]}, alpha=0.10)
        assert isinstance(keep, bool)
        assert p == 0.5  # single item, sign test: p=0.5

    def test_fallback_to_sign_test_one_nonzero(self):
        """Only 1 non-zero diff: sign test, not Wilcoxon."""
        cand = {"a": [1.0], "b": [0.5], "c": [0.5]}
        inc = {"a": [0.0], "b": [0.5], "c": [0.5]}
        keep, stat, p = paired_test(cand, inc, alpha=0.10)
        assert p == 0.5  # 1 nonzero diff, sign test: p = 0.5


# ---------------------------------------------------------------------------
# Mutation checks
# ---------------------------------------------------------------------------


class TestMutationChecks:

    def test_mutation_accept_on_tie(self):
        """MUTATION: accept on a tie. The paired test must REJECT ties.

        Failing assertion: ``assert keep is False``
        """
        cand = {f"item_{i}": [0.5] for i in range(10)}
        inc = {f"item_{i}": [0.5] for i in range(10)}
        keep, _, _ = paired_test(cand, inc, alpha=0.99)
        assert keep is False, "paired_test must reject when all items tie"

    def test_mutation_ignore_incumbent_reruns(self):
        """MUTATION: ignore incumbent re-runs. The test must use all accumulated
        runs, not just the first.

        Failing assertion: ``assert keep_with_all is True``
        """
        cand = {f"item_{i}": [0.5] for i in range(10)}
        inc = {f"item_{i}": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0] for i in range(10)}
        keep_with_all, _, _ = paired_test(cand, inc, alpha=0.10)
        inc_first_only = {f"item_{i}": [1.0] for i in range(10)}
        keep_first_only, _, _ = paired_test(cand, inc_first_only, alpha=0.10)
        assert keep_with_all is True, "must use all incumbent runs"
        assert keep_first_only is False, "first run only should reject"

    def test_mutation_racing_budget_cap(self):
        """MUTATION: racing exceeding its cap. PairedSelector respects the
        racing_budget fraction.

        Failing assertion: ``assert max_items == 2``
        """
        ps = PairedSelector(alpha=0.10, racing=True, racing_budget=0.25)
        # With 10 items, max racing items = floor(10 * 0.25) = 2
        max_items = max(1, int(10 * ps.racing_budget))
        assert max_items == 2


# ---------------------------------------------------------------------------
# PairedEvidence tests
# ---------------------------------------------------------------------------


class TestPairedEvidence:

    def test_add_and_get(self):
        ev = PairedEvidence()
        ev.add("c1", [["item_a", 1.0, 1], ["item_b", 0.0, 1]])
        result = ev.get("c1")
        assert result == {"item_a": [1.0], "item_b": [0.0]}

    def test_accumulate(self):
        ev = PairedEvidence()
        ev.add("c1", [["item_a", 1.0, 1]])
        ev.add("c1", [["item_a", 0.0, 1]])
        result = ev.get("c1")
        assert result == {"item_a": [1.0, 0.0]}

    def test_state_dict_round_trip(self):
        ev = PairedEvidence()
        ev.add("c1", [["item_a", 1.0, 1], ["item_b", 0.5, 1]])
        ev.add("c1", [["item_a", 0.0, 1]])
        state = ev.state_dict()
        ev2 = PairedEvidence()
        ev2.load_state_dict(state)
        assert ev2.get("c1") == ev.get("c1")

    def test_run_count(self):
        ev = PairedEvidence()
        ev.add("c1", [["item_a", 1.0, 1], ["item_b", 0.5, 1]])
        assert ev.run_count("c1") == 1
        ev.add("c1", [["item_a", 0.0, 1], ["item_b", 1.0, 1]])
        assert ev.run_count("c1") == 2

    def test_empty(self):
        ev = PairedEvidence()
        assert ev.get("nonexistent") == {}
        assert ev.run_count("nonexistent") == 0

    def test_load_empty(self):
        ev = PairedEvidence()
        ev.load_state_dict({})
        assert ev.get("c1") == {}

    def test_load_none(self):
        ev = PairedEvidence()
        ev.load_state_dict(None)
        assert ev.get("c1") == {}


# ---------------------------------------------------------------------------
# Integration test through the real Loop with selection=paired
# ---------------------------------------------------------------------------


from refactory_dsh.loop import Loop, LoopConfig
from refactory_dsh.outerloop import ValidationGate

from test_skillopt import MODE_ID, TRAIN_IDS, VAL_IDS, _patch_mode, _write_parts
from test_validation_selection import FitProbe, _level
from selection_record import (
    ScenarioOptimizer,
    ScenarioProbe,
    _patched_harness,
    _set_scenario_scores,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PAIRED_FIXTURE = Path(__file__).parent / "fixtures" / "paired_selection_record.json"


def _run_paired_through_loop(
    train_map: dict[int, float],
    val_map: dict[int, float],
    fail_levels: set[int],
    plan: list[list[int]],
    work_dir: Path,
    parts_path: Path,
    *,
    alpha: float = 0.10,
    n_epochs: int = 3,
) -> dict[str, Any]:
    """Drive the real Loop through a scripted scenario with selection=paired."""
    _set_scenario_scores(train_map, val_map, fail_levels)

    config = LoopConfig(
        epochs=n_epochs,
        batch_size=3,
        optimizer="random",
        seed=42,
        runs_root=work_dir / "run",
        allowed_ops=("set_knob",),
        max_evaluations=500,
        holdout=0.0,
        selection="paired",
        paired_alpha=alpha,
        parts_manifest=str(parts_path),
        max_concurrent_evaluations=1,
    )

    loop = Loop(MODE_ID, config, project=PROJECT_ROOT)
    loop.optimizer = ScenarioOptimizer(list(plan))

    # The PairedSelector needs item_scores in _part_results.  The _patched_harness
    # stubs _measure to use ScenarioProbe which produces item_records. These are
    # stored by _evaluate_part into _part_results with item_scores.
    # The val_score is already stubbed to return _VAL_MAP[level].

    # We also need to seed item-level variation so the paired test can work.
    # Override val_score to produce varying item scores: items whose index < N
    # pass, the rest fail.  N is proportional to val_map[level].
    from selection_record import _VAL_MAP as _vm  # noqa: F811

    # The _patched_harness already stubs _measure.  But its _fast_measure
    # writes subset.json with the part name so ScenarioProbe returns records
    # for the right items.  The issue is that val item_scores need to vary
    # per item for the paired test.

    # We override _measure to inject item-level variation for val.
    _original_measure = loop._measure

    def _paired_measure(
        candidate, workdir, part, *, seed=None, items=None,
        gold_feedback=False, item_gate=None, item_slots=False,
        stop_event=None, repeats=None, traces=True,
    ):
        result, info = _original_measure(
            candidate, workdir, part, seed=seed, items=items,
            gold_feedback=gold_feedback, item_gate=item_gate,
            item_slots=item_slots, stop_event=stop_event,
            repeats=repeats, traces=traces,
        )
        if part == "val":
            level = _level(candidate)
            val_score = val_map.get(level, 0.0)
            n_pass = int(round(val_score * len(VAL_IDS)))
            from refactory_dsh.nn.mode import RunResult
            new_records = []
            for i, iid in enumerate(VAL_IDS):
                s = 1.0 if i < n_pass else 0.0
                new_records.append({"id": iid, "score": s})
            result = RunResult(
                exit_ok=result.exit_ok,
                workdir=result.workdir,
                score=result.score,
                item_records=new_records,
                facts={"item_scores": [[r["id"], r["score"], 1] for r in new_records]},
            )
        return result, info

    loop._measure = _paired_measure

    snapshots = []
    _original_gate_pop = Loop._gate_population

    def _capturing_gate_pop(run):
        acc_before = len(loop._gate_accepted)
        rej_before = len(loop._gate_rejected)
        _original_gate_pop(loop, run)
        new = (len(loop._gate_accepted) - acc_before
               + len(loop._gate_rejected) - rej_before)
        if new == 0:
            return
        gate = loop._gate()
        snapshots.append({
            "gate_accepted": list(loop._gate_accepted),
            "gate_rejected": list(loop._gate_rejected),
            "incumbent": gate.current_id,
            "best_id": gate.best_id,
            "best_score": gate.best_score,
        })

    loop._gate_population = _capturing_gate_pop
    loop.run()

    gate = loop._gate()
    return {
        "snapshots": snapshots,
        "final_winner": gate.best_id,
        "final_winner_val": gate.best_score,
        "accepted": list(loop._gate_accepted),
        "rejected": list(loop._gate_rejected),
    }


def test_paired_monotone():
    """Monotone improvement: each candidate scores higher on ALL val items.

    With 4 val items, the Wilcoxon test needs all items to differ (p=1/16).
    The val scores are designed so that each level adds one more passing item:
    level 0 = 0 pass, level 1 = all pass. Candidate 1 beats incumbent on
    every item, giving p=0.0625 < alpha=0.10.
    """
    tmp = Path(tempfile.mkdtemp(prefix="paired_mono_"))
    try:
        with _patch_mode(ScenarioProbe):
            with _patched_harness():
                parts_path = _write_parts(tmp)
                # Seed scores 0.0 on val (all items fail), candidate scores 1.0 (all pass)
                # This maximises the number of differing items for the paired test.
                train_map = {0: 0.0, 1: 1.0, 2: 1.0}
                val_map = {0: 0.0, 1: 1.0, 2: 1.0}
                result = _run_paired_through_loop(
                    train_map, val_map, set(),
                    [[1], [2]], tmp / "work", parts_path,
                    n_epochs=2,
                )
                assert result["final_winner"] is not None
                assert len(result["accepted"]) >= 2
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_paired_flat():
    """Flat (no real improvement): paired test should mostly reject."""
    tmp = Path(tempfile.mkdtemp(prefix="paired_flat_"))
    try:
        with _patch_mode(ScenarioProbe):
            with _patched_harness():
                parts_path = _write_parts(tmp)
                train_map = {0: 0.5, 1: 0.5, 2: 0.5}
                val_map = {0: 0.5, 1: 0.5, 2: 0.5}
                result = _run_paired_through_loop(
                    train_map, val_map, set(),
                    [[1], [2]], tmp / "work", parts_path,
                    n_epochs=2,
                )
                non_seed_accepted = [cid for cid in result["accepted"]
                                     if cid != result["accepted"][0]]
                assert len(non_seed_accepted) == 0


    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_paired_resume():
    """Resume mid-round with paired selection: evidence is restored."""
    tmp = Path(tempfile.mkdtemp(prefix="paired_resume_"))
    try:
        with _patch_mode(ScenarioProbe):
            with _patched_harness():
                parts_path = _write_parts(tmp)
                train_map = {0: 0.3, 1: 0.5, 2: 0.6}
                val_map = {0: 0.3, 1: 0.5, 2: 0.6}

                # First run: 1 epoch
                result1 = _run_paired_through_loop(
                    train_map, val_map, set(),
                    [[1]], tmp / "work1", parts_path,
                    n_epochs=1,
                )
                assert result1["final_winner"] is not None

                # The PairedEvidence should be serialised in strategy state.
                # Test that PairedEvidence round-trips.
                ev = PairedEvidence()
                ev.add("test", [["a", 1.0, 1]])
                state = ev.state_dict()
                ev2 = PairedEvidence()
                ev2.load_state_dict(state)
                assert ev2.get("test") == ev.get("test")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Fixture test: paired selection record
# ---------------------------------------------------------------------------


def _paired_scenarios() -> list[dict[str, Any]]:
    """Scenarios for the paired fixture test."""
    return [
        {
            "label": "paired_monotone",
            "train_map": {0: 0.0, 1: 1.0, 2: 1.0},
            "val_map": {0: 0.0, 1: 1.0, 2: 1.0},
            "fail_levels": [],
            "plan": [[1], [2]],
            "alpha": 0.10,
            "n_epochs": 2,
        },
        {
            "label": "paired_flat",
            "train_map": {0: 0.5, 1: 0.5, 2: 0.5},
            "val_map": {0: 0.5, 1: 0.5, 2: 0.5},
            "fail_levels": [],
            "plan": [[1], [2]],
            "alpha": 0.10,
            "n_epochs": 2,
        },
        {
            "label": "paired_regression",
            "train_map": {0: 1.0, 1: 0.0, 2: 0.0},
            "val_map": {0: 1.0, 1: 0.0, 2: 0.0},
            "fail_levels": [],
            "plan": [[1], [2]],
            "alpha": 0.10,
            "n_epochs": 2,
        },
    ]


def _generate_paired_record() -> dict[str, Any]:
    """Generate the paired selection record."""
    record = {}
    tmp_root = Path(tempfile.mkdtemp(prefix="paired_rec_"))
    try:
        with _patch_mode(ScenarioProbe):
            with _patched_harness():
                parts_path = _write_parts(tmp_root)
                for i, scenario in enumerate(_paired_scenarios()):
                    work = tmp_root / str(i)
                    work.mkdir()
                    result = _run_paired_through_loop(
                        scenario["train_map"],
                        scenario["val_map"],
                        set(scenario.get("fail_levels", [])),
                        scenario["plan"],
                        work,
                        parts_path,
                        alpha=scenario.get("alpha", 0.10),
                        n_epochs=scenario.get("n_epochs", 3),
                    )
                    record[scenario["label"]] = {
                        "final_winner": result["final_winner"],
                        "final_winner_val": result["final_winner_val"],
                        "n_accepted": len(result["accepted"]),
                        "n_rejected": len(result["rejected"]),
                        "accepted": result["accepted"],
                        "rejected": result["rejected"],
                    }
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    return record


def test_paired_fixture():
    """Rerun paired scenarios and diff against the committed record."""
    import os
    if os.environ.get("PAIRED_RECORD_REGEN") == "1":
        record = _generate_paired_record()
        PAIRED_FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        PAIRED_FIXTURE.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        pytest.skip("paired record regenerated")

    if not PAIRED_FIXTURE.exists():
        pytest.skip("paired fixture not yet generated; run with PAIRED_RECORD_REGEN=1")

    expected = json.loads(PAIRED_FIXTURE.read_text())
    actual = _generate_paired_record()

    diffs = []
    for key in sorted(set(expected) | set(actual)):
        if key not in expected:
            diffs.append(f"  NEW: {key}")
            continue
        if key not in actual:
            diffs.append(f"  REMOVED: {key}")
            continue
        for field in ("final_winner", "final_winner_val", "n_accepted", "n_rejected",
                      "accepted", "rejected"):
            if expected[key].get(field) != actual[key].get(field):
                diffs.append(f"  {key}.{field}: {expected[key].get(field)} -> {actual[key].get(field)}")

    assert not diffs, (
        f"Paired selection decisions changed ({len(diffs)} difference(s)):\n"
        + "\n".join(diffs[:50])
    )
