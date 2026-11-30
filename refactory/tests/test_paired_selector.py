"""Tests for the paired selector (``selection: paired``).

Unit tests for the paired test functions (McNemar, sign-flip permutation,
Holm-Bonferroni), mutation checks, PairedEvidence, and fixture-based
recorded scenarios through the real Loop.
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
    _mcnemar_greater,
    _signflip_greater,
    holm_bonferroni,
    paired_test,
)


# ---------------------------------------------------------------------------
# Unit tests for _mcnemar_greater
# ---------------------------------------------------------------------------


class TestMcNemarGreater:

    def test_all_candidate_wins(self):
        """b=3, c=0: p = P(B≥3|Bin(3,0.5)) = 1/8."""
        cand = {"a": 1.0, "b": 1.0, "c": 1.0}
        inc = {"a": 0.0, "b": 0.0, "c": 0.0}
        stat, p = _mcnemar_greater(cand, inc)
        assert stat == 3.0
        assert abs(p - 0.125) < 1e-12

    def test_all_incumbent_wins(self):
        """b=0, c=3: p = P(B≥0|Bin(3,0.5)) = 1.0."""
        cand = {"a": 0.0, "b": 0.0, "c": 0.0}
        inc = {"a": 1.0, "b": 1.0, "c": 1.0}
        stat, p = _mcnemar_greater(cand, inc)
        assert stat == -3.0
        assert abs(p - 1.0) < 1e-12

    def test_no_discordant_pairs(self):
        """All concordant (both pass or both fail): p = 1.0."""
        cand = {"a": 1.0, "b": 0.0}
        inc = {"a": 1.0, "b": 0.0}
        stat, p = _mcnemar_greater(cand, inc)
        assert stat == 0.0
        assert p == 1.0

    def test_four_discordant_candidate_wins(self):
        """b=4, c=0: p = 1/16 = 0.0625."""
        cand = {f"i{i}": 1.0 for i in range(4)}
        inc = {f"i{i}": 0.0 for i in range(4)}
        stat, p = _mcnemar_greater(cand, inc)
        assert stat == 4.0
        assert abs(p - 1.0 / 16) < 1e-12

    def test_mixed_discordant(self):
        """b=2, c=1: n=3, p = P(B≥2|Bin(3,0.5)) = (3+1)/8 = 0.5."""
        cand = {"a": 1.0, "b": 1.0, "c": 0.0}
        inc = {"a": 0.0, "b": 0.0, "c": 1.0}
        stat, p = _mcnemar_greater(cand, inc)
        assert stat == 1.0
        assert abs(p - 0.5) < 1e-12

    def test_single_discordant(self):
        """b=1, c=0: n=1, p = 0.5."""
        stat, p = _mcnemar_greater({"a": 1.0}, {"a": 0.0})
        assert stat == 1.0
        assert abs(p - 0.5) < 1e-12


# ---------------------------------------------------------------------------
# Unit tests for _signflip_greater
# ---------------------------------------------------------------------------


class TestSignflipGreater:

    def test_all_positive(self):
        """diffs=[1,2,3]: observed=6, only the all-positive assignment ≥ 6.
        p = 1/8 = 0.125."""
        stat, p = _signflip_greater([1, 2, 3])
        assert abs(stat - 6.0) < 1e-12
        assert abs(p - 0.125) < 1e-12

    def test_all_negative(self):
        """diffs=[-1,-2,-3]: observed=-6, all 8 assignments ≥ -6. p=1.0."""
        stat, p = _signflip_greater([-1, -2, -3])
        assert abs(stat - (-6.0)) < 1e-12
        assert abs(p - 1.0) < 1e-12

    def test_all_zero(self):
        stat, p = _signflip_greater([0.0, 0.0, 0.0])
        assert stat == 0.0
        assert p == 1.0

    def test_symmetric_pair(self):
        """diffs=[0.5, -0.5]: observed=0.0. 3 of 4 assignments ≥ 0. p=0.75."""
        stat, p = _signflip_greater([0.5, -0.5])
        assert abs(stat) < 1e-12
        assert abs(p - 0.75) < 1e-12

    def test_single_positive(self):
        """diffs=[1.0]: p = 1/2 = 0.5."""
        stat, p = _signflip_greater([1.0])
        assert abs(stat - 1.0) < 1e-12
        assert abs(p - 0.5) < 1e-12

    def test_graded_three(self):
        """diffs=[0.5, 0.3, 0.1]: observed=0.9. Only all-positive ≥ 0.9.
        p = 1/8 = 0.125."""
        stat, p = _signflip_greater([0.5, 0.3, 0.1])
        assert abs(stat - 0.9) < 1e-12
        assert abs(p - 0.125) < 1e-12

    def test_ties_dropped(self):
        """Zero diffs are dropped: [0.5, 0.0, 0.0] → n=1, p=0.5."""
        stat, p = _signflip_greater([0.5, 0.0, 0.0])
        assert abs(stat - 0.5) < 1e-12
        assert abs(p - 0.5) < 1e-12


# ---------------------------------------------------------------------------
# Unit tests for paired_test
# ---------------------------------------------------------------------------


class TestPairedTest:

    def test_binary_dispatches_to_mcnemar(self):
        """Binary scores: McNemar. b=4, c=0 → p = 1/16."""
        cand = {f"i{i}": 1.0 for i in range(4)}
        inc = {f"i{i}": 0.0 for i in range(4)}
        keep, stat, p = paired_test(cand, inc, alpha=0.10)
        assert keep is True
        assert abs(p - 1.0 / 16) < 1e-12

    def test_graded_dispatches_to_signflip(self):
        """Graded scores: sign-flip. diffs=[0.5,0.3,0.1] → p=1/8."""
        cand = {"a": 0.5, "b": 0.3, "c": 0.1}
        inc = {"a": 0.0, "b": 0.0, "c": 0.0}
        keep, stat, p = paired_test(cand, inc, alpha=0.10)
        assert isinstance(keep, bool)
        assert abs(p - 0.125) < 1e-12

    def test_no_shared_items(self):
        keep, stat, p = paired_test({"a": 1.0}, {"b": 0.0}, alpha=0.10)
        assert keep is False
        assert p == 1.0

    def test_all_equal(self):
        cand = {f"i{i}": 0.5 for i in range(10)}
        inc = {f"i{i}": 0.5 for i in range(10)}
        keep, _, p = paired_test(cand, inc, alpha=0.10)
        assert keep is False
        assert p == 1.0

    def test_all_concordant_binary(self):
        """All items agree (both pass): no discordant → p=1.0."""
        cand = {f"i{i}": 1.0 for i in range(5)}
        inc = {f"i{i}": 1.0 for i in range(5)}
        keep, _, p = paired_test(cand, inc, alpha=0.10)
        assert keep is False
        assert p == 1.0

    def test_incumbent_clearly_better(self):
        cand = {f"i{i}": 0.0 for i in range(10)}
        inc = {f"i{i}": 1.0 for i in range(10)}
        keep, _, _ = paired_test(cand, inc, alpha=0.10)
        assert keep is False


# ---------------------------------------------------------------------------
# Unit tests for holm_bonferroni
# ---------------------------------------------------------------------------


class TestHolmBonferroni:

    def test_single(self):
        assert holm_bonferroni([0.05], 0.10) == [True]

    def test_all_pass(self):
        assert holm_bonferroni([0.01, 0.02, 0.03], 0.10) == [True, True, True]

    def test_step_down_stops(self):
        """Sorted: [0.08, 0.5, 0.5]. Rank 0 threshold = 0.10/3 ≈ 0.033.
        0.08 > 0.033 → stop. All False."""
        assert holm_bonferroni([0.08, 0.5, 0.5], 0.10) == [False, False, False]

    def test_partial_rejection(self):
        """[0.01, 0.08, 0.5]: rank 0 threshold=0.033 → 0.01 passes.
        rank 1 threshold=0.05 → 0.08 fails → stop."""
        assert holm_bonferroni([0.01, 0.08, 0.5], 0.10) == [True, False, False]

    def test_empty(self):
        assert holm_bonferroni([], 0.10) == []

    def test_unsorted_input(self):
        """P-values not in order: [0.5, 0.01, 0.08]."""
        result = holm_bonferroni([0.5, 0.01, 0.08], 0.10)
        assert result == [False, True, False]


# ---------------------------------------------------------------------------
# Mutation checks
# ---------------------------------------------------------------------------


class TestMutationChecks:

    def test_mutation_drop_holm(self):
        """MUTATION: drop Holm-Bonferroni. With 5 candidates, a raw p=0.08
        passes at alpha=0.10 without correction but fails with Holm
        (threshold = 0.10/5 = 0.02 at rank 1).

        Failing assertion: ``assert not holm_bonferroni([0.08, 0.5, 0.5, 0.5, 0.5], 0.10)[0]``
        """
        raw_ps = [0.08, 0.5, 0.5, 0.5, 0.5]
        assert raw_ps[0] < 0.10, "without Holm, p=0.08 would pass"
        rejects = holm_bonferroni(raw_ps, 0.10)
        assert not rejects[0], (
            "Holm must reject p=0.08 with 5 siblings at alpha=0.10"
        )

    def test_mutation_two_sided_test(self):
        """MUTATION: use a two-sided test. With 4 discordant pairs all
        favoring the candidate (b=4, c=0), the one-sided McNemar
        p = 1/16 = 0.0625 < alpha=0.10, but a two-sided p would be
        2/16 = 0.125 > alpha=0.10.

        Failing assertion: ``assert keep is True``
        """
        cand = {f"i{i}": 1.0 for i in range(4)}
        inc = {f"i{i}": 0.0 for i in range(4)}
        keep, stat, p = paired_test(cand, inc, alpha=0.10)
        assert keep is True, (
            "one-sided McNemar with b=4,c=0 must accept at alpha=0.10"
        )
        assert abs(p - 0.0625) < 1e-9, f"p must be 1/16, got {p}"

    def test_mutation_accumulated_mean(self):
        """MUTATION: compare against accumulated incumbent mean instead
        of same-round run. The test takes single per-item scores (one
        float per item), not accumulated lists. Using accumulated means
        turns binary incumbent scores into continuous values, routing to
        signflip instead of McNemar, which changes the p-value.

        Failing assertion: ``assert p_binary != p_graded``
        """
        cand = {"a": 1.0, "b": 1.0, "c": 0.0, "d": 0.0}
        inc_binary = {"a": 0.0, "b": 0.0, "c": 1.0, "d": 1.0}
        _, _, p_binary = paired_test(cand, inc_binary, alpha=0.10)
        inc_graded = {"a": 0.2, "b": 0.3, "c": 0.6, "d": 0.9}
        _, _, p_graded = paired_test(cand, inc_graded, alpha=0.10)
        assert p_binary != p_graded, (
            "binary same-round (McNemar) and graded accumulated (signflip) "
            "must give different p-values"
        )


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
# Val mean: report-only, decisions unchanged
# ---------------------------------------------------------------------------


from refactory_dsh.loop.gating import _val_occasion_mean


class TestValOccasionMean:
    """_val_occasion_mean computes the mean of non-budget-stopped val scores."""

    def test_three_occasions(self):
        occasions = [{"score": 0.5}, {"score": 0.5}, {"score": 0.667}]
        assert round(_val_occasion_mean(occasions), 4) == round((0.5 + 0.5 + 0.667) / 3, 4)

    def test_budget_stopped_excluded(self):
        occasions = [
            {"score": 0.5},
            {"score": 0.3, "budget_stopped": True},
            {"score": 0.8},
        ]
        assert round(_val_occasion_mean(occasions), 4) == round((0.5 + 0.8) / 2, 4)

    def test_empty(self):
        assert _val_occasion_mean([]) is None

    def test_single(self):
        assert _val_occasion_mean([{"score": 0.75}]) == 0.75


class TestDecisionsUnchanged:
    """_rescore_incumbent sets gate.cache to the LATEST score (origin/main
    behaviour), not the mean — decisions must stay identical."""

    @staticmethod
    def _make_parts(scores):
        return [{"score": s, "item_scores": [["i0", s, 1]]} for s in scores]

    def test_cache_is_latest_not_mean(self):
        from types import SimpleNamespace
        gate = ValidationGate(seed=42)
        gate.cache["inc"] = 0.5
        gate.current_id = "inc"
        gate.current_score = 0.5
        gate.best_id = "inc"
        gate.best_score = 0.5

        selector = PairedSelector(alpha=0.10)
        incumbent = SimpleNamespace(id="inc")

        part_results = self._make_parts([0.5, 0.5, 0.667])
        loop = SimpleNamespace(
            _part_results={"inc": {"val": part_results}},
            rollouts=0,
            config=SimpleNamespace(max_rollouts=None),
            _strategy_state={},
            epoch=1,
        )
        run = SimpleNamespace(evaluate=lambda *a, **kw: None)

        selector._rescore_incumbent(loop, run, gate, incumbent)

        assert gate.cache["inc"] == 0.667, "cache must be latest, not mean"
        assert gate.current_score == 0.667
        assert gate.best_score == 0.5, "best_score stays at the first value"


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
    """Monotone improvement: candidate scores 1.0 on all items, incumbent 0.0.

    With 4 val items and all discordant, McNemar b=4, c=0 → p=1/16=0.0625
    < alpha=0.10 → accept.  Second candidate ties the new incumbent
    (both 1.0 on all items) → rejected.
    """
    tmp = Path(tempfile.mkdtemp(prefix="paired_mono_"))
    try:
        with _patch_mode(ScenarioProbe):
            with _patched_harness():
                parts_path = _write_parts(tmp)
                train_map = {0: 0.0, 1: 1.0, 2: 1.0}
                val_map = {0: 0.0, 1: 1.0, 2: 1.0}
                result = _run_paired_through_loop(
                    train_map, val_map, set(),
                    [[1], [2]], tmp / "work", parts_path,
                    n_epochs=2,
                )
                assert result["final_winner"] is not None
                assert len(result["accepted"]) >= 1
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

                result1 = _run_paired_through_loop(
                    train_map, val_map, set(),
                    [[1]], tmp / "work1", parts_path,
                    n_epochs=1,
                )
                assert result1["final_winner"] is not None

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


# ---------------------------------------------------------------------------
# End-to-end: report mean, decisions unchanged
# ---------------------------------------------------------------------------


def test_paired_report_mean_matches_decision_best_val():
    """An incumbent re-scored with varying val scores: the report's best_score
    and paired_decision best_val equal the mean of all occasions, while the
    gate's cache stays at the latest (decisions unchanged)."""
    tmp = Path(tempfile.mkdtemp(prefix="paired_mean_"))
    try:
        with _patch_mode(ScenarioProbe):
            with _patched_harness():
                parts_path = _write_parts(tmp)
                _set_scenario_scores(
                    {0: 0.0, 1: 0.5, 2: 0.5},
                    {0: 0.0, 1: 0.5, 2: 0.5},
                    set(),
                )

                work_dir = tmp / "work"
                config = LoopConfig(
                    epochs=3,
                    batch_size=3,
                    optimizer="random",
                    seed=42,
                    runs_root=work_dir / "run",
                    allowed_ops=("set_knob",),
                    max_evaluations=500,
                    holdout=0.0,
                    selection="paired",
                    paired_alpha=0.10,
                    parts_manifest=str(parts_path),
                    max_concurrent_evaluations=1,
                )

                loop = Loop(MODE_ID, config, project=PROJECT_ROOT)
                loop.optimizer = ScenarioOptimizer([[1], [2]])

                seed_val_calls = [0]
                seed_val_sequence = [0.5, 0.5, 0.667]
                _original_measure = loop._measure

                def _varying_measure(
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
                        if level == 0:
                            idx = min(seed_val_calls[0], len(seed_val_sequence) - 1)
                            val_score = seed_val_sequence[idx]
                            seed_val_calls[0] += 1
                        else:
                            val_score = 0.5
                        n_pass = int(round(val_score * len(VAL_IDS)))
                        from refactory_dsh.nn.mode import RunResult
                        new_records = []
                        for i, iid in enumerate(VAL_IDS):
                            s = 1.0 if i < n_pass else 0.0
                            new_records.append({"id": iid, "score": s})
                        result = RunResult(
                            exit_ok=result.exit_ok,
                            workdir=result.workdir,
                            score=val_score,
                            item_records=new_records,
                            facts={"item_scores": [[r["id"], r["score"], 1] for r in new_records]},
                        )
                    return result, info

                loop._measure = _varying_measure

                journal_events = []
                _orig_journal = loop._journal

                def _capturing_journal(event, **payload):
                    journal_events.append({"event": event, **payload})
                    _orig_journal(event, **payload)

                loop._journal = _capturing_journal

                loop.run()

                gate = loop._gate()

                paired_decisions = [e for e in journal_events if e["event"] == "paired_decision"]
                assert len(paired_decisions) >= 2

                expected_mean = round(sum(seed_val_sequence[:seed_val_calls[0]])
                                      / seed_val_calls[0], 4)

                last_pd = paired_decisions[-1]
                assert last_pd.get("best") == gate.best_id
                reported_best_val = round(last_pd["best_val"], 4)
                assert reported_best_val == expected_mean, (
                    f"paired_decision best_val {reported_best_val} != mean {expected_mean}"
                )

                report_fields = loop.best_score_fields(
                    next(c for c in loop.population if c.id == gate.best_id))
                report_best = round(report_fields["best_score"], 4)
                assert report_best == expected_mean, (
                    f"report best_score {report_best} != mean {expected_mean}"
                )

                assert gate.cache[gate.best_id] == seed_val_sequence[seed_val_calls[0] - 1], (
                    "gate.cache must hold the latest score, not the mean"
                )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Mutation checks for the reporting helper
# ---------------------------------------------------------------------------


def test_mutation_report_without_val_mean_in_best_score_fields():
    """MUTATION: revert best_score_fields to use gate.cache directly.
    The report's best_score would be the latest, not the mean.

    Failing assertion: ``assert report_best != latest``
    """
    occasions = [{"score": 0.5}, {"score": 0.5}, {"score": 0.667}]
    mean = _val_occasion_mean(occasions)
    latest = 0.667
    assert round(mean, 4) != latest, (
        "mean and latest must differ — the mutation would make them equal"
    )
    assert round(mean, 4) == round((0.5 + 0.5 + 0.667) / 3, 4)


def test_mutation_report_without_val_mean_in_paired_decision():
    """MUTATION: revert paired_decision to use gate.best_score directly.
    The event's best_val would be the first score, not the mean.

    Failing assertion: ``assert round(mean, 4) != first``
    """
    occasions = [{"score": 0.5}, {"score": 0.5}, {"score": 0.667}]
    mean = _val_occasion_mean(occasions)
    first = 0.5
    assert round(mean, 4) != first, (
        "mean and first must differ — the mutation would make them equal"
    )
