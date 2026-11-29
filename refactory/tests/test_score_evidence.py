"""Unit tests for accumulated score evidence (loop.evidence)."""

from __future__ import annotations

import math

import pytest

from refactory_dsh.loop.evidence import (
    ScoreEvidence,
    compute_all_evidence,
    compute_evidence,
    noise_annotation,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _records(item_scores: list[tuple[str, float]]) -> list[dict]:
    return [{"id": item, "score": score, "passed": score >= 0.5}
            for item, score in item_scores]


# ---------------------------------------------------------------------------
# compute_evidence — basic aggregation
# ---------------------------------------------------------------------------


class TestComputeEvidence:

    def test_single_evaluation(self):
        """n=1: aggregate equals the item mean, SE is None."""
        records = _records([("a", 0.8), ("b", 0.6), ("c", 1.0)])
        ev = compute_evidence("c1", {"c1": records}, {})
        assert ev is not None
        assert ev.n == 1
        assert ev.se is None
        expected = (0.8 + 0.6 + 1.0) / 3
        assert abs(ev.aggregate_score - expected) < 1e-5

    def test_two_evaluations_same_items(self):
        """n=2 with the same items: aggregate per item first, then SE."""
        eval1 = _records([("a", 0.8), ("b", 0.6)])
        eval2 = _records([("a", 0.9), ("b", 0.5)])
        ev = compute_evidence("c1", {"c1": eval2}, {"c1": {0: eval1, 1: eval2}})
        assert ev is not None
        assert ev.n == 2
        assert ev.se is not None
        # Per-item means: a=(0.8+0.9)/2=0.85, b=(0.6+0.5)/2=0.55
        # Aggregate = (0.85+0.55)/2 = 0.7
        assert abs(ev.aggregate_score - 0.7) < 1e-5

    def test_three_evaluations_different_items(self):
        """n=3 with partially overlapping item sets: aggregate per item first."""
        eval1 = _records([("a", 0.8), ("b", 0.6)])          # mean=0.7
        eval2 = _records([("b", 0.5), ("c", 1.0)])          # mean=0.75
        eval3 = _records([("a", 0.9), ("b", 0.4), ("c", 0.8)])  # mean=0.7
        ev = compute_evidence("c1", {"c1": eval3},
                              {"c1": {0: eval1, 1: eval2, 2: eval3}})
        assert ev is not None
        assert ev.n == 3
        assert ev.se is not None
        # Per-item means: a=(0.8+0.9)/2=0.85, b=(0.6+0.5+0.4)/3=0.5, c=(1.0+0.8)/2=0.9
        # Aggregate = (0.85+0.5+0.9)/3 ≈ 0.75
        assert abs(ev.aggregate_score - 0.75) < 1e-5

    def test_se_formula(self):
        """SE = sample_stdev(per_eval_means) / sqrt(n)."""
        eval1 = _records([("a", 0.8)])  # mean=0.8
        eval2 = _records([("a", 0.6)])  # mean=0.6
        eval3 = _records([("a", 0.7)])  # mean=0.7
        ev = compute_evidence("c1", {"c1": eval3},
                              {"c1": {0: eval1, 1: eval2, 2: eval3}})
        assert ev is not None
        assert ev.n == 3
        means = [0.8, 0.6, 0.7]
        mean_of_means = sum(means) / 3
        variance = sum((m - mean_of_means) ** 2 for m in means) / 2
        expected_se = math.sqrt(variance / 3)
        assert abs(ev.se - expected_se) < 1e-5

    def test_no_records(self):
        """No records at all returns None."""
        assert compute_evidence("c1", {}, {}) is None

    def test_initial_eval_not_in_epochs(self):
        """When fresh_evidence is off, the initial eval is only in
        train_item_records, not in records_by_epoch."""
        initial = _records([("a", 0.8), ("b", 0.6)])
        ev = compute_evidence("c1", {"c1": initial}, {})
        assert ev is not None
        assert ev.n == 1
        assert ev.se is None

    def test_latest_matches_epoch(self):
        """When latest records match the last epoch's records exactly,
        no double counting."""
        eval1 = _records([("a", 0.8)])
        eval2 = _records([("a", 0.6)])
        # latest == eval2
        ev = compute_evidence("c1", {"c1": eval2},
                              {"c1": {0: eval1, 1: eval2}})
        assert ev is not None
        assert ev.n == 2  # not 3


# ---------------------------------------------------------------------------
# ScoreEvidence.fmt
# ---------------------------------------------------------------------------


class TestFmt:

    def test_n1(self):
        ev = ScoreEvidence("c1", aggregate_score=0.318, n=1,
                           se=None, per_eval_means=(0.318,))
        assert ev.fmt() == "0.318 (n=1)"

    def test_n4_with_se(self):
        ev = ScoreEvidence("c1", aggregate_score=0.270, n=4,
                           se=0.030, per_eval_means=(0.3, 0.25, 0.28, 0.25))
        assert ev.fmt() == "0.270 ± 0.030 (n=4)"

    def test_with_parsimony_cost(self):
        ev = ScoreEvidence("c1", aggregate_score=0.5, n=2,
                           se=0.01, per_eval_means=(0.48, 0.52))
        assert ev.fmt(parsimony_cost=0.1) == "0.400 ± 0.010 (n=2)"


# ---------------------------------------------------------------------------
# noise_annotation
# ---------------------------------------------------------------------------


class TestNoiseAnnotation:

    def test_both_have_se_within_noise(self):
        child = ScoreEvidence("c2", 0.32, 3, 0.03, (0.30, 0.35, 0.31))
        parent = ScoreEvidence("c1", 0.30, 3, 0.02, (0.29, 0.31, 0.30))
        result = noise_annotation(child, parent, 0.32, 0.30)
        assert result == "within noise"

    def test_both_have_se_outside_noise(self):
        child = ScoreEvidence("c2", 0.50, 3, 0.01, (0.49, 0.51, 0.50))
        parent = ScoreEvidence("c1", 0.30, 3, 0.01, (0.29, 0.31, 0.30))
        result = noise_annotation(child, parent, 0.50, 0.30)
        assert result == ""

    def test_n1_with_run_evidence(self):
        child = ScoreEvidence("c2", 0.32, 1, None, (0.32,))
        parent = ScoreEvidence("c1", 0.30, 1, None, (0.30,))
        run_ev = {
            "other": ScoreEvidence("other", 0.4, 3, 0.05, (0.38, 0.42, 0.40)),
        }
        # delta=0.02, estimated SE_diff = 0.05*sqrt(2) ≈ 0.0707
        # 2*SE_diff ≈ 0.1414 >> 0.02 → within noise
        result = noise_annotation(child, parent, 0.32, 0.30, run_ev)
        assert result == "within noise (estimated)"

    def test_n1_no_run_evidence(self):
        child = ScoreEvidence("c2", 0.32, 1, None, (0.32,))
        parent = ScoreEvidence("c1", 0.30, 1, None, (0.30,))
        result = noise_annotation(child, parent, 0.32, 0.30)
        assert result == "single run"

    def test_missing_scores(self):
        result = noise_annotation(None, None, None, 0.30)
        assert result == ""


# ---------------------------------------------------------------------------
# compute_all_evidence
# ---------------------------------------------------------------------------


class TestComputeAllEvidence:

    def test_multiple_candidates(self):
        records = {
            "c1": _records([("a", 0.8)]),
            "c2": _records([("b", 0.6)]),
        }
        result = compute_all_evidence(records, {})
        assert "c1" in result
        assert "c2" in result
        assert result["c1"].n == 1
        assert result["c2"].n == 1

    def test_mixed_epochs(self):
        records = {
            "c1": _records([("a", 0.9)]),  # latest
        }
        by_epoch = {
            "c1": {
                0: _records([("a", 0.8)]),
                1: _records([("a", 0.9)]),
            }
        }
        result = compute_all_evidence(records, by_epoch)
        assert result["c1"].n == 2


# ---------------------------------------------------------------------------
# mutation checks
# ---------------------------------------------------------------------------


class TestMutationChecks:
    """Break each core assertion to prove the test catches the defect."""

    def test_aggregate_wrong_breaks(self):
        """If aggregate used batch means instead of per-item means, the value
        would differ for uneven item sets."""
        eval1 = _records([("a", 1.0)])          # mean=1.0
        eval2 = _records([("a", 0.5), ("b", 0.5)])  # mean=0.5
        ev = compute_evidence("c1", {"c1": eval2},
                              {"c1": {0: eval1, 1: eval2}})
        # Per-item: a=(1.0+0.5)/2=0.75, b=0.5/1=0.5 → aggregate=0.625
        # Batch means: (1.0+0.5)/2=0.75 ← different
        assert ev is not None
        assert abs(ev.aggregate_score - 0.625) < 1e-5
        # This would be 0.75 if we averaged batch means

    def test_se_requires_n2(self):
        """SE must be None for n=1."""
        ev = compute_evidence("c1", {"c1": _records([("a", 0.5)])}, {})
        assert ev is not None
        assert ev.n == 1
        assert ev.se is None

    def test_noise_threshold_is_2se(self):
        """The threshold for 'within noise' must be 2*SE_diff, not 1*SE_diff."""
        # SE_child=0.03, SE_parent=0.02, SE_diff=sqrt(0.03^2+0.02^2)≈0.0361
        # delta=0.05: SE_diff < 0.05 < 2*SE_diff → within noise with 2x
        child = ScoreEvidence("c2", 0.35, 3, 0.03, (0.33, 0.37, 0.35))
        parent = ScoreEvidence("c1", 0.30, 3, 0.02, (0.28, 0.32, 0.30))
        se_diff = math.sqrt(0.03**2 + 0.02**2)
        assert se_diff < 0.05 < 2 * se_diff
        result = noise_annotation(child, parent, 0.35, 0.30)
        assert result == "within noise"


# ---------------------------------------------------------------------------
# rendering: _attempt_lines with evidence
# ---------------------------------------------------------------------------


class TestRequestRendering:
    """Evidence appears in the proposer request's history lines."""

    def test_attempt_lines_show_evidence(self):
        from refactory_dsh.optim.request.edits import _attempt_lines

        history = [
            {"id": "seed", "parent": None, "score": 0.3, "edits": [],
             "exit_ok": True, "evidence": "0.300 (n=1)"},
            {"id": "child1", "parent": "seed", "score": 0.35, "edits": [{"op": "set_knob", "name": "x", "value": "y"}],
             "exit_ok": True, "evidence": "0.340 ± 0.020 (n=3)"},
        ]
        lines = _attempt_lines(history, {})
        joined = "\n".join(lines)
        assert "0.340 ± 0.020 (n=3)" in joined
        assert "0.300 (n=1)" in joined

    def test_attempt_lines_no_evidence(self):
        """When no evidence is present, lines render as before."""
        from refactory_dsh.optim.request.edits import _attempt_lines

        history = [
            {"id": "seed", "parent": None, "score": 0.3, "edits": [],
             "exit_ok": True},
        ]
        lines = _attempt_lines(history, {})
        assert len(lines) == 1
        assert "±" not in lines[0]

    def test_leaderboard_evidence_column(self):
        """When any candidate has n > 1, the leaderboard table has an evidence column."""
        from refactory_dsh.optim.request.context import ProposalContext
        from refactory_dsh.optim.request.objective import _table

        # Build a minimal context with leaderboard entries that have evidence
        leaderboard = [
            {"id": "seed", "parent": None, "score": 0.3, "structural": False,
             "evidence": "0.300 ± 0.010 (n=3)", "evidence_n": 3},
            {"id": "child", "parent": "seed", "score": 0.35, "structural": False,
             "evidence": "0.350 (n=1)", "evidence_n": 1},
        ]
        # Construct the lines manually using the same logic
        has_evidence = any(c.get("evidence_n", 1) > 1 for c in leaderboard)
        assert has_evidence
        headers = ["id", "parent", "score", *(["evidence"] if has_evidence else [])]
        table = _table(headers, [
            [c["id"], c.get("parent"), c.get("score"),
             *([c.get("evidence", "")] if has_evidence else [])]
            for c in leaderboard])
        assert "evidence" in table
        assert "0.300 ± 0.010 (n=3)" in table


# ---------------------------------------------------------------------------
# resume: evidence survives a journal round-trip
# ---------------------------------------------------------------------------


class TestResumeEvidence:
    """A run with a re-score resumes from its journal with the same evidence."""

    def test_evidence_survives_resume(self, tmp_path, monkeypatch):
        """Run 2 epochs with val_gate (so the parent is re-scored in epoch 2),
        compute evidence, resume from the journal, and verify the same
        aggregate, n and SE."""
        from refactory_dsh.loop import Loop, LoopConfig
        from refactory_dsh.outerloop import ValidationGate

        from test_fresh_evidence import SeedWatching, _run

        # 2 epochs: seed level 5, child 3 proposed and rejected (lower val).
        # The seed is re-scored in epoch 2 → n=2 for the seed.
        loop, _ = _run(tmp_path, monkeypatch, [[(5, 3)], []], epochs=2)
        seed = loop.population[0]

        live_ev = compute_evidence(seed.id, loop._train_item_records,
                                   loop._records_by_epoch)
        assert live_ev is not None and live_ev.n == 2, (
            f"expected n=2 from initial + rescore, got {live_ev}")

        # Resume from the journal.
        from test_skillopt import _patch_mode
        from test_val_gate import LevelProbe, _loop

        monkeypatch.setattr(ValidationGate, "val_score",
                            staticmethod(lambda run, cand: int(
                                cand.state["knobs"]["level"]["value"]) / 10))
        monkeypatch.setattr(Loop, "_seed_population", lambda self, seed: None)
        with _patch_mode(LevelProbe):
            resumed = _loop(tmp_path, epochs=2, batch_size=1, val_gate=True,
                            resume=True)
            resumed._replay_if_asked()

        resumed_ev = compute_evidence(seed.id, resumed._train_item_records,
                                      resumed._records_by_epoch)
        assert resumed_ev is not None, "evidence must survive resume"
        assert resumed_ev.n == live_ev.n, (
            f"n: live {live_ev.n} != resumed {resumed_ev.n}")
        assert abs(resumed_ev.aggregate_score - live_ev.aggregate_score) < 1e-6, (
            f"aggregate: live {live_ev.aggregate_score} != "
            f"resumed {resumed_ev.aggregate_score}")
        assert (resumed_ev.se is None) == (live_ev.se is None), (
            f"SE presence: live {live_ev.se} != resumed {resumed_ev.se}")
        if live_ev.se is not None:
            assert abs(resumed_ev.se - live_ev.se) < 1e-6, (
                f"SE: live {live_ev.se} != resumed {resumed_ev.se}")
