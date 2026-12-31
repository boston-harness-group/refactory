"""The val-vs-test overfit audit counts only the gap the search added.

overfit = (winner_val - winner_test) - (seed_val - seed_test) > 0.15 (fixed); the gap's
standard error from the part sizes is reported beside it for information. A seed
winner is never overfit; without the seed's test score the audit is unmeasured.
Each test fails when the behaviour it names is reverted.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh.loop import Loop, LoopConfig, gap_standard_error
from refactory_dsh.optim import Candidate, Proposal
from refactory_dsh.outerloop import FinalEvaluation, OuterLoop, Run, ValidationGate

from test_skillopt import _patch_mode
from test_val_gate import LevelProbe, _level, _loop


def _audit(tmp_path: Path, *, seed: tuple[float, float] | None, winner: tuple[float, float] | None,
           val_items: int, test_items: int):
    """``audit_parts`` on a loop holding a seed and (unless ``winner`` is None) one
    optimized candidate, with the given (val, test) scores and part sizes."""
    with _patch_mode(LevelProbe):
        loop = _loop(tmp_path)
    seed_c = Candidate.from_state({"graph": {"nodes": {}}, "knobs": {"level": {"value": 5}}})
    child = Candidate.from_state({"graph": {"nodes": {}}, "knobs": {"level": {"value": 7}}},
                                 parent=seed_c.id)
    loop.population = [seed_c, child]
    loop._parts_manifest = {"train": ["t1"], "val": [f"v{i}" for i in range(val_items)],
                            "test": [f"x{i}" for i in range(test_items)]}

    def put(candidate: Candidate, scores: tuple[float, float]) -> None:
        loop._part_results[candidate.id] = {"val": [{"score": scores[0]}],
                                            "test": [{"score": scores[1]}]}

    if seed is not None:
        put(seed_c, seed)
    if winner is not None:
        put(child, winner)
        return loop.audit_parts(child)
    return loop.audit_parts(seed_c)


def test_a_seed_winner_is_never_overfit(tmp_path):
    """The live finding: the seed won (nothing was accepted), val 0.6471 on 17 items,
    test 0.4960 on 125. Its gap is the parts' difference, not overfitting."""
    audit = _audit(tmp_path, seed=(0.6471, 0.4960), winner=None, val_items=17, test_items=125)
    assert audit["status"] == "measured" and audit["overfit"] is False
    assert audit["added_gap"] == 0.0 and audit["gap"] == pytest.approx(0.1511)
    assert "the winner is the seed" in audit["note"]
    # A seed with an even larger raw gap is still not overfit.
    big = _audit(tmp_path / "big", seed=(0.95, 0.30), winner=None, val_items=200, test_items=200)
    assert big["overfit"] is False


def test_an_optimized_winner_whose_gap_grew_is_overfit(tmp_path):
    """Seed gap 0.05, winner gap 0.45 on 100-item parts: the search added 0.40,
    beyond the threshold, so the winner overfit -- real overfitting still fails."""
    audit = _audit(tmp_path, seed=(0.60, 0.55), winner=(0.95, 0.50), val_items=100, test_items=100)
    assert audit["seed_gap"] == pytest.approx(0.05) and audit["added_gap"] == pytest.approx(0.40)
    assert audit["threshold"] == pytest.approx(0.15) and audit["overfit"] is True


def test_a_gap_the_seed_already_had_is_not_overfitting(tmp_path):
    audit = _audit(tmp_path, seed=(0.70, 0.40), winner=(0.80, 0.50), val_items=100, test_items=100)
    assert audit["gap"] == pytest.approx(0.30) and audit["added_gap"] == pytest.approx(0.0)
    assert audit["overfit"] is False


def test_closing_a_negative_seed_gap_is_not_overfitting(tmp_path):
    """Live finding: seed val 0.75 / test 1.0 (gap -0.25), winner val 1.0 / test 1.0
    (gap 0). The winner did not overfit; the seed's negative gap is no headroom."""
    audit = _audit(tmp_path, seed=(0.75, 1.0), winner=(1.0, 1.0), val_items=4, test_items=4)
    assert audit["seed_gap"] == pytest.approx(-0.25) and audit["added_gap"] == pytest.approx(0.0)
    assert audit["overfit"] is False


def test_the_standard_error_is_reported_and_does_not_move_the_threshold(tmp_path):
    """An added gap of 0.40 on 5-item parts is overfitting: the threshold stays 0.15;
    the standard error is there for a reader."""
    small = _audit(tmp_path / "s", seed=(0.5, 0.5), winner=(0.9, 0.5), val_items=5, test_items=5)
    assert small["standard_error"] == pytest.approx(0.260768, abs=1e-5)
    assert small["threshold"] == 0.15 and small["overfit"] is True
    assert gap_standard_error(0.6471, 17, 0.496, 125) == pytest.approx(0.124229, abs=1e-5)


def test_without_the_seeds_test_score_the_audit_is_unmeasured(tmp_path):
    """The seed has a val score but no test score (a skipped or incomplete final
    evaluation): neither overfit nor clean."""
    with _patch_mode(LevelProbe):
        loop = _loop(tmp_path)
    seed_c = Candidate.from_state({"graph": {"nodes": {}}, "knobs": {"level": {"value": 5}}})
    child = Candidate.from_state({"graph": {"nodes": {}}, "knobs": {"level": {"value": 7}}},
                                 parent=seed_c.id)
    loop.population = [seed_c, child]
    loop._parts_manifest = {"train": ["t1"], "val": ["v1"], "test": ["x1"]}
    loop._part_results[seed_c.id] = {"val": [{"score": 0.5}]}
    loop._part_results[child.id] = {"val": [{"score": 0.9}], "test": [{"score": 0.4}]}
    audit = loop.audit_parts(child)
    assert audit["status"] == "unmeasured" and audit["overfit"] is None
    assert audit["note"].startswith("unmeasured: the seed's test score is missing")


def test_a_candidate_that_games_its_scorer_on_a_small_val_part_is_overfit(tmp_path, monkeypatch):
    """The #76 kind of failure, run for real: the gate accepts a candidate that scores
    high on the 4-item val part and low on test, while the seed scores the same on
    both. The final evaluation measures it, the audit calls it overfit and the run
    fails."""
    from refactory_dsh.outerloop import ValidationGate
    from test_val_gate import ScriptedLevels, _level

    original = Loop._measure

    def measure(self, candidate, workdir, part, **kwargs):  # type: ignore[no-untyped-def]
        result, summary = original(self, candidate, workdir, part, **kwargs)
        gaming = _level(candidate) == 9
        if part == "val":
            result.score = 1.0 if gaming else 0.5
        elif part == "test":
            result.score = 0.2 if gaming else 0.5
        return result, summary

    monkeypatch.setattr(Loop, "_measure", measure)
    monkeypatch.setattr(ValidationGate, "val_score", staticmethod(
        lambda run, cand: 1.0 if _level(cand) == 9 else 0.5))
    proposer = ScriptedLevels([[(5, 9)], []])
    with _patch_mode(LevelProbe):
        loop = _loop(tmp_path, epochs=2, val_gate=True)
        loop.optimizer = proposer
        report = loop.run()
    audit = report["holdout"]
    assert _level(next(c for c in loop.population if c.id == report["best"]["id"])) == 9
    assert audit["seed_gap"] == pytest.approx(0.0) and audit["added_gap"] == pytest.approx(0.8)
    assert audit["overfit"] is True and report["exit_ok"] is False
    assert "overfit" in report["error"]


def test_an_unmeasured_audit_has_its_own_line(tmp_path):
    from refactory_dsh.loop import _holdout_line

    with _patch_mode(LevelProbe):
        loop = _loop(tmp_path)
    seed_c = Candidate.from_state({"graph": {"nodes": {}}, "knobs": {"level": {"value": 5}}})
    child = Candidate.from_state({"graph": {"nodes": {}}, "knobs": {"level": {"value": 7}}},
                                 parent=seed_c.id)
    loop.population = [seed_c, child]
    loop._parts_manifest = {"train": ["t1"], "val": ["v1"], "test": ["x1"]}
    loop._part_results[seed_c.id] = {"val": [{"score": 0.5}]}
    loop._part_results[child.id] = {"val": [{"score": 0.9}], "test": [{"score": 0.4}]}
    line = _holdout_line(loop.audit_parts(child))
    assert "— unmeasured (val vs test)" in line
    assert "holds up" not in line and "overfit (" not in line


# ── a strategy's run: adopt checks the audit the report shows ──────────────


class TrainThenGate(OuterLoop):
    """Score the seed and one child (level 7) on train, gate the child on val, then
    run the post-training block, which scores the seed and the best on test: a
    strategy's run whose winner has a train, a val and a test score."""

    name = "train_then_gate"
    required_ops = ("set_knob",)

    def configure(self, **options: Any) -> None:
        self.gate = ValidationGate(seed=7)
        self.final = FinalEvaluation()

    def strategy(self, run: Run) -> None:
        seed = run.evaluate(run.seed(), part="train")
        self.gate.start(run, seed)
        child = run.attempt(Proposal(edit={"op": "set_knob", "name": "level", "value": 7},
                                     parent=seed.id), seed)
        assert isinstance(child, Candidate), child
        self.gate.judge(run, run.keep(run.evaluate(child, part="train")))
        self.final.run(run, self.gate, seed=7, save=run.save_strategy_state)
        run.stop("done")

    def strategy_state_dict(self) -> dict[str, Any]:
        return {**self.gate.state_dict(), **self.final.state_dict()}

    def load_strategy_state(self, state: dict[str, Any]) -> None:
        self.gate.load_state_dict(state)
        self.final.load_state_dict(state)

    def best_candidate(self, population: list[Candidate]) -> Candidate | None:
        return self.gate.best_in(population)


def _strategy_run(tmp_path: Path, monkeypatch: Any, child: dict[str, float]):
    """A ``TrainThenGate`` run, with the default holdout fraction, in which the seed
    scores 0.5 on every part and the child ``child[part]``. The train-vs-holdout
    audit's own rollout (part ``holdout``) runs a strategy run's val items, so it
    scores what val does. The child wins on val. Returns the loop and its report."""
    original = Loop._measure

    def measure(self, candidate, workdir, part, **kwargs):  # type: ignore[no-untyped-def]
        result, summary = original(self, candidate, workdir, part, **kwargs)
        scores = child if _level(candidate) == 7 else {}
        result.score = scores.get("val" if part == "holdout" else part, 0.5)
        return result, summary

    monkeypatch.setattr(Loop, "_measure", measure)
    with _patch_mode(LevelProbe):
        loop = _loop(tmp_path, TrainThenGate(), holdout=0.3)
        loop.config.strategy = TrainThenGate.name  # what a run started by its name records
        report = loop.run()
    assert _level(next(c for c in loop.population if c.id == report["best"]["id"])) == 7
    return loop, report


def test_a_strategy_runs_winner_the_report_passes_is_adopted(tmp_path, monkeypatch):
    """Train 1.0, val 0.8, test 0.8: val and test agree, so the report says the winner
    holds up, though its train-vs-val gap (0.2) is over the threshold. Adopt checks
    that same val-vs-test audit and takes the winner without --allow-overfit."""
    from refactory_dsh.adopt import _check_holdout, best

    loop, report = _strategy_run(tmp_path, monkeypatch, {"train": 1.0, "val": 0.8, "test": 0.8})
    assert report["holdout"]["overfit"] is False and report["exit_ok"] is True, report["error"]
    winner = best(loop.root)
    assert winner["candidate"] == report["best"]["id"]
    _check_holdout(loop.root, winner["candidate"], allow_overfit=False)
    assert json.loads((loop.root / "holdout.json").read_text()) == report["holdout"]


def test_a_strategy_runs_winner_the_report_calls_overfit_is_refused(tmp_path, monkeypatch):
    """Train 0.9, val 0.9, test 0.7: the search added 0.2 between val and test, so the
    report calls the winner overfit, though train and val agree. Adopt refuses it
    without --allow-overfit, and the refusal and `best` give the numbers, never None."""
    from refactory_dsh import console
    from refactory_dsh.adopt import AdoptionError, _check_holdout, best

    loop, report = _strategy_run(tmp_path, monkeypatch, {"train": 0.9, "val": 0.9, "test": 0.7})
    audit = report["holdout"]
    assert audit["overfit"] is True and report["exit_ok"] is False
    assert audit["added_gap"] == pytest.approx(0.2)
    winner = best(loop.root)["candidate"]
    assert winner == report["best"]["id"]
    with pytest.raises(AdoptionError, match="allow-overfit") as refused:
        _check_holdout(loop.root, winner, allow_overfit=False)
    assert str(audit["added_gap"]) in str(refused.value) and "None" not in str(refused.value)
    _check_holdout(loop.root, winner, allow_overfit=True)
    assert json.loads((loop.root / "holdout.json").read_text()) == audit
    finding = console._best_payload(loop.root, keep_state=False)["overfit_finding"]
    assert "None" not in finding and "0.9" in finding and "0.7" in finding
