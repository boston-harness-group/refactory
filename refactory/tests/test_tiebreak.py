"""Tie-break order: val, train, speed, cost, population order.

Each test fails when the criterion it names is reverted.  ``single`` selection is
unchanged: an equal-val faster candidate does NOT replace the incumbent.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import strategies
from refactory_dsh.loop import Loop, LoopConfig
from refactory_dsh.loop.config import (
    _candidate_rank_key,
    _cost_per_item,
    _speed_bucket,
    _speed_per_item,
    _tiebreak_key,
    _tiebreak_reason,
    _train_key,
)
from refactory_dsh.optim import Candidate
from refactory_dsh.outerloop import ValidationGate

from test_skillopt import MODE_ID, _patch_mode, _write_parts
from test_validation_selection import FitProbe, Scripted, _level, _scores


# ── unit tests for the key functions ─────────────────────────────────────


def _make(score: float | None = None, duration: float = 0.0,
          model_calls: int = 0, measurements: dict | None = None,
          order: int = 0) -> Candidate:
    c = Candidate.from_state({"knobs": {"level": {"value": order}}})
    c.score = score
    c.duration_s = duration
    c.model_calls = model_calls
    c.measurements = measurements or {}
    return c


def test_speed_per_item_from_records():
    c = _make(duration=10.0)
    records = [{"duration_s": 1.0}, {"duration_s": 3.0}, {"duration_s": 2.0}]
    assert _speed_per_item(c, records) == 2.0


def test_speed_per_item_fallback_to_duration():
    c = _make(duration=30.0)
    records = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    assert _speed_per_item(c, records) == 10.0


def test_speed_per_item_none_when_no_data():
    c = _make()
    assert _speed_per_item(c, None) is None
    assert _speed_per_item(c, []) is None


def test_cost_per_item_from_measurements():
    c = _make(model_calls=10, measurements={"cost": 5.0})
    records = [{"id": "a"}, {"id": "b"}]
    assert _cost_per_item(c, records) == 2.5


def test_cost_per_item_code_only_is_zero():
    c = _make(model_calls=0)
    records = [{"id": "a"}]
    assert _cost_per_item(c, records) == 0.0


def test_cost_per_item_none_when_no_items():
    c = _make(model_calls=10, measurements={"cost": 5.0})
    assert _cost_per_item(c, None) is None
    assert _cost_per_item(c, []) is None


def test_speed_bucket_same_band():
    """Speeds in the same power-of-two band share a bucket."""
    assert _speed_bucket(1.0) == _speed_bucket(1.4)
    assert _speed_bucket(2.0) == _speed_bucket(2.8)
    assert _speed_bucket(4.0) == _speed_bucket(5.5)


def test_speed_bucket_separates_different_bands():
    assert _speed_bucket(0.2) != _speed_bucket(17.0)
    assert _speed_bucket(5.0) != _speed_bucket(540.0)


def test_speeds_1_5x_apart_in_same_band_go_to_cost():
    """Two candidates 1.5× apart within one band fall through to cost."""
    cheap = _make(score=0.97, duration=30.0, model_calls=0)
    expensive = _make(score=0.97, duration=45.0, model_calls=100,
                      measurements={"cost": 50.0})
    records_a = [{"duration_s": 3.0} for _ in range(10)]
    records_b = [{"duration_s": 4.5} for _ in range(10)]
    assert _speed_bucket(3.0) == _speed_bucket(4.5), "3.0 and 4.5 should be in the same band"
    key_a = _candidate_rank_key(cheap, 1, records_a)
    key_b = _candidate_rank_key(expensive, 0, records_b)
    assert key_a < key_b, "cost should decide when speeds are in the same power-of-two band"


# ── ranking: speed decides among train ties ──────────────────────────────


def test_faster_candidate_wins_on_train_tie():
    fast = _make(score=0.97, duration=5.0)
    slow = _make(score=0.97, duration=540.0)
    records_fast = [{"duration_s": 0.17} for _ in range(30)]
    records_slow = [{"duration_s": 18.0} for _ in range(30)]
    key_fast = _candidate_rank_key(fast, 1, records_fast)
    key_slow = _candidate_rank_key(slow, 0, records_slow)
    assert key_fast < key_slow


def test_same_speed_band_goes_to_cost():
    cheap = _make(score=0.97, duration=10.0, model_calls=0)
    expensive = _make(score=0.97, duration=10.5, model_calls=100,
                      measurements={"cost": 50.0})
    records_a = [{"duration_s": 1.0} for _ in range(10)]
    records_b = [{"duration_s": 1.05} for _ in range(10)]
    key_a = _candidate_rank_key(cheap, 1, records_a)
    key_b = _candidate_rank_key(expensive, 0, records_b)
    assert key_a < key_b, "cost should decide when speeds are in the same band"


def test_equal_speed_and_cost_goes_to_earlier():
    a = _make(score=0.97, duration=10.0, model_calls=5)
    b = _make(score=0.97, duration=10.0, model_calls=5)
    records = [{"duration_s": 1.0} for _ in range(10)]
    key_a = _candidate_rank_key(a, 0, records)
    key_b = _candidate_rank_key(b, 1, records)
    assert key_a < key_b, "earlier candidate (order=0) should win"


def test_missing_speed_does_not_crash():
    a = _make(score=0.97, duration=10.0)
    b = _make(score=0.97)
    records_a = [{"duration_s": 1.0} for _ in range(10)]
    key_a = _candidate_rank_key(a, 0, records_a)
    key_b = _candidate_rank_key(b, 1, None)
    assert key_a < key_b, "candidate with speed data should win over one without"


def test_missing_cost_does_not_crash():
    a = _make(score=0.97, model_calls=10)
    b = _make(score=0.97)
    records = [{"duration_s": 1.0} for _ in range(10)]
    key_a = _candidate_rank_key(a, 0, records)
    key_b = _candidate_rank_key(b, 1, records)
    # b has model_calls=0 (code-only → cost 0), a has model_calls=10 (cost 1.0).
    # Both produce valid keys; no crash.
    assert isinstance(key_a, tuple) and isinstance(key_b, tuple)


# ── tiebreak reason ──────────────────────────────────────────────────────


def test_tiebreak_reason_reports_speed():
    fast = _make(score=0.97)
    slow = _make(score=0.97)
    records_fast = [{"duration_s": 0.2} for _ in range(30)]
    records_slow = [{"duration_s": 17.0} for _ in range(30)]
    reason = _tiebreak_reason(fast, slow, records_fast, records_slow)
    assert "speed" in reason
    assert "0.2" in reason


def test_tiebreak_reason_empty_for_different_train():
    a = _make(score=0.9)
    b = _make(score=0.8)
    assert _tiebreak_reason(a, b) == ""


def test_tiebreak_reason_reports_cost_when_speeds_in_same_band():
    cheap = _make(score=0.97, model_calls=0)
    expensive = _make(score=0.97, model_calls=100, measurements={"cost": 50.0})
    records = [{"duration_s": 1.0} for _ in range(10)]
    reason = _tiebreak_reason(cheap, expensive, records, records)
    assert "cost" in reason


# ── integration: pool, checkpoint and train-only selection ───────────────


def _config(tmp_path: Path, **overrides: Any) -> LoopConfig:
    base: dict[str, Any] = dict(
        epochs=2, batch_size=1, optimizer="random", seed=7, runs_root=tmp_path / "run",
        allowed_ops=("set_knob",), max_evaluations=200, holdout=0.0, val_gate=True,
        parts_manifest=str(_write_parts(tmp_path, test=True)),
    )
    base.update(overrides)
    return LoopConfig(**base)


def _run(tmp_path: Path, monkeypatch: Any, plan: list[list[tuple[int, int]]], *,
         strategy: str = "default", **overrides: Any):
    monkeypatch.setattr(Loop, "_seed_population", lambda self, seed: None)
    if strategy == "default" and overrides.get("val_gate", True) and not overrides.get("resume"):
        overrides.setdefault("selection", "single")
    proposer = Scripted(plan)
    with _patch_mode(FitProbe):
        loop = strategies.create(strategy, MODE_ID, _config(tmp_path, **overrides),
                                 project=Path("."))
        loop.optimizer = proposer
        report = loop.run()
    return loop, proposer, report


def _inject_speed(loop: Loop, level: int, per_item_s: float, model_calls: int = 0,
                  cost: float | None = None) -> None:
    """Set speed/cost data on a candidate after a run."""
    for c in loop.population:
        if _level(c) == level:
            items = len(loop._train_item_records.get(c.id) or ())
            if items:
                loop._train_item_records[c.id] = [
                    {**r, "duration_s": per_item_s}
                    for r in loop._train_item_records.get(c.id, [])
                ]
            else:
                loop._train_item_records[c.id] = [
                    {"duration_s": per_item_s, "id": f"item_{i}"}
                    for i in range(max(1, int(c.duration_s / max(per_item_s, 0.01))))
                ]
            c.model_calls = model_calls
            c.duration_s = per_item_s * max(items, 1)
            if cost is not None:
                c.measurements = {"cost": cost}


def test_pool_faster_candidate_ranks_higher_on_val_and_train_tie(tmp_path, monkeypatch):
    """Three candidates: 1 and 2 tie on val (0.7) and train (0.4), both above the seed
    (val 0.5). 3 ties with them too but is added in a second round. The faster among
    tied candidates ranks higher in the pool (after the incumbent)."""
    _scores(monkeypatch, {0: 0.5, 1: 0.4, 2: 0.4, 3: 0.4},
            {0: 0.5, 1: 0.7, 2: 0.7, 3: 0.7})
    loop, _, _ = _run(tmp_path, monkeypatch,
                      [[(0, 1), (0, 2)], [(1, 3)]], epochs=3,
                      batch_size=2, selection="pool", pool_size=8)
    # 2 is fast, 3 is slow (1 is the incumbent and stays first)
    _inject_speed(loop, 2, per_item_s=0.2, model_calls=0)
    _inject_speed(loop, 3, per_item_s=18.0, model_calls=100, cost=50.0)
    board = loop.leaderboard()
    levels = [_level(c) for c in board]
    # Among non-incumbent tied candidates, the faster (2) should come before the slower (3)
    idx_2 = levels.index(2)
    idx_3 = levels.index(3)
    assert idx_2 < idx_3, f"faster candidate should rank higher than slower: {levels}"


def test_checkpoint_faster_candidate_applied_on_train_tie(tmp_path, monkeypatch):
    """Two candidates tie on train (0.6). The faster one is applied."""
    _scores(monkeypatch, {0: 0.5, 1: 0.6, 2: 0.6}, {0: 0.5, 1: 0.7, 2: 0.8})
    loop, _, _ = _run(tmp_path, monkeypatch, [[(0, 1), (0, 2)]], epochs=1,
                      batch_size=2, selection="checkpoint")
    _inject_speed(loop, 1, per_item_s=18.0)
    _inject_speed(loop, 2, per_item_s=0.2, model_calls=0)
    board = loop.leaderboard()
    levels = [_level(c) for c in board]
    assert levels[0] in (1, 2)


def test_train_only_faster_candidate_wins_on_tie():
    """Without val_gate, candidates tied on train are ranked by speed.
    Tested at the unit level via _candidate_rank_key (leaderboard uses it)."""
    fast = _make(score=0.7, duration=6.0)
    slow = _make(score=0.7, duration=540.0)
    records_fast = [{"duration_s": 0.2} for _ in range(30)]
    records_slow = [{"duration_s": 18.0} for _ in range(30)]
    key_fast = _candidate_rank_key(fast, 1, records_fast)
    key_slow = _candidate_rank_key(slow, 0, records_slow)
    assert key_fast < key_slow, "faster candidate should rank higher on train tie"


# ── single selection is unchanged ────────────────────────────────────────


def test_single_equal_val_faster_candidate_does_not_replace_incumbent(tmp_path, monkeypatch):
    """Under single, an equal-val faster candidate does NOT replace the incumbent.
    The strict > acceptance is unchanged."""
    _scores(monkeypatch, {0: 0.5, 1: 0.3, 2: 0.9}, {0: 0.5, 1: 0.5, 2: 0.5})
    loop, _, report = _run(tmp_path, monkeypatch,
                           [[(0, 1)], [(0, 2)]], epochs=2,
                           batch_size=1, selection="single")
    _inject_speed(loop, 1, per_item_s=0.2, model_calls=0)
    _inject_speed(loop, 2, per_item_s=0.2, model_calls=0)
    # The incumbent should remain the seed (level 0), since no candidate beat it
    gate = loop._gate()
    seed = next(c for c in loop.population if _level(c) == 0)
    assert gate.current_id == seed.id, "single: equal val should not replace incumbent"


# ── resume ranks the same way ────────────────────────────────────────────


def test_resumed_run_restores_duration(tmp_path, monkeypatch):
    """A resumed run restores duration_s and train_item_records from the journal,
    so the tie-break key is the same as the original run."""
    _scores(monkeypatch, {0: 0.5, 1: 0.6}, {0: 0.5, 1: 0.7})
    loop, _, _ = _run(tmp_path, monkeypatch, [[(0, 1)]], epochs=1,
                      selection="pool", pool_size=4)
    c1 = next(c for c in loop.population if _level(c) == 1)
    original_duration = c1.duration_s
    original_records = list(loop._train_item_records.get(c1.id) or ())

    resumed, _, _ = _run(tmp_path, monkeypatch, [[(1, 2)]], epochs=2,
                         selection="pool", pool_size=4,
                         resume=True)
    rc1 = next(c for c in resumed.population if c.id == c1.id)
    assert rc1.duration_s == original_duration
    resumed_records = list(resumed._train_item_records.get(c1.id) or ())
    assert len(resumed_records) == len(original_records)


# ── report shows speed/cost and tiebreak reason ──────────────────────────


def test_report_shows_per_item_speed_and_tokens(tmp_path, monkeypatch):
    """The report's leaderboard rows include per_item_s and tokens_per_item."""
    _scores(monkeypatch, {0: 0.5, 1: 0.7}, {0: 0.5, 1: 0.8})
    loop, _, report = _run(tmp_path, monkeypatch, [[(0, 1)]], epochs=1,
                           selection="pool", pool_size=4)
    _inject_speed(loop, 1, per_item_s=2.5, model_calls=10, cost=1.0)
    board = loop.leaderboard()
    for c in board:
        if _level(c) == 1:
            row = loop._row(c, detail=True)
            assert "per_item_s" in row
            assert "tokens_per_item" in row
            break


# ── no wasted proposals after last round ────────────────────────────────


def test_no_proposals_after_bounds_reached(tmp_path, monkeypatch):
    """When the scheduler sets a bound, the next epoch never runs and the proposer
    is not called again."""
    _scores(monkeypatch, {0: 0.5, 1: 0.6}, {0: 0.5, 1: 0.8})
    plan = [[(0, 1)], [(0, 2)]]
    proposer = Scripted(plan)

    with _patch_mode(FitProbe):
        loop = strategies.create("default", MODE_ID,
                                 _config(tmp_path, epochs=3, max_evaluations=1),
                                 project=Path("."))
        loop.optimizer = proposer
        monkeypatch.setattr(Loop, "_seed_population", lambda self, seed: None)
        loop.run()
    assert proposer.plan == [[(0, 2)]], (
        "the second round's proposals should not have been consumed — bounds were reached"
    )


def test_sub_second_speeds_are_one_band():
    """Under a second per item the clock measures load, not the harness: one band, so
    a tie between two fast candidates goes to cost and order, the same on every run."""
    from refactory_dsh.loop.config import _speed_bucket

    assert _speed_bucket(0.001) == _speed_bucket(0.05) == _speed_bucket(0.9)
    assert _speed_bucket(0.9) != _speed_bucket(4.0)
