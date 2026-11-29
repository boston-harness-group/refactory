"""Tests for final-eval CI: stop/abort behaviour, test_passes, and final-eval command.

Part A: stop -> final eval runs; abort -> skipped; budget stop unchanged.
Part B: interval math, paired bootstrap and McNemar, test_passes=1 gives today's report.
Part C: score a stopped run from its journal; refuse commit mismatch.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from test_skillopt import MODE_ID, TEST_IDS, TRAIN_IDS, VAL_IDS, _patch_mode, _write_parts, SkillProbe
from refactory_dsh.loop import Loop
from refactory_dsh.loop.config import LoopConfig
from refactory_dsh.outerloop import FinalEvaluation, Run, ValidationGate


# ── helpers ────────────────────────────────────────────────────────────────

def _config(root: Path, **overrides: Any) -> LoopConfig:
    parts_path = _write_parts(root)
    base: dict[str, Any] = dict(
        epochs=2,
        batch_size=1,
        optimizer="random",
        seed=42,
        runs_root=root / "run",
        allowed_ops=("set_knob",),
        parts_manifest=str(parts_path),
        max_evaluations=200,
        control_poll_s=0.01,
    )
    base.update(overrides)
    return LoopConfig(**base)


def _run_default_loop(
    tmp_path: Path,
    config_overrides: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    cfg = _config(tmp_path, **(config_overrides or {}))
    with _patch_mode(SkillProbe):
        loop = Loop(MODE_ID, cfg, project=Path("."))
        report = loop.run()
    return loop, report


def _with_test_part(tmp_path: Path) -> dict[str, Any]:
    return {"parts_manifest": str(_write_parts(tmp_path / "with_test", test=True))}


def _spy_part_evaluations(monkeypatch) -> list[tuple[str, str]]:
    calls: list[tuple[str, str]] = []
    original = Run.evaluate
    original_many = Run.evaluate_many

    def evaluate(self, candidate, *, part="train", items=None, seed=None, **kwargs):
        if part != "train":
            calls.append((part, candidate.id))
        return original(self, candidate, part=part, items=items, seed=seed, **kwargs)

    from refactory_dsh.outerloop import EvalRequest

    def evaluate_many(self, requests, *, on_result=None):
        for req in requests:
            if req.part != "train":
                calls.append((req.part, req.candidate.id))
        return original_many(self, requests, on_result=on_result)

    monkeypatch.setattr(Run, "evaluate", evaluate)
    monkeypatch.setattr(Run, "evaluate_many", evaluate_many)
    return calls


# ── Part A: stop vs abort ──────────────────────────────────────────────────

def test_stop_runs_final_evaluation(tmp_path, monkeypatch):
    """A person's stop (control action 'stop') ends the search and runs the
    final test evaluation."""
    calls = _spy_part_evaluations(monkeypatch)

    original_apply = Loop._apply_control

    def stop_at_epoch_1(self):
        if self.epoch >= 1:
            return "stop"
        return original_apply(self)

    monkeypatch.setattr(Loop, "_apply_control", stop_at_epoch_1)

    _, report = _run_default_loop(
        tmp_path, config_overrides=_with_test_part(tmp_path),
    )
    test_calls = [c for c in calls if c[0] == "test"]
    assert test_calls, "expected test evaluations after a person's stop"
    assert report["strategy_report"]["test_eval"] == "done"


def test_abort_skips_final_evaluation(tmp_path, monkeypatch):
    """A person's abort (control action 'abort') ends the search and skips
    the final test evaluation."""
    calls = _spy_part_evaluations(monkeypatch)
    original_apply = Loop._apply_control

    def abort_at_epoch_1(self):
        if self.epoch >= 1:
            return "abort"
        return original_apply(self)

    monkeypatch.setattr(Loop, "_apply_control", abort_at_epoch_1)

    _, report = _run_default_loop(
        tmp_path, config_overrides=_with_test_part(tmp_path),
    )
    test_calls = [c for c in calls if c[0] == "test"]
    assert not test_calls, "expected no test evaluations after abort"
    assert report["strategy_report"]["test_eval"] == "skipped"
    assert "without test evaluation" in report["strategy_report"]["test_eval_reason"]


def test_budget_stop_unchanged(tmp_path, monkeypatch):
    """A budget stop still skips the final evaluation (unless reserve retained)."""
    from refactory_dsh.outerloop import BudgetStopped

    calls = _spy_part_evaluations(monkeypatch)

    original_step = Loop.epoch_step

    def stop_epoch_step(self, run=None):
        if self.epoch >= 1:
            raise BudgetStopped("max_elapsed_s", reason="max_elapsed_s")
        return original_step(self, run)

    monkeypatch.setattr(Loop, "epoch_step", stop_epoch_step)
    _, report = _run_default_loop(
        tmp_path, config_overrides=_with_test_part(tmp_path),
    )
    test_calls = [c for c in calls if c[0] == "test"]
    assert not test_calls, "expected no test evaluations after budget stop"


def test_abort_control_action_exists():
    """The 'abort' action is in the ACTIONS tuple."""
    from refactory_dsh.control import ACTIONS
    assert "abort" in ACTIONS


def test_abort_control_request(tmp_path):
    """Control.request('abort') is accepted and writes the right action."""
    from refactory_dsh.control import Control

    root = tmp_path / "run"
    root.mkdir()
    ctrl = Control(root)
    entry = ctrl.request("abort")
    assert entry["action"] == "abort"
    assert ctrl.read() == "abort"


def test_person_stop_and_abort_constants():
    from refactory_dsh.control import PERSON_STOP, PERSON_ABORT
    assert "stop" in PERSON_STOP.lower()
    assert "without test" in PERSON_ABORT.lower()
    assert PERSON_STOP != PERSON_ABORT
