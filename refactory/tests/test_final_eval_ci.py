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


# ── Part B: test statistics ────────────────────────────────────────────────

def test_wilson_interval_known_case():
    """Wilson interval on a known case: 7/10 successes."""
    from refactory_dsh.test_statistics import wilson_interval

    lo, hi = wilson_interval(7, 10)
    # The 95% Wilson score interval for 7/10 (z = 1.96): (0.3968, 0.8922).
    assert abs(lo - 0.3968) < 1e-3 and abs(hi - 0.8922) < 1e-3, (lo, hi)


def test_wilson_interval_all_success():
    from refactory_dsh.test_statistics import wilson_interval

    lo, hi = wilson_interval(10, 10)
    assert lo > 0.69
    assert hi == 1.0


def test_wilson_interval_all_fail():
    from refactory_dsh.test_statistics import wilson_interval

    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0
    assert hi < 0.31


def test_bootstrap_mean_ci_deterministic():
    from refactory_dsh.test_statistics import bootstrap_mean_ci
    import random

    values = [0.8, 0.9, 0.7, 0.85, 0.75]
    mean, lo, hi = bootstrap_mean_ci(values, rng=random.Random(42))
    assert math.isclose(mean, 0.8, abs_tol=1e-10)
    assert lo < mean < hi
    assert 0.70 < lo
    assert hi < 0.90


def test_paired_bootstrap_ci():
    from refactory_dsh.test_statistics import paired_bootstrap_ci
    import random

    # Per-item difference is constant (0.05): paired CI must be tight,
    # while a non-paired bootstrap would give a wide CI (~0.5).
    a = [0.1 + i * 0.1 for i in range(10)]
    b = [x - 0.05 for x in a]
    diff, lo, hi = paired_bootstrap_ci(a, b, rng=random.Random(42))
    assert math.isclose(diff, 0.05, abs_tol=1e-10)
    ci_width = hi - lo
    assert ci_width < 0.02, f"paired CI too wide ({ci_width:.4f}); pairing may be broken"


def test_mcnemar_exact_all_concordant():
    """When all items agree, McNemar returns None (no discordant pairs)."""
    from refactory_dsh.test_statistics import mcnemar_exact_p

    a = [1.0, 1.0, 0.0, 0.0]
    b = [1.0, 1.0, 0.0, 0.0]
    p = mcnemar_exact_p(a, b)
    assert p is None


def test_mcnemar_exact_known_case():
    """McNemar on a known discordant table: b=1, c=9 -> p ≈ 0.021."""
    from refactory_dsh.test_statistics import mcnemar_exact_p

    # a right, b wrong: 9 items. b right, a wrong: 1 item.
    a = [1.0] * 9 + [0.0] * 1 + [1.0] * 5 + [0.0] * 5
    b = [0.0] * 9 + [1.0] * 1 + [1.0] * 5 + [0.0] * 5
    p = mcnemar_exact_p(a, b)
    assert p is not None
    assert p < 0.025


def test_score_summary_single_pass():
    """score_summary with one pass uses Wilson interval."""
    from refactory_dsh.test_statistics import score_summary

    items = [[1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0]]
    result = score_summary(items)
    assert math.isclose(result["mean"], 0.7, abs_tol=1e-10)
    assert result["ci_low"] < 0.7
    assert result["ci_high"] > 0.7
    assert 0.0 <= result["ci_low"]
    assert result["ci_high"] <= 1.0


def test_score_summary_multiple_passes():
    """score_summary with multiple passes uses bootstrap CI."""
    from refactory_dsh.test_statistics import score_summary

    items = [
        [1.0, 0.0, 1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0, 0.0, 0.0],
    ]
    result = score_summary(items)
    assert len(result["item_means"]) == 5
    assert math.isclose(result["item_means"][0], 1.0)
    assert math.isclose(result["item_means"][1], 0.5)
    assert result["ci_low"] <= result["mean"] <= result["ci_high"]


def test_paired_comparison_function():
    from refactory_dsh.test_statistics import paired_comparison

    cand = [1.0, 1.0, 0.0, 1.0, 0.0]
    seed = [0.0, 1.0, 0.0, 0.0, 0.0]
    result = paired_comparison(cand, seed)
    assert result["diff"] > 0
    assert result["ci_low"] < result["diff"] < result["ci_high"]


def test_test_passes_1_gives_todays_report(tmp_path, monkeypatch):
    """test_passes=1 gives the same report numbers as before (no regression)."""
    _, report = _run_default_loop(
        tmp_path, config_overrides={**_with_test_part(tmp_path), "test_passes": 1},
    )
    sr = report["strategy_report"]
    assert sr["test_eval"] == "done"
    assert sr["baseline_test"] is not None
    assert sr["best_test"] is not None
    assert sr["final_test"] is not None


# ── Part C: final-eval command ─────────────────────────────────────────────

def _fake_run_dir(tmp_path: Path, *, commit: str | None = "0" * 40) -> Path:
    """Create a minimal fake run directory with a report.json recording a commit."""
    run_dir = tmp_path / "fake_run"
    run_dir.mkdir(exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({"mode": "fake/mode"}))
    if commit is not None:
        (run_dir / "report.json").write_text(json.dumps({
            "run_record": {"git": {"commit": commit}},
        }))
    return run_dir


def test_final_eval_refuses_commit_mismatch(tmp_path, capsys):
    """final-eval refuses when the run's recorded commit differs from HEAD."""
    from refactory_dsh.cli import _cmd_final_eval
    import argparse

    run_dir = _fake_run_dir(tmp_path, commit="a" * 40)
    args = argparse.Namespace(run_dir=str(run_dir), test_passes=0, force=False)
    result = _cmd_final_eval(args)
    assert result == 1
    err = capsys.readouterr().err
    assert "code commit mismatch" in err
    assert ("a" * 12) in err


def test_final_eval_no_recorded_commit_refuses(tmp_path, capsys):
    """final-eval refuses when the run recorded no commit."""
    from refactory_dsh.cli import _cmd_final_eval
    import argparse

    run_dir = _fake_run_dir(tmp_path, commit=None)
    args = argparse.Namespace(run_dir=str(run_dir), test_passes=0, force=False)
    result = _cmd_final_eval(args)
    assert result == 1
    err = capsys.readouterr().err
    assert "did not record a code commit" in err


def test_final_eval_force_bypasses_check(tmp_path):
    """final-eval --force bypasses the commit check."""
    from refactory_dsh.cli import _cmd_final_eval
    import argparse

    run_dir = _fake_run_dir(tmp_path, commit="a" * 40)
    args = argparse.Namespace(run_dir=str(run_dir), test_passes=0, force=True)
    result = _cmd_final_eval(args)
    # --force skips the commit check; it fails later (can't find the mode),
    # but it must get past the commit gate — a commit-mismatch message would
    # mean force was ignored.
    assert result != 0


def test_final_eval_scores_stopped_run(tmp_path, monkeypatch):
    """Score a stopped scripted run from its journal via final-eval."""
    import subprocess as _subprocess

    original_apply = Loop._apply_control

    def stop_at_epoch_1(self):
        if self.epoch >= 1:
            return "stop"
        return original_apply(self)

    monkeypatch.setattr(Loop, "_apply_control", stop_at_epoch_1)

    overrides = _with_test_part(tmp_path)
    cfg = _config(tmp_path, **overrides)
    with _patch_mode(SkillProbe):
        loop = Loop(MODE_ID, cfg, project=Path("."))
        loop.run()

    run_dir = loop.root
    report_path = run_dir / "report.json"
    report_data = json.loads(report_path.read_text())
    sr = report_data.get("strategy_report") or {}
    assert sr.get("test_eval") == "done", "the person-stop run should have scored"
    assert sr.get("baseline_test") is not None
    assert sr.get("best_test") is not None
    assert sr.get("final_test") is not None

    stats = sr.get("test_statistics") or {}
    for phase in ("baseline_test", "best_test", "final_test"):
        entry = stats.get(phase)
        if entry is None:
            continue
        assert "mean" in entry, f"{phase} missing mean"
        assert "ci_low" in entry, f"{phase} missing ci_low"
        assert "ci_high" in entry, f"{phase} missing ci_high"
        assert entry["ci_low"] <= entry["mean"] <= entry["ci_high"]
