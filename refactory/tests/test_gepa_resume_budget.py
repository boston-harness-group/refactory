"""A GEPA run killed mid-search and resumed spends no more than its budget across both
legs: ``max_evaluations`` (``Run.evaluate`` calls on train) and the rollout budget
(``max_rollouts``, or GEPA's own ``max_metric_calls``).

The evaluations a run made are its journal's ``score`` events (``Loop._evaluate``
writes one per train evaluation, kept candidate or not); the rollouts, its
``train_records`` and ``part_result`` items. Each test compares the resumed run with
an uninterrupted one of the same seed, which must respect the budget too, so a failure
isolates the resume. The only model is the scripted reflection client, and the planted
mode's nodes make no model call.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh.loop.config import JOURNAL
from refactory_packages.gepa.loop import GepaLoop

from test_gepa import _no_retry_waits, _run, follow_feedback  # noqa: F401  (the fixture)


@pytest.fixture(autouse=True)
def _no_model_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """No provider is reachable: every model call is the scripted client's."""
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_VERTEX_PROJECT_ID", "CLAUDE_CODE_USE_VERTEX",
                 "CLOUD_ML_REGION"):
        monkeypatch.delenv(name, raising=False)


class ProcessKilled(BaseException):
    """The process dying mid-call: not an ``Exception``, so ``ask`` does not retry it."""


def _crashing(at: tuple, then: Any) -> Any:
    def policy(prompt: str, key: tuple | None) -> str:
        if key is not None and tuple(key) == at:
            raise ProcessKilled(f"killed at {at}")
        return then(prompt, key)
    return policy


def _never_better(prompt: str, key: tuple | None) -> str:
    """A new text each iteration that scores as the seed does: every child is rejected
    on its minibatch, so the search keeps none of them (``Run.keep`` is never called)."""
    return f"```\nSolve the item, attempt {key[1]}.\n```"


def _records(root: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (root / "run" / JOURNAL).read_text().splitlines()
            if line.strip()]


def _scores(root: Path) -> list[dict[str, Any]]:
    return [r for r in _records(root) if r.get("event") == "score"]


def _evaluations_by_kind(root: Path) -> dict[str, int]:
    """The train evaluations the journal holds: of a kept candidate the first time, of
    a kept candidate again (a parent rolled out on another minibatch), of one never kept."""
    kept = {r.get("id") for r in _records(root) if r.get("event") == "candidate"}
    seen: set[str] = set()
    out = {"kept_first": 0, "kept_again": 0, "never_kept": 0}
    for record in _scores(root):
        cid = record.get("id")
        if cid not in kept:
            out["never_kept"] += 1
        elif cid in seen:
            out["kept_again"] += 1
        else:
            out["kept_first"] += 1
            seen.add(cid)
    return out


def _rollouts_made(root: Path) -> int:
    records = _records(root)
    train = sum(len(r.get("records") or ()) for r in records if r.get("event") == "train_records")
    held = sum(len((r.get("result") or {}).get("item_scores") or {})
               for r in records if r.get("event") == "part_result")
    return train + held


@pytest.fixture
def believed(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, int]]:
    """What each leg's run held as spent when the strategy started."""
    seen: list[dict[str, int]] = []
    original = GepaLoop.strategy

    def strategy(self: GepaLoop, run: Any) -> None:
        seen.append({"evaluations": run._loop.evaluations,  # noqa: SLF001
                     "measurements": run._loop.measurements,  # noqa: SLF001
                     "rollouts": run.rollouts_spent()})
        original(self, run)

    monkeypatch.setattr(GepaLoop, "strategy", strategy)
    return seen


def _crash_then_resume(tmp_path: Path, crash_index: int, policy: Any = follow_feedback,
                       **budget: Any) -> dict[str, Any]:
    """An uninterrupted reference run, and the same run killed at its reference's
    ``crash_index``-th reflection call, then resumed through the journal."""
    _s, _r, ref_client, ref_loop = _run(tmp_path / "ref", policy=policy, **budget)
    keys = [c["call_key"] for c in ref_client.calls]
    assert len(keys) > crash_index, keys
    at = tuple(keys[crash_index])
    split = tmp_path / "split"
    with pytest.raises(ProcessKilled):
        _run(split, policy=_crashing(at, policy), **budget)
    leg1 = _scores(split)
    leg1_rollouts = _rollouts_made(split)
    leg1_kinds = _evaluations_by_kind(split)
    _s, _r, _c, loop = _run(split, policy=policy, resume=True, **budget)
    return {
        "crash_at": at,
        "ref_evaluations": len(_scores(tmp_path / "ref")),
        "ref_rollouts": _rollouts_made(tmp_path / "ref"),
        "ref_counter": (ref_loop.evaluations, ref_loop.rollouts),
        "leg1_evaluations": len(leg1),
        "leg1_measurements": sum(int(r["measurements"]["count"]) for r in leg1),
        "leg1_rollouts": leg1_rollouts,
        "leg1_by_kind": leg1_kinds,
        "total_evaluations": len(_scores(split)),
        "total_rollouts": _rollouts_made(split),
        "resumed_counter": (loop.evaluations, loop.rollouts),
    }


@pytest.mark.parametrize("policy, spent_on", [
    (follow_feedback, "kept_again"),
    (_never_better, "never_kept"),
], ids=["children_accepted", "children_rejected"])
def test_a_resumed_run_makes_no_more_evaluations_than_max_evaluations(tmp_path, believed,
                                                                       policy, spent_on):
    got = _crash_then_resume(tmp_path, 3, policy, max_rollouts=400, max_evaluations=12)
    # The first leg spent evaluations the population does not show: a kept parent
    # rolled out again on another minibatch, or a child the search rejected.
    assert got["leg1_by_kind"][spent_on] > 0, got
    # The reference respects the budget: the test isolates the resume.
    assert got["ref_evaluations"] <= 12, got
    # The resumed run starts from what the first leg spent...
    assert believed[-1]["evaluations"] == got["leg1_evaluations"], (believed, got)
    assert believed[-1]["measurements"] == got["leg1_measurements"], (believed, got)
    # ...so both legs together stay within it.
    assert got["total_evaluations"] <= 12, got


@pytest.mark.parametrize("budget", [
    dict(max_rollouts=60),
    dict(max_rollouts=400, options={"max_metric_calls": 60}),
], ids=["max_rollouts", "max_metric_calls"])
def test_a_resumed_run_stays_within_the_rollout_budget(tmp_path, believed, budget):
    got = _crash_then_resume(tmp_path, 3, **budget)
    assert believed[-1]["rollouts"] == got["leg1_rollouts"], (believed, got)
    # The rollout counter is what was rolled out, in both runs.
    assert got["ref_counter"][1] == got["ref_rollouts"], got
    assert got["resumed_counter"][1] == got["total_rollouts"], got
    # Checked at the top of an iteration, as GEPA checks it: at most one iteration
    # over (``test_budget_stops_the_search``), whether or not the run was resumed.
    over = 60 + 2 * 3 + 6
    assert got["ref_rollouts"] <= over, got
    assert got["total_rollouts"] <= over, got
