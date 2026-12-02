"""adopt.best() and leaderboard() use origin/main's order for non-default strategies."""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import json
from pathlib import Path

from refactory_dsh import nn, task as task_module
from refactory_dsh.adopt import best
from refactory_dsh.loop import Loop, LoopConfig
from refactory_dsh.optim import Candidate


def _journal_entries(candidates, *, strategy="default", val_gate=False):
    """Minimal journal entries for adopt.best()."""
    entries = []
    for cid, score, edits in candidates:
        entries.append({"event": "candidate", "id": cid,
                        "state": {"knobs": {}, "graph": {"nodes": {}, "edges": []}},
                        "edits": edits})
        entries.append({"event": "score", "id": cid, "exit_ok": True, "score": score})
    return entries


def _write_run(tmp_path, candidates, *, strategy="default", val_gate=False):
    journal = tmp_path / "journal.jsonl"
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"strategy": strategy, "val_gate": val_gate}))
    lines = []
    for entry in _journal_entries(candidates, strategy=strategy, val_gate=val_gate):
        lines.append(json.dumps(entry))
    journal.write_text("\n".join(lines))


def test_default_strategy_uses_speed_tiebreak(tmp_path):
    """Strategy 'default' breaks score ties by speed/cost/order, not by id."""
    _write_run(tmp_path, [("z-slow", 0.9, []), ("a-fast", 0.9, [])], strategy="default")
    result = best(tmp_path)
    # With the new tie-break, population order (z-slow=0, a-fast=1) wins since
    # neither has speed/cost data.  The key point: it does NOT use id string order
    # (which would pick "a-fast").
    assert result["candidate"] == "z-slow"


def test_skillopt_strategy_uses_origin_main_order(tmp_path):
    """Strategy 'skillopt' breaks score ties by candidate id, as origin/main did."""
    _write_run(tmp_path, [("z-slow", 0.9, []), ("a-fast", 0.9, [])], strategy="skillopt")
    result = best(tmp_path)
    assert result["candidate"] == "a-fast"


def test_gepa_strategy_uses_origin_main_order(tmp_path):
    """Strategy 'gepa' breaks score ties by candidate id, as origin/main did."""
    _write_run(tmp_path, [("z-slow", 0.9, []), ("a-fast", 0.9, [])], strategy="gepa")
    result = best(tmp_path)
    assert result["candidate"] == "a-fast"


# ── leaderboard strategy guard ─────────────────────────────────────────────

TASK_REF = "parts_counting"
MODE = "holdout_probe/probe"


class _PartsCounting(task_module.Task):
    name = TASK_REF
    def instances(self):
        return [task_module.TaskInstance(id=n, metadata={"label": n})
                for n in ("a", "b", "c", "d")]
    def verify(self, instance, workspace):
        return task_module.VerifyResult(passed=True, score=1.0)


task_module.register_task(TASK_REF, _PartsCounting)


class _Probe(nn.Mode):
    name = "probe"
    def build(self):
        g = nn.Graph()
        g.add(nn.Node("data", "data", subgraph_entry="work", subgraph_exit="work",
                       task_ref=TASK_REF, writes=("current_item.json",), produces=("item_scores",)))
        g.add(nn.Node("work", "op", call="loop_ops:record_item",
                       reads=("current_item.json",), writes=("seen.json",), produces=("seen",)))
        g.add(nn.Node("finish", "op", call="loop_ops:write_best",
                       writes=("best.json",), produces=("best",)))
        g.connect("data", "finish")
        return g
    def score(self, run):
        scores = [e["score"] for e in run.facts.get("item_scores", [])]
        return sum(scores) / len(scores) if scores else 0.0


def _patch_mode(cls):
    import refactory_dsh.registry as registry

    class FakePkg:
        name = "fake"
        description = ""
        def mode(self, name):
            return cls

    @contextlib.contextmanager
    def patched():
        orig = registry.resolve
        registry.resolve = lambda project, identifier: (FakePkg(), cls)
        try:
            yield
        finally:
            registry.resolve = orig
    return patched()


def _leaderboard_loop(tmp_path, strategy):
    """Loop with two tied candidates, ordered z-slow then a-fast."""
    with _patch_mode(_Probe):
        loop = Loop(MODE, LoopConfig(epochs=1, batch_size=1, optimizer="random", seed=1,
                                     runs_root=tmp_path / "run"), project=Path("."))
        loop.init()
        loop.config = dataclasses.replace(loop.config, strategy=strategy)
        seed = loop.population[0]
        seed.evaluated = seed.exit_ok = True
        seed.score = seed.raw_score = seed.mean_score = 0.9
        seed.id = "z-slow"
        child_state = copy.deepcopy(seed.state)
        child = Candidate.from_state(child_state, parent=seed.id)
        child.id = "a-fast"
        child.evaluated = child.exit_ok = True
        child.score = child.raw_score = child.mean_score = 0.9
        loop.population.append(child)
        return loop


def test_leaderboard_skillopt_uses_origin_main_order(tmp_path):
    """Strategy 'skillopt' leaderboard breaks ties by id, as origin/main did."""
    with _patch_mode(_Probe):
        loop = _leaderboard_loop(tmp_path, "skillopt")
        board = loop.leaderboard()
    assert board[0].id == "a-fast"


def test_leaderboard_gepa_uses_origin_main_order(tmp_path):
    """Strategy 'gepa' leaderboard breaks ties by id, as origin/main did."""
    with _patch_mode(_Probe):
        loop = _leaderboard_loop(tmp_path, "gepa")
        board = loop.leaderboard()
    assert board[0].id == "a-fast"
