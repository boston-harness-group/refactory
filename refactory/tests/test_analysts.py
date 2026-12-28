"""The analyst stage (``LoopConfig.analysts``; `optim.analysts`): SkillOpt's per-round
analysis for the model proposer, over a graph.

- Failed and passed train items are split as SkillOpt splits them, shuffled with the
  round's seed, and cut into batches of ``analyst_group_size``; one call per batch.
- Each analyst reads the pipeline and every item's full trace: every step's input and
  output, the answer, the score and the grader's feedback; a finding names nodes,
  edges, settings or the structure.
- Findings merge level by level in batches of ``analyst_merge_batch_size``, failures and
  successes apart, then a final failure-first merge returns one ranked list (SkillOpt's
  shortcuts and fallback).
- The request shows the ranked findings in place of the readers' summaries.
- Off makes no call and leaves the request and the settings digest as they were.
- Calls are cached (a retry or a resume pays for none again), traced, journaled and
  summarised in report.md; no validation or test item reaches an analyst.

Each test fails when the behaviour it names is reverted.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh.optim import base, ProposalContext, analysts, evidence, memory
from refactory_dsh.optim.base import Candidate
from refactory_dsh.optim.random_optimizer import AutoresearchOptimizer
from refactory_dsh.tools.request_sizes import own_headings
from refactory_dsh.outerloop import ValidationGate

from test_gate_aware_context import _passes_by_level, _val
from test_skillopt import TEST_IDS, VAL_IDS, _patch_mode
from test_val_gate import LevelProbe, _loop

ANALYST_SYSTEMS = (analysts.FAILURE_SYSTEM, analysts.SUCCESS_SYSTEM,
                   analysts.CONTRAST_SYSTEM)
MERGE_SYSTEMS = (analysts.MERGE_FAILURE_SYSTEM, analysts.MERGE_SUCCESS_SYSTEM,
                 analysts.MERGE_FINAL_SYSTEM)


def _rec(item: str, passed: bool, *, steps: dict[str, tuple[str, str]] | None = None,
         repeat: int = 1, error: str | None = None) -> dict[str, Any]:
    steps = steps or {"draft": (f"DRAFT-IN {item}", f"DRAFT-OUT {item}"),
                      "final": (f"FINAL-IN {item}", f"FINAL-OUT {item}")}
    return {"id": item, "passed": passed, "score": float(passed), "repeat": repeat,
            "prediction": f"PRED {item}", "label": f"GOLD {item}",
            "fail_reason": None if passed else f"GRADER {item}",
            "error_text": error, "metadata": {"question": f"QUESTION {item}"},
            "exchanges": [{"node": node, "prompt": given, "response": out}
                          for node, (given, out) in steps.items()]}


def _items(prompt: str) -> list[str]:
    return [line.split()[2] for line in prompt.splitlines() if line.startswith("### Item ")]


class Client:
    """A scripted optimizer model: each analyst reports one finding over its items;
    each merge keeps its inputs' findings in order (or answers ``merge``); the proposal
    proposes nothing. Thread-safe; every call is kept as (system, prompt)."""

    def __init__(self, *, merge: Any = None, analyst: Any = None, gate: Any = None) -> None:
        self.calls: list[tuple[str, str]] = []
        self.merge, self.analyst, self.gate = merge, analyst, gate
        self.lock = threading.Lock()

    def complete(self, prompt: str, *, system: str = "", **_: Any) -> str:
        with self.lock:
            self.calls.append((system, prompt))
        if system in ANALYST_SYSTEMS:
            if self.gate is not None:
                self.gate.wait(timeout=5)
            if self.analyst is not None:
                return self.analyst(system, prompt)
            ids = _items(prompt)
            kind = "failure" if system == analysts.FAILURE_SYSTEM else "success"
            return json.dumps({"batch_size": len(ids), "findings": [{
                "finding": f"{kind.upper()} over {'+'.join(ids)}",
                "where": {"nodes": ["draft"], "edges": ["draft -> final"], "knobs": [],
                          "structure": "no check step"},
                "change" if kind == "failure" else "preserve": f"ACT {'+'.join(ids)}",
                "items": ids + ["v1"], "impact": "high", "evidence": [f"DRAFT-OUT {ids[0]}"]}]})
        if system in MERGE_SYSTEMS:
            if self.merge is not None:
                return self.merge(system, prompt)
            lists = [json.loads(chunk.split("\n", 1)[1].split("\n\n## ")[0])
                     for chunk in prompt.split("## List ")[1:]] or [
                json.loads(prompt.split("## Failure findings\n")[1].split("\n\n## Success")[0]),
                json.loads(prompt.split("## Success findings\n")[1].split("\n\n## Answer")[0])]
            return json.dumps({"findings": [f for found in lists for f in found]})
        if system.startswith(memory.MEMORY_SYSTEM):
            return json.dumps({"reasoning": "r", "memory": "MEMORY-NOTE"})
        return json.dumps({"diagnosis": "d", "proposals": []})

    def of(self, systems: tuple[str, ...]) -> list[str]:
        return [prompt for system, prompt in self.calls
                if any(system.startswith(s) for s in systems)]

    def proposal(self) -> str:
        return [p for s, p in self.calls
                if not any(s.startswith(x) for x in ANALYST_SYSTEMS + MERGE_SYSTEMS + (memory.MEMORY_SYSTEM,))][-1]


def _ctx(records: list[dict[str, Any]], **settings: Any) -> ProposalContext:
    return ProposalContext(
        mode_name="m", epoch=3, item_records=records,
        analysts=analysts.settings(**settings) if settings is not None else {},
        nodes=[{"id": "draft", "kind": "agent"}, {"id": "final", "kind": "agent"}],
        edges=[{"source": "draft", "target": "final"}],
        node_states=[{"id": "draft", "kind": "agent", "prompt_template": "TEMPLATE-D",
                      "knobs": ["draft__task"],
                      "field_bindings": [["prompt_template", "draft__task"]]},
                     {"id": "final", "kind": "agent", "prompt_template": "TEMPLATE-F"}],
        knobs=[{"name": "draft__task", "kind": "str", "value": "BOUND-VALUE", "frozen": False},
               {"name": "style", "kind": "str", "value": "STYLE-VALUE", "frozen": False}])


# ── batching ────────────────────────────────────────────────────────────────


def test_items_split_by_passed_once_each_and_shuffle_with_the_rounds_seed():
    records = [_rec("t1", True), _rec("t1", False, repeat=2), _rec("t2", False),
               _rec("t3", False, error="boom"), _rec("t4", True), *(_rec(f"u{i}", False)
                                                                    for i in range(8))]
    failures, successes = analysts.split(records, 5)
    assert sorted(r["id"] for r in successes) == ["t1", "t4"], "a repeat is not a second item"
    assert sorted(r["id"] for r in failures) == sorted(["t2", "t3", *(f"u{i}" for i in range(8))])
    import random

    ids = sorted({r["id"] for r in records})
    expected = {"f": [i for i in ids if i not in ("t1", "t4")], "s": ["t1", "t4"]}
    random.Random(5).shuffle(expected["f"])
    random.Random(6).shuffle(expected["s"])
    assert [r["id"] for r in failures] == expected["f"], "failures shuffled with the seed"
    assert [r["id"] for r in successes] == expected["s"], "successes with the seed + 1"
    again, _ = analysts.split(list(reversed(records)), 5)
    assert [r["id"] for r in again] == [r["id"] for r in failures], "seeded, input order free"
    other, _ = analysts.split(records, 6)
    assert [r["id"] for r in other] != [r["id"] for r in failures], "another round, another order"


def test_batches_are_group_size_failures_first_and_capped():
    failures = [_rec(f"f{i}", False) for i in range(5)]
    successes = [_rec(f"s{i}", True) for i in range(3)]
    plan, left = analysts.batches(failures, successes, group_size=2)
    assert [(k, i, len(g)) for k, i, g in plan] == [
        ("failure", 1, 2), ("failure", 2, 2), ("failure", 3, 1), ("success", 1, 2),
        ("success", 2, 1)]
    assert left == {"failure": 0, "success": 0}
    capped, left = analysts.batches(failures, successes, group_size=2, max_batches=4)
    assert [(k, i) for k, i, _g in capped] == [("failure", 1), ("failure", 2), ("failure", 3),
                                               ("success", 1)]
    assert left == {"failure": 0, "success": 1}


def test_the_defaults_are_skillopts():
    from refactory_dsh.loop import LoopConfig

    config = LoopConfig()
    assert config.analysts is False
    assert (config.analyst_group_size, config.analyst_merge_batch_size,
            config.analyst_max_batches) == (8, 8, 0)
    assert analysts.settings() == {"group_size": 8, "merge_batch_size": 8, "max_batches": 0}
    assert analysts.FINDINGS_PER_ANALYST == 4, "SkillOpt's analyst edit budget L"


# ── what an analyst reads ──────────────────────────────────────────────────


def test_an_analyst_reads_every_steps_input_and_output_of_a_multi_node_graph():
    client = Client()
    records = [_rec("t1", False), _rec("t2", True)]
    AutoresearchOptimizer(client).propose(_ctx(records), 1, [])
    failure = client.of((analysts.FAILURE_SYSTEM,))[0]
    for text in ("QUESTION t1", "#### Step `draft` (1 of 2)",
                 "Also in its prompt (not in its settings):\n```\nDRAFT-IN t1\n```",
                 "Reply:\n```\nDRAFT-OUT t1\n```",
                 "#### Step `final` (2 of 2)", "FINAL-IN t1", "FINAL-OUT t1",
                 "Expected: GOLD t1; Given: PRED t1", "Grader: GRADER t1",
                 "### Item t1 — answered wrong (score 0)"):
        assert text in failure, text
    assert failure.index("DRAFT-OUT t1") < failure.index("FINAL-IN t1"), "in the order they ran"
    assert "t2" not in _items(failure)
    # The pipeline in the proposer's words (the pipeline view, then each step's settings):
    # no node table, no node JSON.
    pipeline = failure.split("## The pipeline\n", 1)[1].split("\n## The changes", 1)[0]
    assert pipeline.startswith(base.PIPELINE_VIEW_LEAD)
    assert '\ndraft agent  sees run dir (tools)  told draft__task "BOUND-VALUE"' in pipeline
    assert "\nfinal agent" in pipeline and "pipeline view unavailable" not in pipeline
    assert "| draft__task | BOUND-VALUE | str |" in pipeline and "| style | STYLE-VALUE |" in pipeline
    assert "Nodes:" not in failure and '"field_bindings"' not in failure
    assert "At most 4 findings" in failure
    success = client.of((analysts.SUCCESS_SYSTEM,))[0]
    assert _items(success) == ["t2"] and "FINAL-OUT t2" in success and "Grader:" not in success


def test_a_long_item_has_its_step_inputs_clipped_before_its_outputs():
    big = _rec("t1", False, steps={"a": ("I" * 50000, "O" * 3000), "b": ("J" * 50000, "P" * 3000)})
    text = analysts.fit_item(big, 20000)
    assert len(text) <= 20000 and "O" * 3000 in text and "P" * 3000 in text
    assert "chars omitted" in text and text.endswith("to fit the analyst's room.)")
    tight = analysts.fit_item(big, 6000)
    assert len(tight) <= 6000 and "O" * 3000 not in tight
    assert analysts.fit_item(_rec("t2", True), 20000) == analysts.item_text(_rec("t2", True))
    # Inputs and outputs that each fit on their own: the inputs are clipped, the
    # outputs stay whole.
    mid = _rec("t3", False, steps={"a": ("I" * 6000, "O" * 6000), "b": ("J" * 6000, "P" * 6000)})
    text = analysts.fit_item(mid, 20000)
    assert "O" * 6000 in text and "P" * 6000 in text and "I" * 6000 not in text


def test_a_finding_names_where_in_the_graph_and_only_its_batchs_items():
    payload = {"findings": [
        {"finding": "drops the units", "where": {"nodes": ["draft"], "edges": ["draft -> final"],
                                                 "knobs": ["style"], "structure": "no check"},
         "change": "add a check step", "items": ["t1", "v1"], "impact": "HIGH",
         "evidence": ["q"]},
        {"finding": ""}, "junk", *({"finding": f"more {i}"} for i in range(6))]}
    found = analysts.parse_findings(payload, "failure", ["t1", "t2"])
    assert len(found) == analysts.FINDINGS_PER_ANALYST, "at most L, empty entries dropped"
    first = found[0]
    assert first["where"] == {"nodes": ["draft"], "edges": ["draft -> final"],
                              "knobs": ["style"], "structure": "no check"}
    assert first["items"] == ["t1"] and first["not_in_batch"] == ["v1"] and first["support"] == 1
    assert first["impact"] == "high" and first["source"] == "failure"
    assert "change" not in first, "an analyst's suggested change is not kept"
    assert analysts.parse_findings({"patterns": []}, "failure", ["t1"]) is None


# ── merge and rank ─────────────────────────────────────────────────────────


def _merges(client: Client) -> list[tuple[str, str]]:
    names = {analysts.MERGE_FAILURE_SYSTEM: "failure", analysts.MERGE_SUCCESS_SYSTEM: "success",
             analysts.MERGE_FINAL_SYSTEM: "final"}
    return [(names[s], p.splitlines()[0]) for s, p in client.calls if s in names]


def test_findings_merge_level_by_level_failures_and_successes_apart_then_final():
    client = Client()
    records = [_rec(f"f{i}", False) for i in range(5)] + [_rec(f"s{i}", True) for i in range(2)]
    optimizer = AutoresearchOptimizer(client)
    optimizer.propose(_ctx(records, group_size=1, merge_batch_size=2), 1, [])
    merges = _merges(client)
    failure_heads = sorted(h for k, h in merges if k == "failure")
    # Five lists, two per call: level 1 merges 2+2 (the fifth goes up alone), level 2
    # merges 2 of the 3, level 3 the last 2.
    assert failure_heads == sorted([
        "# Merging the failure analysts' findings -- 2 lists, merge level 1"] * 2 + [
        "# Merging the failure analysts' findings -- 2 lists, merge level 2",
        "# Merging the failure analysts' findings -- 2 lists, merge level 3"])
    assert [h for k, h in merges if k == "success"] == [
        "# Merging the success analysts' findings -- 2 lists, merge level 1"]
    assert [k for k, _h in merges][-1] == "final", "the final merge comes last"
    analysis = optimizer.last_analysis
    assert analysis["calls"] == 7 + 6 and analysis["cached"] == 0
    assert [(m["step"], m["level"]) for m in analysis["merges"]] == [
        ("failure", 1), ("failure", 1), ("failure", 2), ("failure", 3), ("final", 0),
        ("success", 1)]
    found = analysis["findings"]
    assert [f["source"] for f in found] == ["failure"] * 5 + ["success"] * 2
    assert all(f["items"] and "v1" not in f["items"] for f in found), "only analysed items"


def test_the_final_merge_ranks_and_the_request_shows_the_ranked_list():
    ranked = {"findings": [
        {"source": "success", "finding": "SECOND-RANKED", "preserve": "KEEP-IT", "items": ["s0"]},
        {"source": "failure", "finding": "FIRST-RANKED", "change": "CHANGE-IT",
         "where": {"nodes": ["final"], "edges": ["draft -> final"]},
         "items": ["f0", "f1", "x1"], "batches": 2, "impact": "high", "evidence": ["Q1"]}]}

    def merge(system: str, prompt: str) -> str:
        if system == analysts.MERGE_FINAL_SYSTEM:
            return json.dumps({"findings": list(reversed(ranked["findings"]))})
        return json.dumps({"findings": [{"finding": "merged", "items": ["f0"]}]})

    client = Client(merge=merge)
    records = [_rec(f"f{i}", False) for i in range(3)] + [_rec("s0", True)]
    AutoresearchOptimizer(client).propose(_ctx(records, group_size=2), 1, [])
    request = client.proposal()
    section = request[request.index("## What the analysts found, ranked"):
                      request.index("## Item results")]
    assert ("3 failed item(s) in 2 batch(es) and 1 passed item(s) in 1 batch(es) of up to 2"
            in section)
    assert ('1. [failure; 2 item(s): f0, f1; impact high; from 2 findings] FIRST-RANKED -- '
            'where: step `final`; edge `draft -> final` -- evidence: "Q1"' in section)
    assert "2. [success; 1 item(s): s0] SECOND-RANKED -- where: unclear" in section
    assert "CHANGE-IT" not in section and "KEEP-IT" not in section, "a merge's advice is dropped"
    assert "x1" not in section, "an id no analyst read is dropped"


def test_one_list_is_not_merged_and_one_side_needs_no_final_merge():
    client = Client()
    optimizer = AutoresearchOptimizer(client)
    optimizer.propose(_ctx([_rec(f"f{i}", False) for i in range(3)]), 1, [])
    assert _merges(client) == [], "one failure batch, no successes: no merge call"
    assert [f["finding"] for f in optimizer.last_analysis["findings"]] == [
        "FAILURE over " + "+".join(_items(client.of((analysts.FAILURE_SYSTEM,))[0]))]
    client = Client()
    AutoresearchOptimizer(client).propose(
        _ctx([_rec(f"f{i}", False) for i in range(3)], group_size=1), 1, [])
    assert [k for k, _h in _merges(client)] == ["failure"], "no final merge without successes"


def test_an_unreadable_merge_keeps_every_finding_failures_first():
    client = Client(merge=lambda system, prompt: "no json here")
    optimizer = AutoresearchOptimizer(client)
    records = [_rec(f"f{i}", False) for i in range(2)] + [_rec(f"s{i}", True) for i in range(2)]
    optimizer.propose(_ctx(records, group_size=1), 1, [])
    analysis = optimizer.last_analysis
    assert all(m["fallback"] and m["error"] for m in analysis["merges"])
    assert [f["source"] for f in analysis["findings"]] == ["failure", "failure", "success",
                                                          "success"]


def test_analysts_run_concurrently():
    barrier = threading.Barrier(analysts.CONCURRENCY)
    client = Client(gate=barrier)
    records = [_rec(f"f{i}", False) for i in range(analysts.CONCURRENCY)]
    optimizer = AutoresearchOptimizer(client)
    optimizer.propose(_ctx(records, group_size=1), 1, [])
    assert not barrier.broken and all(not b["error"] for b in optimizer.last_analysis["batches"])


def test_a_failed_analyst_is_recorded_shown_and_never_fatal(tmp_path):
    def analyst(system: str, prompt: str) -> str:
        if "f0" in _items(prompt):
            raise RuntimeError("503 overloaded")
        return json.dumps({"findings": [{"finding": "ok", "items": _items(prompt)}]})

    client = Client(analyst=analyst)
    optimizer = AutoresearchOptimizer(client)
    optimizer.trace_path = tmp_path / "optimizer_trace.jsonl"
    records = [_rec("f0", False), _rec("f1", False)]
    optimizer.propose(_ctx(records, group_size=1), 1, [])
    request = client.proposal()
    assert "could not be analysed: RuntimeError: 503 overloaded" in request
    trace = [json.loads(line) for line in optimizer.trace_path.read_text().splitlines()]
    failed = [t for t in trace if t["kind"] == "analyst_failure" and t["error"]]
    # Attempted three times, as SkillOpt retries a failed call, each attempt traced.
    assert [t["attempt"] for t in failed] == [1, 2, 3]
    assert all(t["items"] == ["f0"] for t in failed)
    stored = tmp_path / "analyst_findings"
    assert len(list(stored.glob("[!r]*.json"))) == 1, "failures not cached"
    assert not list(stored.glob("round-*.json")), "nor the step that had one"


def test_a_spent_budget_during_an_analyst_stops_the_proposal():
    from refactory_dsh.budgets import BudgetExhausted

    def analyst(system: str, prompt: str) -> str:
        raise BudgetExhausted("tokens spent")

    client = Client(analyst=analyst)
    with pytest.raises(BudgetExhausted):
        AutoresearchOptimizer(client).propose(_ctx([_rec("f0", False)]), 1, [])
    assert client.of(ANALYST_SYSTEMS) and not [s for s, _p in client.calls
                                               if s not in ANALYST_SYSTEMS]


def test_calls_are_cached_for_a_retry_and_a_resume_and_traced(tmp_path):
    records = [_rec(f"f{i}", False) for i in range(2)] + [_rec("s0", True)]
    client = Client()
    optimizer = AutoresearchOptimizer(client)
    optimizer.trace_path = tmp_path / "optimizer_trace.jsonl"
    ctx = _ctx(records, group_size=1)
    optimizer.propose(ctx, 1, [])
    paid = len(client.of(ANALYST_SYSTEMS + MERGE_SYSTEMS))
    assert paid == 3 + 2
    trace = [json.loads(line) for line in optimizer.trace_path.read_text().splitlines()]
    kinds = sorted(t["kind"] for t in trace if t["kind"] != "proposal")
    assert kinds == ["analyst_failure", "analyst_failure", "analyst_merge_failure",
                     "analyst_merge_final", "analyst_success"]
    assert all(t["findings"] for t in trace if t["kind"].startswith("analyst_"))
    first = optimizer.last_analysis
    optimizer.propose(replace(ctx, attempt=2), 1, [])
    assert len(client.of(ANALYST_SYSTEMS + MERGE_SYSTEMS)) == paid, "a retry pays for none"
    assert optimizer.last_analysis is first, "the step's analysis"
    # Each call is cached on its own too: a fresh optimizer without the step's file
    # answers every call from the per-call cache.
    for held in (tmp_path / "analyst_findings").glob("round-*.json"):
        held.rename(held.with_suffix(".bak"))
    percall = Client()
    alone = AutoresearchOptimizer(percall)
    alone.trace_path = tmp_path / "optimizer_trace.jsonl"
    alone.propose(ctx, 1, [])
    assert percall.of(ANALYST_SYSTEMS + MERGE_SYSTEMS) == []
    assert alone.last_analysis["calls"] == 0 and alone.last_analysis["cached"] == paid
    for held in (tmp_path / "analyst_findings").glob("round-*.bak"):
        held.rename(held.with_suffix(".json"))
    again = Client()
    resumed = AutoresearchOptimizer(again)  # a fresh process: only the run directory
    resumed.trace_path = tmp_path / "optimizer_trace.jsonl"
    # A resumed run reuses the step's analysis from the run directory.
    resumed.propose(replace(ctx, attempt=2), 1, [])
    assert again.of(ANALYST_SYSTEMS + MERGE_SYSTEMS) == []
    assert resumed.last_analysis["calls"] == 0 and resumed.last_analysis["cached"] == paid
    assert "## What the analysts found, ranked" in again.proposal()
    other = Client()
    other_model = AutoresearchOptimizer(other)
    other_model.trace_path = tmp_path / "optimizer_trace.jsonl"
    other_model._model_id = lambda: "another model"  # type: ignore[method-assign]
    other_model.propose(ctx, 1, [])
    assert len(other.of(ANALYST_SYSTEMS + MERGE_SYSTEMS)) == paid, "keyed by the model"


# ── the request ─────────────────────────────────────────────────────────────


def test_the_analysts_take_the_readers_place_when_items_do_not_fit_one_call():
    records = [_rec(f"f{i}", False) for i in range(4)] + [_rec("s0", True)]
    client = Client()
    ctx = replace(_ctx(records, group_size=2), evidence_budget=900)
    AutoresearchOptimizer(client).propose(ctx, 1, [])
    assert not any(p.startswith("# Reading trajectories") for _s, p in client.calls), "no reader"
    request = client.proposal()
    assert "The analysts' ranked findings above cover every item in full" in request
    assert "### What the readers found" not in request
    assert request.index("## What the analysts found") < request.index("## Trajectories")
    # Off, the readers read them as before.
    off = Client()
    AutoresearchOptimizer(off).propose(replace(ctx, analysts={}), 1, [])
    assert any(p.startswith("# Reading trajectories") for _s, p in off.calls)
    assert "## What the analysts found" not in off.proposal()


def test_off_makes_no_call_and_leaves_the_request_as_it_was():
    records = [_rec(f"f{i}", False) for i in range(3)] + [_rec("s0", True)]
    off = Client()
    AutoresearchOptimizer(off).propose(replace(_ctx(records), analysts={}), 1, [])
    assert off.of(ANALYST_SYSTEMS + MERGE_SYSTEMS) == []
    plain = Client()
    base = replace(_ctx(records), analysts={})
    AutoresearchOptimizer(plain).propose(ProposalContext(**{
        f: getattr(base, f) for f in base.__dataclass_fields__ if f not in ("analysts", "analysis")}),
        1, [])
    assert off.calls == plain.calls, "the same request bytes as a context without the stage"
    assert "analyst" not in off.proposal().lower()


def test_a_parent_picker_runs_the_stage_and_hands_its_analysis_through():
    from refactory_dsh.optim import compose, policies

    client = Client()
    proposer = AutoresearchOptimizer(client)
    paired = compose.PickedParent(policies.HillClimbSelector(), proposer)
    parent = Candidate.from_state({"knobs": {}, "graph": {"nodes": {}}})
    paired.propose(replace(_ctx([_rec("f0", False)]), parent=parent.id), 1, [parent])
    assert client.of(ANALYST_SYSTEMS) and paired.last_analysis is proposer.last_analysis
    paired.last_analysis = None
    assert proposer.last_analysis is None


# ── settings ────────────────────────────────────────────────────────────────


def test_the_settings_are_checked_and_never_change_the_evidence_digest(tmp_path):
    from refactory_dsh import profiles

    settings = profiles.normalize({"analysts": 1, "analyst_group_size": 3})
    assert settings["analysts"] is True and settings["analyst_group_size"] == 3
    for bad in ({"analysts": "yes"}, {"analyst_group_size": 0},
                {"analyst_merge_batch_size": 1}, {"analyst_max_batches": -1}):
        with pytest.raises(profiles.ProfileError):
            profiles.normalize(bad)
    off = profiles.resolve(tmp_path, "circle_packing/adaptive", overrides={"optimizer": "random"})
    on = profiles.resolve(tmp_path, "circle_packing/adaptive", overrides={
        "optimizer": "random", "analysts": True, "analyst_group_size": 3,
        "analyst_merge_batch_size": 4, "analyst_max_batches": 2})
    assert on["settings"]["analysts"] is True and off["settings"]["analysts"] is False
    assert on["context_hash"] == off["context_hash"], "what is shown, not how it is scored"


def test_the_command_line_takes_the_settings():
    import argparse

    from refactory_dsh import profiles

    parser = argparse.ArgumentParser()
    profiles.add_arguments(parser)
    args = parser.parse_args(["--analysts", "1", "--analyst-group-size", "4",
                              "--analyst-merge-batch-size", "3", "--analyst-max-batches", "5"])
    assert profiles.cli_overrides(args) == {"analysts": 1, "analyst_group_size": 4,
                                            "analyst_merge_batch_size": 3,
                                            "analyst_max_batches": 5}


# ── in the loop ─────────────────────────────────────────────────────────────


def _with_traces(monkeypatch: Any) -> None:
    """Train records get a two-step trace; val records one marked VALTEXT."""
    from refactory_dsh.loop import Loop

    original = Loop._measure

    def measure(self, candidate, workdir, part, **kwargs):  # type: ignore[no-untyped-def]
        result, summary = original(self, candidate, workdir, part, **kwargs)
        for record in result.item_records:
            item = str(record["id"])
            text = "VALTEXT" if part != "train" else "TRAIN"
            record["exchanges"] = [{"node": "work", "prompt": f"{text}-IN {item}",
                                    "response": f"{text}-OUT {item}"},
                                   {"node": "finish", "prompt": f"{text}-IN2 {item}",
                                    "response": f"{text}-OUT2 {item}"}]
        return result, summary

    monkeypatch.setattr(Loop, "_measure", measure)


def _loop_run(tmp_path: Path, monkeypatch: Any, client: Client, **overrides: Any):
    monkeypatch.setattr(ValidationGate, "val_score", staticmethod(_val))
    _passes_by_level(monkeypatch)
    _with_traces(monkeypatch)
    with _patch_mode(LevelProbe):
        loop = _loop(tmp_path, **{"epochs": 2, "val_gate": True, "analysts": True,
                                  "analyst_group_size": 2, **overrides})
        loop.optimizer = AutoresearchOptimizer(client)
        loop.run()
    return loop


def _journal(loop: Any, event: str) -> list[dict[str, Any]]:
    lines = (loop.root / "journal.jsonl").read_text().splitlines()
    return [e for e in map(json.loads, lines) if e.get("event") == event]


def test_the_loop_runs_the_stage_on_train_items_only(tmp_path, monkeypatch):
    """Val records with their own text are stored beside the train ones before every
    request is built; no analyst or merge prompt shows a val or test item, text or score."""
    from refactory_dsh.loop import Loop

    original = Loop._context

    def with_val_records(self):  # type: ignore[no-untyped-def]
        for candidate in self.population:
            self._part_results.setdefault(candidate.id, {})["val"] = [{"records": [
                {**_rec(item, True), "exchanges": [{"node": "work", "prompt": "VALTEXT",
                                                    "response": f"VALTEXT {item}"}]}
                for item in (*VAL_IDS, *TEST_IDS)]}]
        return original(self)

    monkeypatch.setattr(Loop, "_context", with_val_records)
    client = Client()
    loop = _loop_run(tmp_path, monkeypatch, client)
    prompts = client.of(ANALYST_SYSTEMS + MERGE_SYSTEMS)
    assert client.of(ANALYST_SYSTEMS), "the stage ran"
    read = {item for prompt in client.of(ANALYST_SYSTEMS) for item in _items(prompt)}
    assert read == {f"t{i}" for i in range(1, 9)}, "every train item, none other"
    stored = [r for parts in loop._part_results.values() for runs in parts.get("val", [])
              for r in runs.get("records") or ()]
    assert stored and any("VALTEXT" in json.dumps(r) for r in stored), "setup: val records exist"
    assert all("TRAIN-IN2 t" in p and "TRAIN-OUT2 t" in p for p in client.of(ANALYST_SYSTEMS))
    for prompt in prompts:
        assert "VALTEXT" not in prompt
        for item in (*VAL_IDS, *TEST_IDS):
            assert f"Item {item} " not in prompt and f'"{item}"' not in prompt, item
        for score in loop._gate().cache.values():
            assert f"{score:.6g}" not in prompt and str(score) not in prompt, score


def test_the_loop_journals_traces_and_reports_the_analysis(tmp_path, monkeypatch):
    client = Client()
    loop = _loop_run(tmp_path, monkeypatch, client)
    events = _journal(loop, "analyst_findings")
    assert events and {e["epoch"] for e in events} == {1, 2}
    first = events[0]
    assert first["failed_items"] + first["passed_items"] == 8
    # analyst_group_size 2: every batch holds at most 2 items, as few batches as that allows.
    assert all(len(b["items"]) <= 2 for e in events for b in e["batches"])
    assert len(first["batches"]) == (-(-first["failed_items"] // 2)
                                     + -(-first["passed_items"] // 2))
    assert loop._context().analysts == {"group_size": 2, "merge_batch_size": 8,
                                        "max_batches": 0}
    assert first["findings"][0]["finding"].startswith("FAILURE over")
    assert first["calls"] == len([b for b in first["batches"]]) + len(first["merges"])
    trace = [json.loads(line) for line in (loop.root / "optimizer_trace.jsonl").read_text()
             .splitlines()]
    assert sum(1 for t in trace if t["kind"].startswith("analyst_")) == sum(
        e["calls"] for e in events)
    report = json.loads((loop.root / "report.json").read_text())["analysts"]
    assert report["rounds"] == len(events) and report["calls"] == sum(e["calls"] for e in events)
    assert report["group_size"] == 2 and report["latest"]["findings"] == events[-1]["findings"]
    md = (loop.root / "report.md").read_text()
    section = md[md.index("## What the analysts found"):]
    assert f"ran in {len(events)} proposal round(s): {report['calls']} optimizer-model call(s)" \
        in section
    assert "1. [failure;" in section and "FAILURE over" in section


def test_a_resumed_run_keeps_its_analyses_and_adds_the_new_rounds(tmp_path, monkeypatch):
    client = Client()
    first = _loop_run(tmp_path, monkeypatch, client)
    before = [{k: v for k, v in e.items() if k != "event"}
              for e in _journal(first, "analyst_findings")]
    with _patch_mode(LevelProbe):
        again = Client()
        resumed = _loop(tmp_path, epochs=3, val_gate=True, analysts=True, analyst_group_size=2,
                        resume=True)
        resumed.optimizer = AutoresearchOptimizer(again)
        resumed.run()
    assert resumed._analyses[:len(before)] == before, "restored from the journal"
    assert [a["epoch"] for a in resumed._analyses[len(before):]] == [3], "and the new round"
    report = json.loads((resumed.root / "report.json").read_text())["analysts"]
    assert report["rounds"] == len(before) + 1
    assert report["calls"] == sum(a["calls"] for a in resumed._analyses)


def test_off_in_the_loop_hands_no_settings_journals_nothing_and_resumes_old_runs(
        tmp_path, monkeypatch):
    client = Client()
    loop = _loop_run(tmp_path, monkeypatch, client, analysts=False)
    assert loop._context().analysts == {}
    assert client.of(ANALYST_SYSTEMS + MERGE_SYSTEMS) == []
    assert _journal(loop, "analyst_findings") == []
    assert "analysts" not in json.loads((loop.root / "report.json").read_text())
    assert "## What the analysts found" not in (loop.root / "report.md").read_text()
    # A run whose config was written before the settings existed resumes with them off.
    from refactory_dsh.loop import LoopConfig

    written = json.loads((loop.root / "config.json").read_text())
    for key in ("analysts", "analyst_group_size", "analyst_merge_batch_size",
                "analyst_max_batches"):
        written.pop(key, None)
    assert LoopConfig.from_dict(written).analysts is False


def test_a_fresh_run_clears_the_cached_calls_and_a_resume_keeps_them(tmp_path, monkeypatch):
    from refactory_dsh.budgets import LEDGER

    client = Client()
    first = _loop_run(tmp_path, monkeypatch, client)
    stored = first.root / "analyst_findings"
    assert list(stored.glob("*.json"))
    (first.root / LEDGER).unlink()
    with _patch_mode(LevelProbe):
        fresh = _loop(tmp_path, epochs=1, val_gate=True)
        fresh.optimizer = AutoresearchOptimizer(Client())
        fresh.run()
    assert fresh.root == first.root and not stored.exists()


# ── every strategy that uses the model proposer ────────────────────────────


def _answering_analysts(monkeypatch: Any) -> list[tuple[str, str]]:
    """The search-combo model answers analyst and merge calls too; they are kept."""
    from test_search_combo import ComboModel

    seen: list[tuple[str, str]] = []
    lock = threading.Lock()
    original = ComboModel.complete

    def complete(self, prompt, *, system="", **kwargs):  # type: ignore[no-untyped-def]
        if system in ANALYST_SYSTEMS + MERGE_SYSTEMS:
            with lock:
                seen.append((system, prompt))
            return Client().complete(prompt, system=system)
        return original(self, prompt, system=system, **kwargs)

    monkeypatch.setattr(ComboModel, "complete", complete)
    return seen


@pytest.mark.parametrize("name,overrides", [
    *((name, {}) for name in __import__("refactory_dsh.strategies", fromlist=["names"]).names()),
    ("default", {"parent_picker": "evolutionary", "portfolio": "prompt+pipeline"}),
])
def test_every_model_proposer_strategy_runs_the_stage_on_real_traces(
        tmp_path, monkeypatch, name, overrides):
    """End to end on the search-combo toy (an op step, then an agent step that records
    its prompt and answer): every strategy asking the model proposer runs the analysts
    over the train items' real step traces, the request shows the ranked findings, and
    no val or test item reaches an analyst."""
    from test_search_combo import TEST, VAL, ComboModel, _parts, _run

    seen = _answering_analysts(monkeypatch)
    model = ComboModel()
    # The parts manifest for every strategy, so val and test items exist beside the
    # train ones (without one every item is a train item); its val items gate the run.
    loop = _run(name, tmp_path, model, val_gate=None, epochs=3,
                parts_manifest=str(_parts(tmp_path)), analysts=True, analyst_group_size=2,
                **overrides)
    assert loop.optimizer.proposal_failures == []
    asked = [r for r in model.requests if "## Item results" in r.text]
    # Under the gate the single-round strategies (best_of_n, autoscientists) score the
    # seed before sampling, so their one request has train evidence to analyse too.
    assert asked, f"{name}: no request carried train evidence"
    assert all("## What the analysts found, ranked" in r.text for r in asked), name
    analyst_prompts = [p for s, p in seen if s in ANALYST_SYSTEMS]
    assert analyst_prompts
    for prompt in analyst_prompts:
        assert "#### Step `solve` (1 of 1)\n" in prompt and "Reply:\n```" in prompt
    for _system, prompt in seen:
        for item in (*VAL, *TEST):
            assert f"Item {item} " not in prompt and f'"{item}"' not in prompt, item
    events = _journal(loop, "analyst_findings")
    assert events and sum(e["calls"] for e in events) == len(seen), "each call paid once"


# ── review fixes: one analysis per step, journaling, limits ────────────────


class Retrying(Client):
    """Every proposal answer is refused (an unknown knob), so the loop retries the step."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.answers = 0

    def complete(self, prompt: str, *, system: str = "", **kwargs: Any) -> str:
        if any(system.startswith(x) for x in ANALYST_SYSTEMS + MERGE_SYSTEMS + (memory.MEMORY_SYSTEM,)):
            return super().complete(prompt, system=system, **kwargs)
        with self.lock:
            self.calls.append((system, prompt))
            self.answers += 1
        return json.dumps({"diagnosis": "d", "proposals": [
            {"edit": {"op": "set_knob", "name": "no_such_knob", "value": 1}}]})


def test_retries_in_a_step_reuse_its_analysis_and_journal_it_once(tmp_path, monkeypatch):
    client = Retrying()
    loop = _loop_run(tmp_path, monkeypatch, client, epochs=2, attempts=3)
    proposals = [p for s, p in client.calls
                 if not any(s.startswith(x) for x in ANALYST_SYSTEMS + MERGE_SYSTEMS + (memory.MEMORY_SYSTEM,))]
    events = _journal(loop, "analyst_findings")
    assert len(proposals) >= 2 * len(events), "setup: every step was retried"
    assert len({e["key"] for e in events}) == len(events) == 2, "one analysis per step"
    paid = client.of(ANALYST_SYSTEMS + MERGE_SYSTEMS)
    assert len(paid) == sum(e["calls"] for e in events), "every call paid once"
    assert len(paid) == len(set(paid)), "no call repeated"
    per_step = [len(e["batches"]) + len(e["merges"]) for e in events]
    assert len(paid) == sum(per_step)


def test_a_failed_proposal_still_journals_the_analysis_it_paid_for(tmp_path, monkeypatch):
    class Down(Client):
        def complete(self, prompt: str, *, system: str = "", **kwargs: Any) -> str:
            if system in ANALYST_SYSTEMS + MERGE_SYSTEMS:
                return super().complete(prompt, system=system, **kwargs)
            raise RuntimeError("503 overloaded")

    client = Down()
    loop = _loop_run(tmp_path, monkeypatch, client, epochs=1)
    events = _journal(loop, "analyst_findings")
    assert events and events[0]["calls"] == len(client.of(ANALYST_SYSTEMS + MERGE_SYSTEMS)) > 0
    assert loop.optimizer.proposal_failures, "setup: the proposal call failed"


def test_a_spent_budget_mid_stage_journals_what_was_paid(tmp_path, monkeypatch):
    from refactory_dsh.budgets import BudgetExhausted

    def analyst(system: str, prompt: str) -> str:
        if system == analysts.SUCCESS_SYSTEM:
            raise BudgetExhausted("tokens spent")
        return json.dumps({"findings": [{"finding": "x", "items": _items(prompt)}]})

    client = Client(analyst=analyst)
    optimizer = AutoresearchOptimizer(client)
    records = [_rec("f0", False), _rec("s0", True)]
    with pytest.raises(BudgetExhausted):
        optimizer.propose(_ctx(records, group_size=1), 1, [])
    partial = optimizer.last_analysis
    assert partial["calls"] == 2 and partial["error"].startswith("BudgetExhausted")
    assert analysts.journal_entry(partial)["error"].startswith("BudgetExhausted")


def test_the_memory_note_reaches_every_analyst_and_merge_and_the_proposal():
    client = Client()
    records = [_rec(f"f{i}", False) for i in range(2)] + [_rec(f"s{i}", True) for i in range(2)]
    ctx = replace(_ctx(records, group_size=1),
                  memory={"text": "NOTE-TEXT: prefer checks", "epoch": 2})
    AutoresearchOptimizer(client).propose(ctx, 1, [])
    shown = client.of(ANALYST_SYSTEMS + MERGE_SYSTEMS)
    assert len(shown) == 4 + 3, "every analyst, every merge"
    for prompt in shown:
        assert "## Optimizer memory" in prompt and "NOTE-TEXT: prefer checks" in prompt
        assert memory.MEMORY_WEIGHT in prompt
    assert "NOTE-TEXT: prefer checks" in client.proposal()
    stale = Client()
    AutoresearchOptimizer(stale).propose(replace(ctx, memory={
        **ctx.memory, "not_updated": {"epoch": 3, "why": "TimeoutError: slow"}}), 1, [])
    for prompt in stale.of(ANALYST_SYSTEMS + MERGE_SYSTEMS):
        assert "NOT UPDATED in epoch 3" in prompt and "TimeoutError: slow" in prompt
    without = Client()
    AutoresearchOptimizer(without).propose(replace(ctx, memory={}), 1, [])
    assert not any("## Optimizer memory" in p for p in without.calls for p in p)


def test_a_level_merge_drops_ids_no_analyst_read():
    def merge(system: str, prompt: str) -> str:
        return json.dumps({"findings": [{"finding": "merged", "items": ["f0", "v9", "x1"]}]})

    client = Client(merge=merge)
    optimizer = AutoresearchOptimizer(client)
    optimizer.propose(_ctx([_rec(f"f{i}", False) for i in range(3)], group_size=1), 1, [])
    (found,) = optimizer.last_analysis["findings"]
    assert found["items"] == ["f0"] and found["not_in_batch"] == ["v9", "x1"]
    assert "v9" not in client.proposal() and "x1" not in client.proposal()


def test_the_items_the_analysts_cite_appear_in_the_table():
    """Twelve failed items that do not fit one request; the analysts cite only f9:
    with inline traces off (analysts ran), the table lists all items, and the proposer
    may ask for specific traces via need_traces."""
    def merge(system: str, prompt: str) -> str:
        return json.dumps({"findings": [{"finding": "CITED", "items": ["f9"]}]})

    client = Client(merge=merge)
    records = [_rec(f"f{i}", False, steps={"a": (f"IN {i}", "O" * 1000)}) for i in range(12)]
    ctx = replace(_ctx(records, group_size=4), evidence_budget=8000)
    AutoresearchOptimizer(client).propose(ctx, 1, [])
    request = client.proposal()
    assert "### Some items in full" not in request, "inline traces off when analysts ran"
    assert "### Every item" in request, "the table must appear"
    assert "need_traces" in request, "need_traces offered when analysts ran"
    assert "f9" in request, "the cited item appears in the table"


def test_at_most_the_concurrency_cap_of_calls_run_at_once_merges_included():
    in_flight = {"now": 0, "most": 0}
    lock = threading.Lock()
    barrier = threading.Barrier(analysts.CONCURRENCY)
    # Level-1 merges of 12 + 12 lists in pairs: 12 merge calls are asked for at once; a
    # barrier one wider than the cap holds them until the cap would be passed.
    merges = threading.Barrier(analysts.CONCURRENCY + 1)

    class Counting(Client):
        def complete(self, prompt: str, *, system: str = "", **kwargs: Any) -> str:
            if system not in ANALYST_SYSTEMS + MERGE_SYSTEMS:
                return super().complete(prompt, system=system, **kwargs)
            with lock:
                in_flight["now"] += 1
                in_flight["most"] = max(in_flight["most"], in_flight["now"])
            try:
                try:
                    (barrier if system in ANALYST_SYSTEMS else merges).wait(timeout=0.5)
                except threading.BrokenBarrierError:
                    pass
                return super().complete(prompt, system=system, **kwargs)
            finally:
                with lock:
                    in_flight["now"] -= 1

    records = [_rec(f"f{i}", False) for i in range(12)] + [_rec(f"s{i}", True) for i in range(12)]
    optimizer = AutoresearchOptimizer(Counting())
    optimizer.propose(_ctx(records, group_size=1, merge_batch_size=2), 1, [])
    assert in_flight["most"] == analysts.CONCURRENCY == 8
    assert all(not b["error"] for b in optimizer.last_analysis["batches"])


@pytest.mark.parametrize("fatal", ["cancelled", "model_choice"])
def test_a_cancelled_run_or_a_missing_model_choice_stops_the_proposal(fatal):
    from concurrent.futures import CancelledError

    from refactory_dsh.model import ModelChoiceError

    def analyst(system: str, prompt: str) -> str:
        raise CancelledError() if fatal == "cancelled" else ModelChoiceError("no model chosen")

    with pytest.raises(CancelledError if fatal == "cancelled" else ModelChoiceError):
        AutoresearchOptimizer(Client(analyst=analyst)).propose(_ctx([_rec("f0", False)]), 1, [])


def test_a_proposer_that_asks_no_model_is_refused_and_a_custom_strategy_warned(
        tmp_path, monkeypatch):
    from refactory_dsh.loop import LoopError
    from refactory_dsh.outerloop import OuterLoop

    with _patch_mode(LevelProbe):
        loop = _loop(tmp_path, analysts=True)  # the random proposer
        with pytest.raises(LoopError, match="asks no model"):
            loop.run()
        quiet = _loop(tmp_path / "quiet")
        with __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("error")
            quiet.set_custom_strategy(OuterLoop())
        warned = _loop(tmp_path / "warned", analysts=True)
        with pytest.warns(RuntimeWarning, match="builds its own optimizer requests"):
            warned.set_custom_strategy(OuterLoop())


def _long(item: str, chars: int, passed: bool = False) -> dict[str, Any]:
    """An item of four steps whose texts add up to about ``chars`` characters."""
    each = chars // 8
    # Each text its own (a step's prompt does not repeat another's), so the item stays
    # this long when a request says a repeated instruction once.
    return _rec(item, passed, steps={f"s{n}": (f"{item}-{n} " + "I" * each,
                                               f"{item}-{n} " + "O" * each) for n in range(4)})


def _bare(text: str) -> str:
    """``text`` without its steps' ``Ran as:`` lines, which a request says once, at a step's
    first run in it (`evidence.said_once`): an item's other lines are the same wherever it
    sits."""
    return "\n".join(line for line in text.split("\n")
                     if not line.startswith(f"{evidence.RAN_AS}: "))


def _whole(record: dict, ctx, pipeline: str | None = None) -> str:
    """An item whole, as an analyst request with ``ctx``'s items and ``pipeline`` (the
    request's own when not given) renders it: its steps' settings said once."""
    pipeline = analysts.pipeline_text(ctx) if pipeline is None else pipeline
    return analysts.item_text(record, settled=analysts.shown_settled(pipeline, ctx.item_records))


def test_a_small_batch_of_long_traces_is_not_clipped():
    """Three four-step items of about 75000 characters each: 225000 together fit the
    call's room, so none is clipped (an equal fixed share per item would have cut them)."""
    assert analysts.ANALYST_ROOM == 250000
    group = [_long(f"f{i}", 75000) for i in range(3)]
    ctx = _ctx(group)
    prompt, clip = analysts.analyst_batch(ctx, "failure", 1, 1, group, "PIPE")
    assert clip == {"items": 0, "chars": 0}
    assert "chars omitted" not in prompt
    assert all(_bare(_whole(record, ctx, "PIPE")) in _bare(prompt) for record in group)
    assert len(prompt) <= analysts.ANALYST_ROOM


def test_a_batch_over_the_room_has_its_longest_items_clipped_to_one_length():
    shorts = [_long(f"s{i}", 5000) for i in range(6)]
    longs = [_long("f6", 300000), _long("f7", 400000)]
    group = shorts + longs
    ctx = _ctx(group)
    prompt, clip = analysts.analyst_batch(ctx, "failure", 1, 1, group, "PIPE")
    assert len(prompt) <= analysts.ANALYST_ROOM
    blocks = {item: prompt.split(f"### Item {item} ")[1].split("\n\n### Item ")[0]
              .split("\n\n## Answer")[0] for item in ("s0", "f6", "f7")}
    assert "chars omitted" not in blocks["s0"], "the short items stay whole"
    assert all(_bare(_whole(r, ctx, "PIPE")) in _bare(prompt) for r in shorts)
    assert "chars omitted" in blocks["f6"] and "chars omitted" in blocks["f7"]
    # Both long items are cut to the same length (within one clipped text's rounding),
    # and together they use the room the short ones leave.
    assert abs(len(blocks["f6"]) - len(blocks["f7"])) <= 200
    # The room holds the system prompt too.
    assert len(prompt) + len(analysts.system("failure")) > analysts.ANALYST_ROOM - 2000
    wholes = {r["id"]: len(_whole(r, ctx, "PIPE")) for r in longs}
    assert clip["items"] == 2
    left_out = sum(wholes.values()) - sum(len(prompt.split(f"### Item {i} ")[1]
                                              .split("\n\n### Item ")[0]
                                              .split("\n\n## Answer")[0]) + len(f"### Item {i} ")
                                          for i in ("f6", "f7"))
    # What is stated is the sum of the cuts as their marks state them: more than the
    # prompt's net shrink, since each mark and the clipped notice take room themselves.
    marks = [int(n.replace(",", "")) for n in re.findall(r"([\d,]+) chars omitted\]", prompt)]
    assert clip["chars"] == sum(marks) > left_out + 100


def test_the_item_cap_fills_the_room_and_keeps_its_floor():
    assert analysts.item_cap([10, 20], 30) is None, "fits whole"
    assert analysts.item_cap([1000, 9000, 9000], 15000) == 7000
    assert analysts.item_cap([90000] * 8, 8000) == analysts.ITEM_FLOOR


def test_clipped_items_and_characters_are_journaled_and_reported():
    """Only an item longer than the room on its own is cut: it is a batch of its own,
    the others stay whole in theirs, and the cut is counted."""
    group = [_long("f0", 600000)] + [_rec(f"f{i}", False) for i in range(1, 8)]
    client = Client()
    optimizer = AutoresearchOptimizer(client)
    ctx = _ctx(group)
    optimizer.propose(ctx, 1, [])
    entry = analysts.journal_entry(optimizer.last_analysis)
    (batch,) = [b for b in entry["batches"] if b["clipped"]]
    assert batch["items"] == ["f0"], "the long item alone"
    assert sorted(i for b in entry["batches"] for i in b["items"]) == sorted(
        r["id"] for r in group)
    for prompt in client.of((analysts.FAILURE_SYSTEM,)):
        if _items(prompt) != ["f0"]:
            assert "chars omitted" not in prompt
            assert all(_bare(_whole(r, ctx)) in _bare(prompt) for r in group
                       if r["id"] in _items(prompt))
    assert entry["clipped_items"] == batch["clipped"] == 1
    assert entry["clipped_chars"] == batch["clipped_chars"] > 100000
    from refactory_dsh.loop import LoopConfig, _analysts_report, _analysts_section

    report = _analysts_report([{**entry, "epoch": 1, "generation": 1}],
                              LoopConfig(analysts=True))
    assert report["clipped_items"] == 1 and report["clipped_chars"] == entry["clipped_chars"]
    assert (f"1 item trace(s) were clipped to fit an analyst's room "
            f"({entry['clipped_chars']} characters left out)"
            in "\n".join(_analysts_section(report)))


# ── long traces: split across calls, never cut ─────────────────────────────


def test_long_traces_are_split_across_batches_whole_never_cut(tmp_path):
    """Eight four-step items of 80000 characters: together past one call's room. They
    are split across batches, every item whole in exactly one, rather than cut; each
    request, system prompt included, stays within the room."""
    group = [_long(f"f{i}", 80000) for i in range(8)]
    client = Client()
    optimizer = AutoresearchOptimizer(client)
    optimizer.trace_path = tmp_path / "optimizer_trace.jsonl"
    ctx = _ctx(group)
    optimizer.propose(ctx, 1, [])
    prompts = client.of((analysts.FAILURE_SYSTEM,))
    assert len(prompts) > 1, "more than one call"
    for prompt in prompts:
        assert "chars omitted" not in prompt and "clipped head and tail" not in prompt
        assert len(analysts.FAILURE_SYSTEM) + len(prompt) <= analysts.ANALYST_ROOM
    read = [item for prompt in prompts for item in _items(prompt)]
    assert sorted(read) == sorted(r["id"] for r in group), "every item exactly once"
    assert all(_bare(_whole(r, ctx)) in _bare(next(p for p in prompts if r["id"] in _items(p)))
               for r in group), "whole"
    batches = optimizer.last_analysis["batches"]
    assert [b["index"] for b in batches] == list(range(1, len(prompts) + 1))
    assert all(b["clipped"] == 0 for b in batches)
    assert analysts.journal_entry(optimizer.last_analysis)["clipped_items"] == 0
    # The batches are the same on a resume, so every call is answered from its cache.
    for held in (tmp_path / "analyst_findings").glob("round-*.json"):
        held.unlink()
    again = Client()
    resumed = AutoresearchOptimizer(again)
    resumed.trace_path = tmp_path / "optimizer_trace.jsonl"
    resumed.propose(_ctx(group), 1, [])
    assert again.of(ANALYST_SYSTEMS + MERGE_SYSTEMS) == []
    assert [b["items"] for b in resumed.last_analysis["batches"]] == [b["items"] for b in batches]


def test_batches_fill_to_the_room_in_order_and_keep_group_size_and_the_cap():
    failures = [_rec(f"f{i}", False) for i in range(6)]
    successes = [_rec(f"s{i}", True) for i in range(3)]
    sizes = {"f0": 3, "f1": 3, "f2": 5, "f3": 1, "f4": 1, "f5": 1, "s0": 1, "s1": 1, "s2": 1}

    def fits(kind: str, group: list[dict[str, Any]]) -> bool:
        return sum(sizes[r["id"]] for r in group) <= 6

    plan, left = analysts.batches(failures, successes, group_size=2, fits=fits)
    assert [(k, i, [r["id"] for r in g]) for k, i, g in plan] == [
        ("failure", 1, ["f0", "f1"]), ("failure", 2, ["f2", "f3"]), ("failure", 3, ["f4", "f5"]),
        ("success", 1, ["s0", "s1"]), ("success", 2, ["s2"])]
    roomy, _ = analysts.batches(failures, successes, group_size=8, fits=fits)
    assert [[r["id"] for r in g] for _k, _i, g in roomy] == [
        ["f0", "f1"], ["f2", "f3"], ["f4", "f5"], ["s0", "s1", "s2"]], "closed by size"
    capped, left = analysts.batches(failures, successes, group_size=8, fits=fits,
                                    max_batches=2)
    assert len(capped) == 2 and left == {"failure": 2, "success": 3}
    lone, _ = analysts.batches([_rec("big", False)], [], group_size=8,
                               fits=lambda kind, group: False)
    assert [[r["id"] for r in g] for _k, _i, g in lone] == [["big"]], "too long alone"


def test_the_packer_measures_the_request_as_the_builder_makes_it():
    group = [_long(f"f{i}", 30000) for i in range(3)]
    ctx = _ctx(group)
    pipeline = analysts.pipeline_text(ctx)
    prompt, clip = analysts.analyst_batch(ctx, "failure", 1, 1, group, pipeline)
    need = len(analysts.FAILURE_SYSTEM) + len(prompt)
    assert clip == {"items": 0, "chars": 0}
    assert analysts.packer(ctx, pipeline, group, [], room=need)("failure", group)
    assert not analysts.packer(ctx, pipeline, group, [], room=need - 1)("failure", group)


# ── delta review: step keys and journaling after a resume ──────────────────


def test_each_parent_and_each_train_sample_gets_its_own_analysis():
    client = Client()
    optimizer = AutoresearchOptimizer(client)
    records = [_rec("f0", False), _rec("f1", False), _rec("s0", True)]
    base = replace(_ctx(records, group_size=1), parent="p1")
    optimizer.propose(base, 1, [])
    first = optimizer.last_analysis
    optimizer.propose(replace(base, parent="p2"), 1, [])
    other_parent = optimizer.last_analysis
    assert other_parent is not first and other_parent["key"] != first["key"]
    assert other_parent["candidate"] == "p2"
    resampled = [_rec("f2", False), _rec("s1", True)]
    optimizer.propose(replace(base, item_records=resampled), 1, [])
    other_sample = optimizer.last_analysis
    assert other_sample is not first and other_sample["key"] != first["key"]
    assert {i for b in other_sample["batches"] for i in b["items"]} == {"f2", "s1"}
    assert other_sample["calls"] > 0, "new items, new calls"


def _keep(analyses: list[dict[str, Any]], analysis: dict[str, Any]) -> list[tuple[str, dict]]:
    """``Loop._keep_analysis`` on a loop that has journaled ``analyses`` (as a resume
    replays them); what it journals."""
    from types import SimpleNamespace

    from refactory_dsh.loop import Loop

    journal: list[tuple[str, dict]] = []
    stub = SimpleNamespace(config=SimpleNamespace(analysts=True),
                           optimizer=SimpleNamespace(last_analysis=analysis),
                           _analyses=analyses, epoch=1, generation=1,
                           _journal=lambda event, **entry: journal.append((event, entry)))
    Loop._keep_analysis(stub)  # type: ignore[arg-type]
    return journal


def _made(**overrides: Any) -> dict[str, Any]:
    return {"key": "K", "candidate": "c", "merges": [], "calls": 1, "cached": 8,
            "batches": [{"kind": "failure", "index": 1, "items": ["f0"], "error": None}],
            "findings": [{"finding": "new", "items": ["f0"]}], **overrides}


@pytest.mark.parametrize("earlier", [
    {"batches": [{"kind": "failure", "index": 1, "items": ["f0"], "error": "RuntimeError: 503"}]},
    {"merges": [{"step": "final", "level": 0, "batch": 1, "error": "ValueError: no json"}]},
    {"error": "BudgetExhausted: tokens spent", "findings": []},
], ids=["failed batch", "failed merge", "stopped by the budget"])
def test_a_step_remade_after_an_incomplete_analysis_is_journaled_again(earlier):
    """After a resume the journal holds the step's incomplete first analysis; the step is
    remade (its failed call paid again) and that analysis, the one the proposer saw, is
    journaled too, so every paid call is counted."""
    first = {"epoch": 1, "generation": 1, "key": "K", "calls": 9, "cached": 0,
             "batches": [{"kind": "failure", "index": 1, "items": ["f0"], "error": None}],
             "merges": [], "findings": [{"finding": "old"}], **earlier}
    journal = _keep([first], _made())
    assert [event for event, _e in journal] == ["analyst_findings"]
    assert journal[0][1]["findings"] == [{"finding": "new", "items": ["f0"]}]
    assert journal[0][1]["calls"] == 1


def test_a_complete_analysis_or_the_same_incomplete_one_is_not_journaled_twice():
    complete = {"epoch": 1, "generation": 1, **analysts.journal_entry(_made())}
    assert _keep([complete], _made(calls=0, cached=9)) == [], "reloaded after a resume"
    failed = _made(batches=[{"kind": "failure", "index": 1, "items": ["f0"],
                             "error": "RuntimeError: 503"}])
    analyses: list[dict[str, Any]] = []
    assert len(_keep(analyses, failed)) == 1 and len(analyses) == 1
    assert _keep(analyses, failed) == [], "a retry reusing the same incomplete analysis"


# ── context overflow: one retry at half the length ─────────────────────────


TOO_LONG = "prompt is too long: 212000 tokens > 200000 maximum"


class Overflowing(Client):
    """Refuses as too long every analyst or merge prompt over ``limit`` characters (the
    model's context), as the Claude Code runner words it."""

    def __init__(self, limit: int, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.limit = limit

    def complete(self, prompt: str, *, system: str = "", **kwargs: Any) -> str:
        if system in ANALYST_SYSTEMS + MERGE_SYSTEMS and len(prompt) > self.limit:
            with self.lock:
                self.calls.append((system, prompt))
            raise RuntimeError(f"claude_code worker failed: {TOO_LONG}")
        return super().complete(prompt, system=system, **kwargs)


def test_an_analyst_too_long_for_the_context_is_retried_once_at_half_its_length(tmp_path):
    group = [_long(f"f{i}", 60000) for i in range(4)]  # ~240k: fits the room, not the model
    client = Overflowing(limit=150000)
    optimizer = AutoresearchOptimizer(client)
    optimizer.trace_path = tmp_path / "optimizer_trace.jsonl"
    optimizer.propose(_ctx(group), 1, [])
    first, second = client.of((analysts.FAILURE_SYSTEM,))
    assert len(second) <= len(first) // 2 < len(first), "re-made at half the length"
    assert "chars omitted" in second and "chars omitted" not in first
    # Re-clipped by the same water-filling: every item cut to one length.
    blocks = [second.split(f"### Item f{i} ")[1].split("\n\n### Item ")[0]
              .split("\n\n## Answer")[0] for i in range(4)]
    assert max(map(len, blocks)) - min(map(len, blocks)) <= 200
    (batch,) = optimizer.last_analysis["batches"]
    assert batch["context_retry"] is True and not batch["error"] and batch["findings"] == 1
    assert batch["clipped"] == 4 and batch["clipped_chars"] > 100000, "the retried clip"
    assert optimizer.last_analysis["calls"] == 2
    entry = analysts.journal_entry(optimizer.last_analysis)
    assert entry["context_retries"] == 1 and entry["batches"][0]["context_retry"] is True
    trace = [json.loads(line) for line in optimizer.trace_path.read_text().splitlines()]
    failed, retried = [t for t in trace if t["kind"] == "analyst_failure"]
    assert TOO_LONG in failed["error"] and retried.get("context_retry") and not retried["error"]
    # Cached under the original call: made again (a resumed run), nothing is paid and
    # the retry is still recorded.
    again = Overflowing(limit=150000)
    resumed = AutoresearchOptimizer(again)
    resumed.trace_path = tmp_path / "optimizer_trace.jsonl"
    for held in (tmp_path / "analyst_findings").glob("round-*.json"):
        held.unlink()
    resumed.propose(_ctx(group), 1, [])
    assert again.of(ANALYST_SYSTEMS + MERGE_SYSTEMS) == []
    (batch,) = resumed.last_analysis["batches"]
    assert batch["context_retry"] is True and batch["clipped"] == 4


def test_a_retry_that_is_still_too_long_gives_up_and_other_errors_are_retried_as_skillopt():
    group = [_long(f"f{i}", 60000) for i in range(4)]
    client = Overflowing(limit=1000)
    optimizer = AutoresearchOptimizer(client)
    optimizer.propose(_ctx(group), 1, [])
    assert len(client.of((analysts.FAILURE_SYSTEM,))) == 2, "once, not more"
    (batch,) = optimizer.last_analysis["batches"]
    assert batch["context_retry"] is True and TOO_LONG in batch["error"]

    def down(system: str, prompt: str) -> str:
        raise RuntimeError("503 overloaded")

    other = Client(analyst=down)
    plain = AutoresearchOptimizer(other)
    plain.propose(_ctx([_rec("f0", False)]), 1, [])
    assert len(other.of((analysts.FAILURE_SYSTEM,))) == 3, "SkillOpt's three attempts"
    (batch,) = plain.last_analysis["batches"]
    assert "context_retry" not in batch and "503" in batch["error"]


def test_a_merge_too_long_for_the_context_is_retried_with_its_pipeline_clipped():
    records = [_rec(f"f{i}", False) for i in range(2)] + [_rec("s0", True)]
    ctx = _ctx(records, group_size=1)
    ctx = replace(ctx, knobs=[*ctx.knobs, {"name": "big", "kind": "str",
                                           "value": "B" * 19000, "frozen": False}])
    sizes = {}

    class MergeOverflow(Client):
        def complete(self, prompt: str, *, system: str = "", **kwargs: Any) -> str:
            if system == analysts.MERGE_FAILURE_SYSTEM:
                with self.lock:
                    self.calls.append((system, prompt))
                if len(prompt) > 15000:
                    sizes.setdefault("first", len(prompt))
                    raise RuntimeError(f"invalid_request_error: {TOO_LONG}")
                sizes["retry"] = len(prompt)
                return json.dumps({"findings": [{"finding": "merged", "items": ["f0"]}]})
            return super().complete(prompt, system=system, **kwargs)

    client = MergeOverflow()
    optimizer = AutoresearchOptimizer(client)
    optimizer.propose(ctx, 1, [])
    assert sizes["retry"] <= sizes["first"] // 2
    (merge,) = [m for m in optimizer.last_analysis["merges"] if m["step"] == "failure"]
    assert merge["context_retry"] is True and not merge["error"] and not merge["fallback"]
    assert analysts.journal_entry(optimizer.last_analysis)["context_retries"] == 1
    retried = client.of((analysts.MERGE_FAILURE_SYSTEM,))[-1]
    assert '"finding": "FAILURE over' in retried, "the findings stay whole"


def test_an_unreadable_answer_that_mentions_a_context_window_is_not_retried():
    """Only the model call's own failure says the prompt did not fit: an answer in prose
    fails to parse, and the parse error quotes the answer, so an analyst that writes
    "context window" must not be re-asked at half the length or counted as a retry."""
    def prose(system: str, prompt: str) -> str:
        return "The traces are long, but they fit my context window: the draft step drops units."

    client = Client(analyst=prose)
    optimizer = AutoresearchOptimizer(client)
    optimizer.propose(_ctx([_rec("f0", False)]), 1, [])
    assert len(client.of((analysts.FAILURE_SYSTEM,))) == 1, "asked once"
    (batch,) = optimizer.last_analysis["batches"]
    assert "no JSON object" in batch["error"] and "context window" in batch["error"]
    assert "context_retry" not in batch
    assert analysts.journal_entry(optimizer.last_analysis)["context_retries"] == 0


def test_a_step_remade_after_a_resume_counts_its_cached_retry_and_clipping_once(tmp_path):
    """The first process's step pays a context retry (4 items clipped) and fails its
    success batch, so it is journaled incomplete; after a resume the step is remade, the
    retried batch answered from the cache: the report counts the retry and the clipping
    once, from the step that paid for them."""
    from refactory_dsh.loop import LoopConfig, _analysts_report

    group = [_long(f"f{i}", 60000) for i in range(4)] + [_rec("s0", True)]

    class Flaky(Overflowing):
        down = True

        def complete(self, prompt: str, *, system: str = "", **kwargs: Any) -> str:
            if system == analysts.SUCCESS_SYSTEM and self.down:
                raise RuntimeError("503 overloaded")
            return super().complete(prompt, system=system, **kwargs)

    analyses: list[dict[str, Any]] = []
    first = AutoresearchOptimizer(Flaky(limit=150000))
    first.trace_path = tmp_path / "optimizer_trace.jsonl"
    first.propose(_ctx(group, group_size=4), 1, [])
    assert len(_keep(analyses, first.last_analysis)) == 1
    assert analyses[0]["context_retries"] == 1 and analyses[0]["clipped_items"] == 4
    assert not list((tmp_path / "analyst_findings").glob("round-*.json")), "incomplete"
    again = Flaky(limit=150000)
    again.down = False
    resumed = AutoresearchOptimizer(again)
    resumed.trace_path = tmp_path / "optimizer_trace.jsonl"
    resumed.propose(_ctx(group, group_size=4), 1, [])
    assert again.of((analysts.FAILURE_SYSTEM,)) == [], "the retried batch is cached"
    failure = next(b for b in resumed.last_analysis["batches"] if b["kind"] == "failure")
    assert failure["context_retry"] is True and failure["cached"] is True
    assert failure["clipped"] == 4, "the batch still says what the analyst read"
    assert len(_keep(analyses, resumed.last_analysis)) == 1, "the remade step is journaled"
    assert analyses[1]["context_retries"] == 0 and analyses[1]["clipped_items"] == 0
    report = _analysts_report(analyses, LoopConfig(analysts=True))
    assert report["context_retries"] == 1 and report["clipped_items"] == 4
    assert report["clipped_chars"] == analyses[0]["clipped_chars"] > 100000


def test_an_analysis_reloaded_whole_after_a_resume_counts_no_retry_or_clipping(tmp_path):
    group = [_long(f"f{i}", 60000) for i in range(4)]
    first = AutoresearchOptimizer(Overflowing(limit=150000))
    first.trace_path = tmp_path / "optimizer_trace.jsonl"
    first.propose(_ctx(group), 1, [])
    assert analysts.journal_entry(first.last_analysis)["context_retries"] == 1
    resumed = AutoresearchOptimizer(Overflowing(limit=150000))
    resumed.trace_path = tmp_path / "optimizer_trace.jsonl"
    resumed.propose(_ctx(group), 1, [])
    assert resumed.last_analysis["calls"] == 0, "reloaded from the step's own record"
    entry = analysts.journal_entry(resumed.last_analysis)
    assert entry["context_retries"] == 0 and entry["clipped_items"] == 0
    assert entry["batches"][0]["cached"] is True


def test_only_paid_calls_count_their_retries_and_clipping():
    paid = {"kind": "failure", "index": 1, "items": ["f0"], "clipped": 2, "clipped_chars": 50,
            "context_retry": True, "error": None}
    merge = {"step": "failure", "level": 1, "batch": 1, "context_retry": True, "error": None}
    entry = analysts.journal_entry(_made(
        batches=[paid, {**paid, "index": 2, "cached": True}],
        merges=[merge, {**merge, "batch": 2, "cached": True}]))
    assert entry["context_retries"] == 2 and entry["clipped_items"] == 2
    assert entry["clipped_chars"] == 50
    assert [b.get("cached") for b in entry["batches"]] == [None, True]


@pytest.mark.parametrize("error,overflow", [
    ("prompt is too long: 212000 tokens > 200000 maximum", True),
    ("Input is too long for requested model.", True),
    ("context_length_exceeded", True),
    ("This model's maximum context length is 200000 tokens", True),
    # DSH, a proposal request that left DeepSeek V4.1-Flash's window no room to answer.
    ("CompletionFailed: model completion failed (exit 1): dsh: max-tokens: the model reached "
     "its output token limit before it finished (32000 tokens)", True),
    ("503 overloaded", False), ("rate_limit_error", False), ("", False)])
def test_what_counts_as_a_context_overflow(error, overflow):
    assert analysts.context_overflow(error) is overflow


def test_context_retries_are_reported():
    from refactory_dsh.loop import LoopConfig, _analysts_report, _analysts_section

    entry = {"epoch": 1, "generation": 1, "batches": [], "merges": [], "calls": 3,
             "cached": 0, "findings": [], "context_retries": 2}
    report = _analysts_report([entry], LoopConfig(analysts=True))
    assert report["context_retries"] == 2
    assert ("2 call(s) were too long for the model's context and retried once at half "
            "the length" in "\n".join(_analysts_section(report)))


# ── the findings are shown whole ───────────────────────────────────────────


LONG_FINDING = ("F" * 900 + "\nThe decide prompt reads:\n## Rules\n- line one\n- line two\n"
                + "c" * 1400)
#: The D-run shape: a finding past the old 600-character cut quoting a prompt of several
#: lines, six quotes and a structure note past the old 200.
FULL = {"source": "failure", "finding": LONG_FINDING,
        "where": {"nodes": ["final"], "structure": "S" * 400}, "items": ["f0"],
        "evidence": [f"QUOTE-{k} " + "q" * 300 for k in range(6)]}


def test_a_finding_is_shown_whole_with_its_line_breaks_and_quotes():
    section = "\n".join(analysts.section_lines({"findings": [FULL], "batches": []}))
    quoted = evidence.quoted(LONG_FINDING)
    assert "F" * 900 in section and quoted in section, "no 600-character cut"
    assert "\n## Rules\n- line one\n- line two\n" in section, "byte-exact, its layout kept"
    assert own_headings(section) == ["## What the analysts found, ranked"], "fenced: no heading"
    assert "S" * 400 in section
    assert all(f"QUOTE-{k} " + "q" * 300 in section for k in range(6)), "every quote, whole"
    assert "[cut:" not in section


def test_an_errored_items_error_is_said_once():
    error = "compare: CompletionTimeout: model completion timed out after 1798s"
    record = {**_rec("f0", False, error=error), "fail_reason": error}
    text = analysts.item_text(record)
    assert text.count(error) == 1 and f"Error: {error}" in text and "Grader:" not in text
    other = analysts.item_text({**_rec("f1", False, error=error)})
    assert "Grader: GRADER f1" in other and f"Error: {error}" in other


def test_an_answer_that_is_not_valid_json_says_so_and_where_never_no_findings(tmp_path):
    """The S1-s42 analyst_success reply (round 1, group 2): an unescaped `"` inside an
    evidence string. Its top-level object does not parse; the call's error says the JSON
    is invalid with the parser's message and where, and never reads a nested object (a
    finding's "where") as the answer and reports it as having no findings list."""
    from pathlib import Path

    from refactory_dsh.optim.random_optimizer import extract_json, reply_object

    reply = (Path(__file__).parent / "fixtures" / "analyst_reply_unescaped_quote.txt").read_text()
    assert "findings" not in extract_json(reply), "setup: the old reading took a nested object"
    with pytest.raises(ValueError) as caught:
        reply_object(reply)
    said = str(caught.value)
    assert said.startswith("the answer's JSON object is not valid JSON: Expecting ',' "
                           "delimiter at line"), said
    assert "⟨HERE⟩" in said and 'Option C ("for every such f")' not in said.split("⟨HERE⟩")[1]

    def analyst(system: str, prompt: str) -> str:
        return reply if system == analysts.SUCCESS_SYSTEM else json.dumps(
            {"findings": [{"finding": "ok", "items": _items(prompt)}]})

    client = Client(analyst=analyst)
    optimizer = AutoresearchOptimizer(client)
    optimizer.trace_path = tmp_path / "optimizer_trace.jsonl"
    optimizer.propose(_ctx([_rec("f0", False), _rec("s0", True)], group_size=1), 1, [])
    trace = [json.loads(line) for line in optimizer.trace_path.read_text().splitlines()]
    (failed,) = [t for t in trace if t["kind"] == "analyst_success"]
    assert "not valid JSON: Expecting ',' delimiter" in failed["error"]
    assert 'no "findings" list' not in failed["error"]


def test_a_long_setting_is_clipped_once_and_says_its_true_omitted_count():
    """A 5,006-character text at a 1,000-character limit: one marker, and it says 4,006
    characters were left out (a second clip would cut out the first marker and say 35)."""
    from refactory_dsh.optim.base import _settings_lines

    text = "HEAD\n" + "x" * 4997 + "\nEND"
    assert len(text) == 5006
    lines = _settings_lines([{"name": "long", "kind": "str", "value": text, "frozen": False}],
                            1000, exact=False)
    shown = "\n".join(lines)
    marks = __import__("re").findall(r"\[\.\.\. (\d+) characters omitted \.\.\.\]", shown)
    assert marks == ["4006"], marks
    assert f"{len(text)} characters)" in shown


def test_an_items_expected_choice_text_is_said_once_in_an_analyst_request():
    """An analyst's item shows its choices with its input, so its expected answer is the
    label alone and the choice's long text appears once."""
    text = ("Every bounded sequence in a complete metric space has a subsequence that is "
            "Cauchy, and it converges whenever the space is also totally bounded")
    record = {**_rec("t1", False), "label": "C", "label_text": text,
              "metadata": {"question": "QUESTION t1",
                           "choices": [{"label": "A", "text": "None"},
                                       {"label": "C", "text": text}]}}
    client = Client()
    AutoresearchOptimizer(client).propose(_ctx([record, _rec("t2", True)]), 1, [])
    failure = client.of((analysts.FAILURE_SYSTEM,))[0]
    assert "Expected: C; Given: PRED t1" in failure
    assert failure.count(text) == 1 and f"C. {text}" in failure


def test_an_analysts_item_does_not_repeat_a_steps_own_settings():
    """A step's instructions are its settings, shown once in the pipeline: the item says
    only what else its prompt held (`base.settled_for`), as the proposer's items do."""
    steps = {"draft": ("BOUND-VALUE\nDRAFT-IN t1", "DRAFT-OUT t1"),
             "final": ("FINAL-IN t1", "FINAL-OUT t1")}
    client = Client()
    AutoresearchOptimizer(client).propose(_ctx([_rec("t1", False, steps=steps),
                                                _rec("t2", True)]), 1, [])
    failure = client.of((analysts.FAILURE_SYSTEM,))[0]
    item = failure.split("### Item t1", 1)[1]
    assert "BOUND-VALUE" in failure.split("### Item t1", 1)[0], "in the settings"
    assert "BOUND-VALUE" not in item
    assert "Also in its prompt (not in its settings):\n```\nDRAFT-IN t1\n```" in item


def test_an_analysts_round_keeps_what_its_renderings_read_again(monkeypatch):
    """The round runs inside `evidence.keeping`: every analyst batch it renders (and
    renders again to fit) shares the round's kept texts, so items are read once."""
    from refactory_dsh.optim import evidence

    depths: list[int] = []
    real = analysts.analyst_batch

    def recording(*args, **kwargs):
        depths.append(evidence._KEEP["depth"])  # noqa: SLF001
        return real(*args, **kwargs)

    monkeypatch.setattr(analysts, "analyst_batch", recording)
    AutoresearchOptimizer(Client()).propose(_ctx([_rec("t1", False), _rec("t2", True)]), 1, [])
    assert depths and all(depth > 0 for depth in depths), depths


# ── what a step with tools did: its tool calls and their results ─────────────

def _with_tools(record: dict[str, Any], output: str = "ROWS 1-9") -> dict[str, Any]:
    return {**record, "step_visits": [{"step": "draft", "visit": 1, "status": "delivered", "tool_calls": [
        {"tool": "Bash", "input": f"view {record['id']}", "is_error": False,
         "output": f"TOOLOUT {record['id']} {output}"}]}]}


def test_an_item_shows_its_steps_tool_calls_and_one_without_reads_as_before():
    """An item whose steps made tool calls shows them after its steps, as the pass keeps
    them (`step_visits.json`); an item without is the text it was, to the byte."""
    plain = _rec("t1", False)
    text = analysts.item_text(_with_tools(plain))
    assert text.startswith(analysts.item_text(plain) + "\n" + analysts.TOOL_CALLS)
    shown = json.loads(text.split(analysts.TOOL_CALLS)[1].split("```")[1])
    assert shown == _with_tools(plain)["step_visits"]
    assert "Tool calls" not in analysts.item_text(plain)
    assert analysts.item_text({**plain, "step_visits": []}) == analysts.item_text(plain)


def test_tool_outputs_close_a_batch_early_and_an_item_too_long_alone_says_what_was_cut():
    """Tool outputs count toward the call's room: a batch closes before the item that
    would not fit whole. An item longer than the room on its own has its tool calls'
    texts cut first, each cut marked with its size; its prompts and replies stay
    whole, the count is recorded, and the findings' text says how much was left out."""
    records = [_with_tools(_rec(f"t{i}", False), "x" * 30000) for i in range(1, 5)]
    ctx = _ctx(records)
    pipeline = analysts.pipeline_text(ctx)
    frame = sum(map(len, analysts._analyst_frame(ctx, "failure", 4, 4, 4, pipeline))) + len(analysts.FAILURE_SYSTEM)
    one = len(analysts.item_text(records[0]))
    room = frame + 2 * one + 200  # two items whole, not three
    plan, left = analysts.batches(records, [], group_size=8, max_batches=0,
                                  fits=analysts.packer(ctx, pipeline, records, [], room=room))
    assert [len(group) for _kind, _index, group in plan] == [2, 2] and not any(left.values())
    prompt, clip = analysts.analyst_batch(ctx, "failure", 1, 2, plan[0][2], pipeline, room=room)
    assert clip == {"items": 0, "chars": 0} and prompt.count("x" * 30000) == 2
    # Alone and still too long: the room of half an item.
    prompt, clip = analysts.analyst_batch(ctx, "failure", 1, 1, records[:1], pipeline,
                                          room=frame + one // 2)
    assert clip["items"] == 1 and clip["chars"] > 10000 and "x" * 30000 not in prompt
    assert "chars omitted]" in prompt and "clipped head and tail to fit" in prompt
    assert "DRAFT-OUT t1" in prompt and "FINAL-OUT t1" in prompt, "its replies are whole"
    # The size stated is what the marks in the prompt add up to, not the prompt's net
    # shrink (a mark and the clipped notice take room themselves).
    marks = [int(n.replace(",", "")) for n in re.findall(r"([\d,]+) chars omitted\]", prompt)]
    assert marks and clip["chars"] == sum(marks)
    assert clip["chars"] > one - len(analysts.fit_item(records[0], frame + one // 2 - frame))
    said = "\n".join(analysts.section_lines({"batches": [{
        "kind": "failure", "index": 1, "items": ["t1"], "clipped": 1, "clipped_chars": clip["chars"]}],
        "group_size": 8, "findings": []}))
    assert f"1 item(s) did not fit an analyst's call whole and were clipped: {clip['chars']:,} characters" in said
    assert "clipped" not in "\n".join(analysts.section_lines({"batches": [{
        "kind": "failure", "index": 1, "items": ["t1"], "clipped": 0}], "group_size": 8, "findings": []}))


def test_a_pass_gives_its_kept_visits_and_what_an_unfinished_step_did_until_it_stopped(tmp_path):
    """`items.step_visits`: the visits the pass kept, then each session that did not
    finish (a step that timed out) with every tool call of its transcript and each
    call's result; a call still running when it stopped has none. A finished session's
    transcript is not read again."""
    from refactory_dsh import items

    kept = [{"step": "inspect", "visit": 1, "status": "delivered",
             "tool_calls": [{"tool": "Bash", "input": "ls", "is_error": False, "output": "a"}]}]
    (tmp_path / items.AGENT_VISITS).write_text(json.dumps(kept))
    workers = tmp_path / ".refactory" / "workers"
    workers.mkdir(parents=True)

    def worker(name: str, node: str, state: str, lines: list[Any]) -> None:
        (workers / f"worker-{name}.json").write_text(json.dumps({"node_id": node, "state": state}))
        (workers / f"worker-{name}.transcript.jsonl").write_text(
            "\n".join(line if isinstance(line, str) else json.dumps(line) for line in lines))

    def use(call: str, tool_input: dict[str, Any]) -> dict[str, Any]:
        return {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": call, "name": "Bash", "input": tool_input}]}}

    worker("a", "inspect", "completed", [use("c0", {"command": "ls"})])
    worker("b", "plan", "timed_out", [
        use("c1", {"command": "view sheet"}), "torn line",
        {"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "c1", "content": [{"type": "text", "text": "ROW 1"}]}]}},
        use("c2", {"command": "run", "timeout": 5})])
    assert items.step_visits(tmp_path) == [*kept, {
        "step": "plan", "status": "timed_out", "unreadable_lines": 1, "tool_calls": [
            {"tool": "Bash", "input": "view sheet", "is_error": False, "output": "ROW 1"},
            {"tool": "Bash", "input": '{"command": "run", "timeout": 5}'}]}]
    assert items._last_tool_calls(workers / "worker-b.transcript.jsonl") == (
        [{"name": "Bash", "args": '{"command": "view sheet"}'},
         {"name": "Bash", "args": '{"command": "run", "timeout": 5}'}],
        "1 transcript line(s) unreadable and left out")
    assert items.step_visits(tmp_path / "none") == []


def test_the_loop_gives_the_analysts_the_tool_calls_of_train_items_only(tmp_path, monkeypatch):
    """With the analysts on, each train item of the edited candidate is read with its
    steps' tool calls, taken from that item's folder in the candidate's own train run.
    No folder of a val or test item is opened, and no tool output of one is in any
    analyst or merge call. Off, no folder is opened at all."""
    from refactory_dsh import items
    from refactory_dsh.items import PASS_MARKER

    def item_of(folder: Path) -> str:
        return str(json.loads((Path(folder) / PASS_MARKER).read_text())["item"])

    opened: list[str] = []

    def visits(folder: Path) -> list[dict[str, Any]]:
        opened.append(item_of(folder))
        return _with_tools({"id": item_of(folder)})["step_visits"]

    monkeypatch.setattr(items, "step_visits", visits)
    client = Client()
    loop = _loop_run(tmp_path, monkeypatch, client)
    held = {item_of(marker.parent.parent) for marker in loop.root.rglob(PASS_MARKER)}
    assert held & set(VAL_IDS), "setup: the run holds val items' folders too"
    assert opened and set(opened) == {f"t{i}" for i in range(1, 9)}
    prompts = client.of(ANALYST_SYSTEMS)
    assert {item for prompt in prompts for item in _items(prompt)} == set(opened)
    for prompt in prompts:
        assert all(f"TOOLOUT {item} " in prompt for item in _items(prompt))
    for prompt in client.of(ANALYST_SYSTEMS + MERGE_SYSTEMS):
        for item in (*VAL_IDS, *TEST_IDS):
            assert f"TOOLOUT {item} " not in prompt and f"view {item}" not in prompt, item
    opened.clear()
    off = Client()
    _loop_run(tmp_path / "off", monkeypatch, off, analysts=False)
    assert opened == [] and not off.of(ANALYST_SYSTEMS)
    assert not any("TOOLOUT" in prompt for _system, prompt in off.calls)


def test_a_batch_the_packer_closed_as_fitting_is_not_clipped():
    """`packer` counts a batch as the request joins it (a line an earlier item showed is
    said once). At a room that holds exactly that, the batch is sent whole, though its
    items' own lengths add up to more."""
    from refactory_dsh.optim.evidence import dedup

    records = [_long(f"f{i}", 20000) for i in range(4)]
    ctx = _ctx(records)
    wholes = [analysts.item_text(r, settled=analysts.shown_settled("PIPE", records)) for r in records]
    joined = len("\n\n".join(dedup(wholes)))
    assert joined < len("\n\n".join(wholes)), "the fixture repeats a line across items"
    frame = sum(map(len, analysts._analyst_frame(ctx, "failure", 1, 1, 4, "PIPE")))
    room = len(analysts.FAILURE_SYSTEM) + frame + joined
    assert analysts.packer(ctx, "PIPE", records, [], room=room)("failure", records)
    prompt, clip = analysts.analyst_batch(ctx, "failure", 1, 1, records, "PIPE", room=room)
    assert clip == {"items": 0, "chars": 0} and "chars omitted" not in prompt
    assert len(analysts.FAILURE_SYSTEM) + len(prompt) == room
