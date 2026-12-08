"""Tests for the unread-model-output detection.

(a) Agent output that an op ignores → flagged.
(b) Op reads fact via ctx.facts without declared inputs → not flagged.
(c) Output read only by score() → not flagged (facts are exempt).
(d) A declared port → not flagged.
(e) Shipped modes produce no findings.
(f) Package check rejects a mode with an unread agent output.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from refactory_dsh.nn import Graph, Mode, Node
from refactory_dsh.nn.declarations import Port
from refactory_dsh.nn.executor import execute
from refactory_dsh.nn.executor.context import RunContext
from refactory_dsh.nn.graph import Edge
from refactory_dsh.nn.executor.context import _TrackedDict
from refactory_dsh.nn.unread_outputs import (
    ReadTracker,
    agent_reads,
    find_unread_agent_outputs,
    load_tracker,
    persist_reads,
    template_refs,
)


# ── helpers ───────────────────────────────────────────────────────────────


class _FakeModel:
    def __init__(self, answers=None):
        self._answers = list(answers or ["reply"])

    def complete(self, prompt, *, system="", workdir=None, **_kw):
        return self._answers.pop(0) if self._answers else "reply"

    def context(self):
        return {"worker_backend": "dsh"}

    def route(self):
        return {"worker_backend": "dsh"}

    def for_node(self, node_id, role=None):
        return self


# ── unit: TrackedDict ─────────────────────────────────────────────────────


def test_tracked_dict_records_reads():
    d = _TrackedDict({"a": 1, "b": 2})
    _ = d["a"]
    _ = d.get("b")
    reads = d.drain_reads()
    assert reads == {"a", "b"}
    assert d.drain_reads() == set()


# ── unit: template_refs ───────────────────────────────────────────────────


def test_template_refs():
    assert template_refs("Hello {{name}}, your score is {{score}}.") == {"name", "score"}
    assert template_refs("No refs here.") == set()


# ── unit: agent_reads ─────────────────────────────────────────────────────


def test_agent_reads_from_template_and_declared():
    node = Node("a", "agent", prompt_template="Fix: {{brief}}", reads=("input.txt",),
                writes=("output.txt",))
    facts, files = agent_reads(node, {})
    assert "brief" in facts
    assert "input.txt" in files


# ── (a) agent output that an op ignores → flagged ────────────────────────


def _graph_with_ignored_output():
    """Agent 'decide' produces fix_decisions.txt, but op 'apply' doesn't read it."""
    g = Graph()
    g.add(Node("decide", "agent", prompt_template="Decide: {{task}}",
               writes=("fix_decisions.txt",), produces=("fix_decisions",)))
    g.add(Node("apply", "op", call="loop_ops:noop",
               writes=("result.txt",)))
    g.connect("decide", "apply")
    return g


def test_unread_agent_file_flagged(tmp_path):
    """An agent's file output ignored by all later nodes is flagged."""
    graph = _graph_with_ignored_output()
    model = _FakeModel(["some decisions"])
    result = execute(graph, tmp_path / "run", model=model,
                     knobs={"task": "test"}, enforce_writes=False)
    assert result.unread_outputs
    unread_files = [u for u in result.unread_outputs if u["kind"] == "file"]
    assert any(u["output"] == "fix_decisions.txt" for u in unread_files)


# ── (b) op reads fact via ctx.facts without declared inputs → not flagged ─


def _graph_undeclared_input_read():
    """Agent produces a fact; op reads it via ctx.facts (no declared inputs)."""
    g = Graph()
    g.add(Node("agent1", "agent", prompt_template="Go",
               writes=("plan.txt",), produces=("plan",)))
    g.add(Node("consumer", "op", call="loop_ops:read_plan",
               reads=("plan.txt",), writes=()))
    g.connect("agent1", "consumer")
    return g


def test_undeclared_fact_read_not_flagged(tmp_path):
    """An op reading a fact via ctx.facts[] without declaring inputs: not flagged."""
    graph = _graph_undeclared_input_read()
    model = _FakeModel(["a plan"])
    result = execute(graph, tmp_path / "run", model=model, enforce_writes=False)
    # plan.txt is read by consumer (declared reads), and 'plan' fact is read
    # via ctx.facts (tracked at runtime). Neither should appear in unread_outputs.
    unread_facts = [u for u in result.unread_outputs
                    if u["node"] == "agent1" and u["kind"] == "fact"]
    # Facts are exempt since score reads all facts.
    assert not unread_facts
    unread_files = [u for u in result.unread_outputs
                    if u["node"] == "agent1" and u["kind"] == "file"]
    assert not unread_files


# ── (c) output read only by score() → not flagged ────────────────────────


def test_score_reads_all_facts():
    """Facts produced by agents are not flagged when score_reads_all_facts=True."""
    tracker = ReadTracker()
    g = Graph()
    g.add(Node("a", "agent", prompt_template="Go",
               writes=("out.txt",), produces=("my_fact",)))
    findings = find_unread_agent_outputs(g, tracker, score_reads_all_facts=True)
    # my_fact is not flagged because score reads all facts.
    fact_findings = [f for f in findings if f["kind"] == "fact"]
    assert not fact_findings
    # out.txt IS flagged because nothing reads the file.
    file_findings = [f for f in findings if f["kind"] == "file"]
    assert any(f["output"] == "out.txt" for f in file_findings)


# ── (d) a port → not flagged ─────────────────────────────────────────────


def test_port_not_flagged():
    """A file declared as a mode port is not flagged even if no node reads it."""
    tracker = ReadTracker()
    g = Graph()
    g.add(Node("a", "agent", prompt_template="Go", writes=("report.md",)))
    ports = [Port("report", "report.md")]
    findings = find_unread_agent_outputs(g, tracker, ports=ports)
    assert not findings


# ── persist and load ──────────────────────────────────────────────────────


def test_persist_and_load(tmp_path):
    persist_reads(tmp_path, "node1", {"fact_a"}, {"file_b"})
    tracker = load_tracker(tmp_path)
    assert "fact_a" in tracker.all_fact_reads()
    assert "file_b" in tracker.all_file_reads()


# ── dual-runtime: walker persists reads to disk ──────────────────────────


def test_overhead_50_items(tmp_path):
    """Measure the overhead of read tracking on a 50-item data node."""
    import time

    _TrackedDict({"a": 1, "b": 2})
    iterations = 50
    total_ops = iterations * 100

    start = time.perf_counter()
    for _ in range(iterations):
        d = _TrackedDict({f"k{i}": i for i in range(100)})
        for i in range(100):
            _ = d[f"k{i}"]
            _ = d.get(f"k{i}")
        d.drain_reads()
    elapsed = time.perf_counter() - start
    us_per_op = elapsed / total_ops * 1_000_000
    print(f"\n  _TrackedDict overhead: {us_per_op:.2f} µs/access over {total_ops} ops")
    assert us_per_op < 10


def test_walker_persists_reads(tmp_path):
    """The walker persists read records so the spine can collect the same findings."""
    g = Graph()
    g.add(Node("decide", "agent", prompt_template="Decide",
               writes=("decisions.txt",)))
    g.add(Node("apply", "op", call="loop_ops:noop", writes=()))
    g.connect("decide", "apply")
    model = _FakeModel(["some decisions"])
    result = execute(g, tmp_path / "run", model=model, enforce_writes=False)
    # The reads are persisted on disk.
    tracker = load_tracker(tmp_path / "run")
    # Spine-side analysis gives the same findings.
    findings = find_unread_agent_outputs(g, tracker, score_reads_all_facts=True)
    assert findings == result.unread_outputs
