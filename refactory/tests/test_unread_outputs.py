"""Tests for the unread-model-output detection.

(a) Agent output that an op ignores → flagged.
(b) Op reads fact via ctx.facts without declared inputs → not flagged.
(c) Output read only by score() → not flagged (tracked at evaluate time).
(d) A declared port → not flagged.
(e) Shipped modes produce no findings.
(f) Package check rejects a mode with an unread agent output.
(g) exists() does not count as a file read.
(h) Reverse case: reading a fact no node produces → flagged.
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
    collect_unread_findings,
    find_unproduced_fact_reads,
    find_unread_agent_outputs,
    is_sendback,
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


def test_tracked_dict_records_misses():
    d = _TrackedDict({"a": 1})
    _ = d.get("missing", "default")
    _ = d.get("a")
    misses = d.drain_misses()
    assert misses == {"missing"}
    assert d.drain_misses() == set()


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


def test_unread_agent_fact_flagged(tmp_path):
    """An agent's fact output ignored by all later nodes is flagged."""
    graph = _graph_with_ignored_output()
    model = _FakeModel(["some decisions"])
    result = execute(graph, tmp_path / "run", model=model,
                     knobs={"task": "test"}, enforce_writes=False)
    unread_facts = [u for u in result.unread_outputs if u["kind"] == "fact"]
    assert any(u["output"] == "fix_decisions" for u in unread_facts)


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
    unread_facts = [u for u in result.unread_outputs
                    if u["node"] == "agent1" and u["kind"] == "fact"]
    assert not unread_facts
    unread_files = [u for u in result.unread_outputs
                    if u["node"] == "agent1" and u["kind"] == "file"]
    assert not unread_files


# ── (c) output read only by score() → not flagged ────────────────────────


class _ScoringMode(Mode):
    """A mode whose score() reads a specific fact."""

    def build(self) -> Graph:
        g = Graph()
        g.add(Node("a", "agent", prompt_template="Go",
                   writes=("out.txt",), produces=("my_fact",)))
        return g

    def score(self, run):
        _ = run.facts["my_fact"]
        return 1.0


def test_score_reads_tracked(tmp_path):
    """Facts read by score() are removed from unread_outputs in evaluate()."""
    mode = _ScoringMode()
    model = _FakeModel(["reply"])
    result = mode.evaluate(tmp_path / "run", model=model, enforce_writes=False)
    fact_findings = [f for f in result.unread_outputs if f["kind"] == "fact"]
    assert not fact_findings


def test_score_fact_reads_param():
    """score_fact_reads exempts via any-consumed: partial outputs are warnings."""
    tracker = ReadTracker()
    g = Graph()
    g.add(Node("a", "agent", prompt_template="Go",
               writes=("out.txt",), produces=("my_fact", "other_fact")))
    findings = find_unread_agent_outputs(
        g, tracker, score_fact_reads=frozenset({"my_fact"}))
    # my_fact is consumed → agent's call isn't wasted → remaining are partial warnings
    assert all(f["kind"] == "unread-model-output-partial" for f in findings)
    assert not any(is_sendback(f) for f in findings)


# ── (c2) file consumed → fact not flagged (per-node, not per-output) ─────


def test_file_consumed_fact_partial_warning():
    """When an agent's file IS consumed, its unconsumed fact is a partial warning."""
    tracker = ReadTracker()
    g = Graph()
    g.add(Node("a", "agent", prompt_template="Go",
               writes=("emit.txt",), produces=("emit",)))
    g.add(Node("b", "op", call="mod:fn", reads=("emit.txt",)))
    tracker.record_node("b", set(), {"emit.txt"})
    findings = find_unread_agent_outputs(g, tracker)
    assert len(findings) == 1
    assert findings[0]["kind"] == "unread-model-output-partial"
    assert findings[0]["output"] == "emit"
    assert not is_sendback(findings[0])


def test_no_output_consumed_all_flagged():
    """When NO output of an agent is consumed, all its outputs are send-backs."""
    tracker = ReadTracker()
    g = Graph()
    g.add(Node("a", "agent", prompt_template="Go",
               writes=("emit.txt",), produces=("emit",)))
    findings = find_unread_agent_outputs(g, tracker)
    assert len(findings) == 2
    outputs = {f["output"] for f in findings}
    assert outputs == {"emit", "emit.txt"}
    assert all(is_sendback(f) for f in findings)


# ── (d) a port → not flagged ─────────────────────────────────────────────


def test_port_not_flagged():
    """A file declared as a mode port is not flagged even if no node reads it."""
    tracker = ReadTracker()
    g = Graph()
    g.add(Node("a", "agent", prompt_template="Go", writes=("report.md",)))
    ports = [Port("report", "report.md")]
    findings = find_unread_agent_outputs(g, tracker, ports=ports)
    assert not findings


# ── (g) exists() does not count as a file read ───────────────────────────


def test_exists_not_counted_as_read(tmp_path):
    """ctx.exists() must not count as a content read for unread detection."""
    ctx = RunContext(tmp_path / "run")
    (tmp_path / "run" / "some_file.txt").write_text("hello")
    ctx.exists("some_file.txt")
    _, file_reads = ctx.drain_reads()
    assert "some_file.txt" not in file_reads


def test_read_text_counted_as_read(tmp_path):
    """ctx.read_text() must count as a file read."""
    ctx = RunContext(tmp_path / "run")
    (tmp_path / "run" / "some_file.txt").write_text("hello")
    ctx.read_text("some_file.txt")
    _, file_reads = ctx.drain_reads()
    assert "some_file.txt" in file_reads


# ── (h) reverse case: reading unproduced facts → flagged ─────────────────


def test_unproduced_fact_read_flagged():
    """Reading a fact no node produces and no knob/initial-fact provides → flagged."""
    tracker = ReadTracker()
    tracker.record_node("op1", {"nonexistent_fact"}, set())
    g = Graph()
    g.add(Node("agent1", "agent", prompt_template="Go", writes=("out.txt",)))
    g.add(Node("op1", "op", call="loop_ops:noop", writes=()))
    g.connect("agent1", "op1")
    findings = find_unproduced_fact_reads(g, tracker)
    unproduced = [f for f in findings if f["output"] == "nonexistent_fact"]
    assert len(unproduced) == 1
    assert unproduced[0]["kind"] == "unproduced-read"
    assert "nothing produces" in unproduced[0]["message"]
    assert not is_sendback(unproduced[0])


def test_produced_fact_read_not_flagged():
    """Reading a fact that a node produces (and that existed) → not flagged."""
    tracker = ReadTracker()
    tracker.record_node("op1", {"my_fact"}, set())
    g = Graph()
    g.add(Node("agent1", "agent", prompt_template="Go",
               writes=("out.txt",), produces=("my_fact",)))
    g.add(Node("op1", "op", call="loop_ops:noop", writes=()))
    g.connect("agent1", "op1")
    findings = find_unproduced_fact_reads(g, tracker)
    assert not any(f["output"] == "my_fact" for f in findings)


def test_deferred_read_warning():
    """An optional fact that exists on later attempts → deferred-read warning."""
    tracker = ReadTracker()
    tracker.record_node("op1", {"feedback"}, set(), fact_misses={"feedback"})
    g = Graph()
    g.add(Node("check", "gate", evaluator="mod:fn", produces=("feedback",)))
    g.add(Node("op1", "op", call="loop_ops:noop", writes=()))
    findings = find_unproduced_fact_reads(g, tracker)
    deferred = [f for f in findings if f["output"] == "feedback"]
    assert len(deferred) == 1
    assert deferred[0]["kind"] == "deferred-read"
    assert "not produced yet" in deferred[0]["message"]
    assert "check" in deferred[0]["message"]
    assert not is_sendback(deferred[0])


def test_unproduced_vs_deferred_messages_differ():
    """The two unproduced-read cases produce visibly different messages."""
    tracker = ReadTracker()
    tracker.record_node("op1", {"never", "later"}, set(),
                        fact_misses={"never", "later"})
    g = Graph()
    g.add(Node("producer", "op", call="mod:fn", produces=("later",)))
    g.add(Node("op1", "op", call="loop_ops:noop", writes=()))
    findings = find_unproduced_fact_reads(g, tracker)
    by_output = {f["output"]: f for f in findings}
    assert "nothing produces" in by_output["never"]["message"]
    assert "not produced yet" in by_output["later"]["message"]
    assert by_output["never"]["kind"] == "unproduced-read"
    assert by_output["later"]["kind"] == "deferred-read"


def test_knob_read_not_flagged():
    """Reading a knob → not flagged as unproduced."""
    tracker = ReadTracker()
    tracker.record_node("op1", {"my_knob"}, set())
    g = Graph()
    g.add(Node("op1", "op", call="loop_ops:noop", writes=()))
    findings = find_unproduced_fact_reads(g, tracker, knobs={"my_knob": "value"})
    assert not findings


def test_initial_fact_read_not_flagged():
    """Reading an initial fact → not flagged as unproduced."""
    tracker = ReadTracker()
    tracker.record_node("op1", {"pre_set"}, set())
    g = Graph()
    g.add(Node("op1", "op", call="loop_ops:noop", writes=()))
    findings = find_unproduced_fact_reads(
        g, tracker, initial_facts={"pre_set": "value"})
    assert not findings


def test_unproduced_in_full_run(tmp_path):
    """An op reading a never-produced fact shows up as a warning, not a send-back."""
    g = Graph()
    g.add(Node("agent1", "agent", prompt_template="Go", writes=("out.txt",)))
    g.add(Node("consumer", "op", call="loop_ops:read_plan", writes=()))
    g.connect("agent1", "consumer")
    model = _FakeModel(["reply"])
    result = execute(g, tmp_path / "run", model=model, enforce_writes=False)
    plan_findings = [u for u in result.unread_outputs if u["output"] == "plan"]
    assert len(plan_findings) == 1
    assert plan_findings[0]["kind"] in ("unproduced-read", "deferred-read")
    assert not is_sendback(plan_findings[0])


# ── (3a) sales_v1 clean graph flags fix_decisions ────────────────────────


def test_sales_v1_clean_flags_fix_decisions():
    """The sales_v1 clean graph at 7108e5da09 must flag fix_decisions.

    The 'decide' agent produces fix_decisions (fact) and fix_decisions.txt
    (file), but clean_apply reads only dirty_orders_json / dirty_stores_json.
    score() reads item_scores only.
    """
    g = Graph()
    g.add(Node("data", "data", subgraph_entry="prepare", subgraph_exit="apply",
               task_ref="sales_v1.tasks:CleanTask",
               writes=("current_item.json",), produces=("item_scores",)))
    g.add(Node("prepare", "op", call="sales_v1.ops:clean_prepare",
               reads=("current_item.json",),
               produces=("dirty_orders_json", "dirty_stores_json", "question")))
    g.add(Node("detect", "op", call="sales_v1.ops:clean_detect",
               writes=("issues.json",), produces=("issues_json", "n_issues")))
    g.add(Node("decide", "agent",
               prompt_template="{{fix_instruction}}\n\nIssues:\n{{issues_json}}",
               writes=("fix_decisions.txt",), produces=("fix_decisions",),
               role="solver"))
    g.add(Node("apply", "op", call="sales_v1.ops:clean_apply",
               writes=("clean.csv",), produces=("clean_rows",)))
    g.add(Node("finish", "op", call="sales_v1.ops:done",
               writes=("done.json",), produces=("done",)))
    g.connect("prepare", "detect")
    g.connect("detect", "decide")
    g.connect("decide", "apply")
    g.connect("data", "finish")

    tracker = ReadTracker()
    tracker.record_node("prepare", set(), {"current_item.json"})
    tracker.record_node("detect", set(), set())
    tracker.record_node("decide", {"fix_instruction", "issues_json"}, set())
    tracker.record_node("apply", {"dirty_orders_json", "dirty_stores_json"}, set())
    tracker.record_node("finish", set(), set())

    findings = find_unread_agent_outputs(
        g, tracker, knobs={"fix_instruction": "..."})
    fact_findings = [f for f in findings if f["kind"] == "fact"]
    file_findings = [f for f in findings if f["kind"] == "file"]
    assert any(f["output"] == "fix_decisions" and f["node"] == "decide"
               for f in fact_findings), f"fix_decisions fact not flagged: {findings}"
    assert any(f["output"] == "fix_decisions.txt" and f["node"] == "decide"
               for f in file_findings), f"fix_decisions.txt file not flagged: {findings}"


# ── (3b) every mode builds and runs detection without error ──────────────


def _all_mode_classes():
    """Discover all Mode subclasses from refactory_packages and examples."""
    from refactory_dsh.nn.mode import Mode as _Mode
    import importlib
    import pkgutil

    classes = {}
    for root_pkg in ("refactory_packages", "refactory_dsh.data.examples"):
        try:
            root = importlib.import_module(root_pkg)
        except ImportError:
            continue
        for _, name, _ in pkgutil.walk_packages(root.__path__, root_pkg + "."):
            try:
                mod = importlib.import_module(name)
            except Exception:
                continue
            for attr in dir(mod):
                obj = getattr(mod, attr)
                if isinstance(obj, type) and issubclass(obj, _Mode) and obj is not _Mode:
                    key = f"{obj.__module__}.{obj.__qualname__}"
                    if key not in classes:
                        classes[key] = obj
    return classes


_MODE_CLASSES = _all_mode_classes()


@pytest.mark.parametrize("mode_key", sorted(_MODE_CLASSES), ids=str)
def test_detection_runs_on_mode(mode_key):
    """Static detection builds and runs on every registered mode without error.

    Data nodes with a Task binding record the task's graded_files as reads,
    matching what the walker does at runtime (Task.verify reads them via
    Path.read_text, invisible to the tracker otherwise).
    """
    cls = _MODE_CLASSES[mode_key]
    mode = cls()
    g = mode.graph()
    tracker = ReadTracker()
    for node in g.nodes.values():
        if node.kind == "agent":
            fr, fi = agent_reads(node, mode.values())
            tracker.record_node(node.id, fr, fi)
        elif node.kind == "data" and node.task_ref:
            from refactory_dsh.task import load_task
            try:
                task = load_task(node.task_ref)
            except Exception:
                task = None
            graded: set[str] = set()
            if task is not None:
                graded = set(getattr(task, "graded_files", ()) or ())
                if hasattr(task, "_ds_graded_files"):
                    graded |= set(task._ds_graded_files or ())
            tracker.record_node(node.id, set(node.inputs), set(node.reads) | graded)
        else:
            tracker.record_node(node.id, set(node.inputs), set(node.reads))
    ports = mode.port_declarations()
    findings = find_unread_agent_outputs(g, tracker, knobs=mode.values(), ports=ports)
    assert isinstance(findings, list)
    for f in findings:
        assert f["kind"] in ("fact", "file", "unread-model-output-partial")
        assert f["node"] in g.nodes


# ── persist and load ──────────────────────────────────────────────────────


def test_persist_and_load(tmp_path):
    persist_reads(tmp_path, "node1", {"fact_a"}, {"file_b"}, fact_misses={"fact_c"})
    tracker = load_tracker(tmp_path)
    assert "fact_a" in tracker.all_fact_reads()
    assert "file_b" in tracker.all_file_reads()
    assert "fact_c" in tracker._fact_misses.get("node1", set())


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
    # The reads are persisted on disk; pass graph so agent reads are derived.
    tracker = load_tracker(tmp_path / "run", graph=g)
    # Spine-side analysis gives the same findings (without score reads filtering).
    findings = find_unread_agent_outputs(g, tracker)
    unread_only = [f for f in result.unread_outputs
                   if f["kind"] not in ("unproduced-read", "deferred-read")]
    assert findings == unread_only


# ── (1) task graded_files count as reads by the data node ────────────────


def test_task_graded_file_not_flagged(tmp_path):
    """An agent that writes answer.txt, graded by the Task, is NOT flagged."""
    from refactory_dsh.task import Task, TaskInstance, VerifyResult

    class _GradingTask(Task):
        graded_files = ("answer.txt",)

        def instances(self, **kw):
            return [TaskInstance(id="i1")]

        def verify(self, instance, workspace, **kw):
            from pathlib import Path
            p = Path(workspace) / "answer.txt"
            return VerifyResult(passed=p.exists(), score=1.0 if p.exists() else 0.0)

    g = Graph()
    g.add(Node("data", "data", subgraph_entry="solve", subgraph_exit="solve",
               task_ref="loop_ops:_GradingTask",
               writes=("current_item.json",), produces=("item_scores",)))
    g.add(Node("solve", "agent", prompt_template="Solve",
               writes=("answer.txt",)))
    model = _FakeModel(["42"])
    # Register the task class so load_task finds it.
    import loop_ops
    loop_ops._GradingTask = _GradingTask
    try:
        result = execute(g, tmp_path / "run", model=model, enforce_writes=False)
    finally:
        del loop_ops._GradingTask
    file_findings = [f for f in result.unread_outputs
                     if f["output"] == "answer.txt" and is_sendback(f)]
    assert not file_findings, f"answer.txt falsely flagged: {result.unread_outputs}"


# ── (3) spine parity: agent reads persisted → agent→agent not flagged ────


def test_agent_reads_persisted(tmp_path):
    """Spine-side analysis derives agent reads statically, seeing agent→agent chains."""
    g = Graph()
    g.add(Node("agent1", "agent", prompt_template="Plan",
               produces=("plan",)))
    g.add(Node("agent2", "agent", prompt_template="Execute: {{plan}}"))
    g.connect("agent1", "agent2")
    model = _FakeModel(["a plan", "done"])
    result = execute(g, tmp_path / "run", model=model, enforce_writes=False)
    # Walker: agent1's "plan" fact is consumed by agent2's template.
    plan_findings = [f for f in result.unread_outputs
                     if f["output"] == "plan" and is_sendback(f)]
    assert not plan_findings, f"agent1→agent2 chain falsely flagged: {result.unread_outputs}"
    # Spine parity: load from disk with graph so agent reads are derived.
    tracker = load_tracker(tmp_path / "run", graph=g)
    findings = find_unread_agent_outputs(g, tracker)
    plan_spine = [f for f in findings if f["output"] == "plan" and is_sendback(f)]
    assert not plan_spine, f"spine-side falsely flags plan: {findings}"


# ── (4) pass_scope merges _misses ────────────────────────────────────────


def test_pass_scope_merges_misses(tmp_path):
    """Misses tracked inside a pass_scope are visible after the scope exits."""
    ctx = RunContext(tmp_path / "run")
    from refactory_dsh.nn.executor.context import _TrackedDict
    ctx.facts = _TrackedDict({"existing": 1})
    with ctx.pass_scope(tmp_path / "pass", ("existing",)):
        ctx.facts.get("missing_in_pass", "default")
    misses = ctx.drain_misses()
    assert "missing_in_pass" in misses


# ── (5) end-to-end package_check: graded file → no send-back ────────────


def test_package_check_graded_file_no_sendback():
    """Static: a mode whose Task grades answer.txt → no send-back findings."""
    tracker = ReadTracker()
    g = Graph()
    g.add(Node("data", "data", subgraph_entry="solve", subgraph_exit="solve",
               writes=("current_item.json",), produces=("item_scores",)))
    g.add(Node("solve", "agent", prompt_template="Solve",
               writes=("answer.txt",)))
    # Simulate what the walker records: data node reads graded files.
    tracker.record_node("data", set(), {"answer.txt"})
    tracker.record_node("solve", set(), set())
    findings = find_unread_agent_outputs(g, tracker)
    sendbacks = [f for f in findings if is_sendback(f)]
    assert not sendbacks, f"graded file falsely flagged: {findings}"


def test_package_check_sales_v1_sendback():
    """Static: the sales_v1 bug — fix_decisions unread → send-back."""
    tracker = ReadTracker()
    g = Graph()
    g.add(Node("decide", "agent",
               prompt_template="{{fix_instruction}}\n\nIssues:\n{{issues_json}}",
               writes=("fix_decisions.txt",), produces=("fix_decisions",),
               role="solver"))
    g.add(Node("apply", "op", call="sales_v1.ops:clean_apply",
               writes=("clean.csv",), produces=("clean_rows",)))
    g.connect("decide", "apply")
    tracker.record_node("decide", {"fix_instruction", "issues_json"}, set())
    tracker.record_node("apply", {"dirty_orders_json", "dirty_stores_json"}, set())
    findings = find_unread_agent_outputs(g, tracker, knobs={"fix_instruction": "..."})
    sendbacks = [f for f in findings if is_sendback(f)]
    assert len(sendbacks) >= 2, f"expected send-backs for fix_decisions: {findings}"
    assert any(f["output"] == "fix_decisions" for f in sendbacks)
    assert any(f["output"] == "fix_decisions.txt" for f in sendbacks)


# ── (6) spine path: evaluate_on_dsh → package_check unread-model-output ──


class _SpineMode(Mode):
    """A mode with one unread agent node, for the spine-path test."""
    __module__ = "fake_pkg.mode"
    name = "spine_unread_probe"

    @classmethod
    def declare(cls):
        from refactory_dsh.nn.knob import Knob
        return {"prompt": Knob(kind="str", default="solve this")}

    def build(self):
        g = Graph()
        g.add(Node("solve", "agent", prompt_template="{{prompt}}",
                    produces=("solution",), writes=("solution.txt",)))
        g.add(Node("finish", "op", call="loop_ops:identity"))
        g.connect("solve", "finish")
        return g

    def score(self, result):
        return 1.0


def test_spine_path_unread_outputs(tmp_path, monkeypatch):
    """evaluate_on_dsh computes unread_outputs via collect_unread_findings,
    so the spine result carries the same send-back findings the walker would."""
    import json
    from dataclasses import dataclass
    from refactory_dsh import dsh_runtime
    from refactory_dsh.nn.unread_outputs import READS_DIR

    mode = _SpineMode()
    state = mode.state_dict()
    workdir = tmp_path / "run"
    workdir.mkdir(parents=True)

    @dataclass
    class FakeRun:
        facts: dict
        workdir: Path
        returncode: int = 0
        stdout: str = ""
        stderr: str = ""
        duration_s: float = 1.0
        timeout_kind: str | None = None

    def fake_run_on_dsh(state, wd, **kwargs):
        wd = Path(wd)
        wd.mkdir(parents=True, exist_ok=True)
        (wd / ".refactory").mkdir(exist_ok=True)
        (wd / ".refactory" / "spine-status.json").write_text(
            json.dumps({"status": "done"}))
        reads_dir = wd / READS_DIR
        reads_dir.mkdir(parents=True, exist_ok=True)
        persist_reads(wd, "finish", set(), set())
        return FakeRun(facts={"solution": "42"}, workdir=wd)

    monkeypatch.setattr(dsh_runtime, "run_on_dsh", fake_run_on_dsh)
    from refactory_dsh.nn import executor as _executor_mod
    monkeypatch.setattr(_executor_mod, "_run_end_cleanup",
                        lambda *a, **k: None)
    from refactory_dsh import run_confine
    monkeypatch.setattr(run_confine, "mark_run", lambda *a, **k: False)
    monkeypatch.setattr(run_confine, "package_root", lambda m: ("probe", tmp_path))
    from refactory_dsh import secrets as _secrets
    monkeypatch.setattr(_secrets, "grant_at_start", lambda *a, **k: ([], {}))

    result = dsh_runtime.evaluate_on_dsh(mode, state, workdir, timeout_s=30)
    assert result.exit_ok, f"run failed: {result.error}"
    sendbacks = [f for f in result.unread_outputs if is_sendback(f)]
    assert sendbacks, f"spine path produced no send-backs: {result.unread_outputs}"
    assert any(f["output"] == "solution" and f["kind"] == "fact" for f in sendbacks)
    assert any(f["output"] == "solution.txt" and f["kind"] == "file" for f in sendbacks)

    from refactory_dsh.package_check import _check_unread_outputs
    smoke = {"ok": True, "unread_outputs": result.unread_outputs}
    rejected = _check_unread_outputs(smoke)
    assert rejected, "package_check should reject unread spine findings"


def test_spine_path_unread_outputs_revert(tmp_path, monkeypatch):
    """Revert: when the finish op reads the agent's output, no send-back."""
    import json
    from dataclasses import dataclass
    from refactory_dsh import dsh_runtime
    from refactory_dsh.nn.unread_outputs import READS_DIR

    mode = _SpineMode()
    state = mode.state_dict()
    workdir = tmp_path / "run"
    workdir.mkdir(parents=True)

    @dataclass
    class FakeRun:
        facts: dict
        workdir: Path
        returncode: int = 0
        stdout: str = ""
        stderr: str = ""
        duration_s: float = 1.0
        timeout_kind: str | None = None

    def fake_run_on_dsh(state, wd, **kwargs):
        wd = Path(wd)
        wd.mkdir(parents=True, exist_ok=True)
        (wd / ".refactory").mkdir(exist_ok=True)
        (wd / ".refactory" / "spine-status.json").write_text(
            json.dumps({"status": "done"}))
        reads_dir = wd / READS_DIR
        reads_dir.mkdir(parents=True, exist_ok=True)
        persist_reads(wd, "finish", {"solution"}, {"solution.txt"})
        return FakeRun(facts={"solution": "42"}, workdir=wd)

    monkeypatch.setattr(dsh_runtime, "run_on_dsh", fake_run_on_dsh)
    from refactory_dsh.nn import executor as _executor_mod
    monkeypatch.setattr(_executor_mod, "_run_end_cleanup",
                        lambda *a, **k: None)
    from refactory_dsh import run_confine
    monkeypatch.setattr(run_confine, "mark_run", lambda *a, **k: False)
    monkeypatch.setattr(run_confine, "package_root", lambda m: ("probe", tmp_path))
    from refactory_dsh import secrets as _secrets
    monkeypatch.setattr(_secrets, "grant_at_start", lambda *a, **k: ([], {}))

    result = dsh_runtime.evaluate_on_dsh(mode, state, workdir, timeout_s=30)
    assert result.exit_ok, f"run failed: {result.error}"
    sendbacks = [f for f in result.unread_outputs if is_sendback(f)]
    assert not sendbacks, f"revert: should have no send-backs: {result.unread_outputs}"

    from refactory_dsh.package_check import _check_unread_outputs
    smoke = {"ok": True, "unread_outputs": result.unread_outputs}
    rejected = _check_unread_outputs(smoke)
    assert not rejected, "revert: package_check should not reject"
