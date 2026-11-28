"""End-to-end test for ``wire_judged_qa``: a toy graph, the walker runs it.

``wire_judged_qa`` is wired into a small graph with stubbed ops and agent
answers.  The walker runs the graph end to end: it passes through ``gate_qa``
proceed and ``gate_overwatch`` proceed to reach ``report``, and a ``reloop``
verdict routes back to the caller's ``back_to`` node.
"""

from __future__ import annotations

from pathlib import Path

from refactory_dsh import nn
from refactory_dsh.nn import Graph, Node


STUBS = "wire_judged_qa_ops"

#: Minimal facts the QA subgraph's agent templates need to render.
_FACTS: dict[str, object] = {
    "qa_verdict": "proceed",
    "overwatch_verdict": "proceed",
    "name": "test_tool",
    "brief": "a tool",
    "artifact": "/tmp/test",
    "change": "one file changed",
    "check": "python tool.py",
    "gate_corrections": "",
    "review_feedback": "",
    "correction_audit": "",
    "qa_judge_reread": "",
    "overwatch_reread": "",
    "finish_items_check": "",
    "qa_coverage_rerun_ids": "",
    "review_instructions": "",
    "changed_functions": "",
    "updated_tests": "",
    "pitfalls": "",
    "source": "/tmp/source",
    "base": "abc123",
}


def _build_toy_graph(*, qa_verdict: str = "proceed", overwatch_verdict: str = "proceed") -> Graph:
    """A small graph that exercises ``wire_judged_qa`` end to end.

    The graph is::

        start → rerun_probes → ... → gate_overwatch → report → done
                                       ↑ reloop        ↓ reloop
                                       back_to ←───────┘

    ``qa_verdict`` and ``overwatch_verdict`` are set as facts so the stub gates
    can read them and route accordingly.
    """
    from refactory_dsh.design import wire_judged_qa

    graph = Graph()
    graph.add(Node("start", "op", call=f"{STUBS}:stub_start",
                   writes=("brief.json", "design.md", "reviews/qa-synthesized.md",
                           "reviews/health-check.md", "reviews/code-review.md",
                           "reviews/qa.md", "reviews/verification.md", "reviews/qa-rerun.md",
                           "check-record.json", "changed-functions.json",
                           "authoring-evidence.json", "intent-audit.json", "changes.diff",
                           "reviews/probe-results.md", "reviews/probe-results.json"),
                   produces=("qa_verdict", "overwatch_verdict")))
    graph.add(Node("back_to", "op", call=f"{STUBS}:stub_start"))
    graph.add(Node("report", "op", call=f"{STUBS}:stub_report",
                   writes=("design.json",), produces=("designed",)))
    graph.add(Node("coverage_rerun", "op", call=f"{STUBS}:stub_start"))
    graph.add(Node("done", "op", call=f"{STUBS}:stub_start"))

    # Wire the QA subgraph — this is what we are testing
    wire_judged_qa(graph, back_to="back_to", report="report",
                   coverage_rerun_target="coverage_rerun")

    # Override the calls so the stubs run instead of the real ops, and
    # simplify the agent prompts so the walker can render them without the
    # full fact set a real design run provides.
    from dataclasses import replace
    graph.nodes["rerun_probes"] = replace(
        graph.nodes["rerun_probes"],
        call=f"{STUBS}:stub_rerun_probes")
    graph.nodes["synthesize_qa"] = replace(
        graph.nodes["synthesize_qa"],
        call=f"{STUBS}:stub_synthesize_qa")
    graph.nodes["gate_qa"] = replace(
        graph.nodes["gate_qa"],
        evaluator=f"{STUBS}:stub_gate_qa")
    graph.nodes["audit_corrections"] = replace(
        graph.nodes["audit_corrections"],
        call=f"{STUBS}:stub_audit_corrections")
    graph.nodes["gate_overwatch"] = replace(
        graph.nodes["gate_overwatch"],
        evaluator=f"{STUBS}:stub_gate_overwatch")
    graph.nodes["qa_judge"] = replace(
        graph.nodes["qa_judge"],
        prompt_template="Stub QA judge. Write qa-judge.json.",
        reads=())
    graph.nodes["overwatch"] = replace(
        graph.nodes["overwatch"],
        prompt_template="Stub overwatch. Write overwatch-verdict.json.",
        reads=())

    # Connect caller-owned edges
    graph.connect("start", "rerun_probes")
    graph.connect("back_to", "rerun_probes")
    graph.connect("coverage_rerun", "synthesize_qa")
    graph.connect("report", "done")

    return graph


class _StubModel:
    """Model that answers agent prompts with canned JSON verdicts."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def complete(self, prompt: str, *, system: str = "", workdir: object = None,
                 cwd: object = None, env: object = None, confine: bool = False) -> str:
        self.prompts.append(prompt)
        # qa_judge writes qa-judge.json; overwatch writes overwatch-verdict.json
        if "You are the QA judge" in prompt or "qa-judge.json" in prompt:
            return '{"verdict": "proceed", "must_fix": [], "follow_ups": [], "dismissed": []}'
        if "You are the overwatch" in prompt or "overwatch-verdict.json" in prompt:
            return '{"verdict": "pass", "must_fix": [], "follow_ups": [], "corrections": []}'
        return "ok"


def test_wire_judged_qa_end_to_end_proceed(tmp_path: Path):
    """The walker runs through gate_qa proceed and gate_overwatch proceed to report."""
    graph = _build_toy_graph()
    model = _StubModel()
    result = nn.execute(graph, tmp_path / "run",
                        facts=_FACTS, model=model)
    assert result.exit_ok, result.error
    assert result.facts.get("designed") is True
    # Verify gate verdicts confirm the graph passed through the QA subgraph
    assert result.gate_verdicts.get("gate_qa") == "proceed"
    assert result.gate_verdicts.get("gate_overwatch") == "proceed"


def test_wire_judged_qa_reloop_routes_to_back_to(tmp_path: Path):
    """A reloop verdict from gate_qa routes back to back_to, then proceeds on retry."""
    graph = _build_toy_graph()
    model = _StubModel()
    facts = {**_FACTS, "qa_verdict": "reloop"}
    result = nn.execute(graph, tmp_path / "run",
                        facts=facts, model=model)
    assert result.exit_ok, result.error
    assert result.facts.get("designed") is True
    # The graph routed through gate_qa (first reloop, then proceed) and gate_overwatch
    assert result.gate_verdicts.get("gate_qa") == "proceed"
    assert result.gate_verdicts.get("gate_overwatch") == "proceed"
    # The reloop went to back_to and came back through, reaching report
    assert result.iterations > 7, "reloop adds iterations"
