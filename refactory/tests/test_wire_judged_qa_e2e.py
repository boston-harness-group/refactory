"""End-to-end test for ``wire_judged_qa``: a toy graph, the walker runs it.

``wire_judged_qa`` is wired into a small graph with stubbed ops and agent answers. The
walker runs it end to end: the probe rerun, the synthesis and the correction audit, then
the QA judge and the overwatch in parallel (C52), each branch ending in its read gate, and
``gate_judges`` after both, which goes on to ``report`` or back to the caller's
``back_to``.

The visit-order tests use a log file written by every stub, and the model's prompts, so
the assertions see the walker's actual path, not just the final gate verdicts.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from refactory_dsh import nn
from refactory_dsh.nn import Graph, Node


STUBS = "wire_judged_qa_ops"

#: Minimal facts the QA subgraph's agent templates need to render.
_FACTS: dict[str, object] = {
    "judges_verdict": "proceed",
    "qa_read": "proceed",
    "overwatch_read": "proceed",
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
    "review_instructions": "",
    "changed_functions": "",
    "updated_tests": "",
    "pitfalls": "",
    "source": "/tmp/source",
    "base": "abc123",
}

QA_PROMPT, OVERWATCH_PROMPT = "Stub QA judge.", "Stub overwatch."


def _build_toy_graph() -> Graph:
    """A small graph that exercises ``wire_judged_qa`` end to end::

        start → rerun_probes → synthesize_qa → audit_corrections → fork_judges
              → [qa_judge → read_qa_judge] ∥ [overwatch → read_overwatch]
              → join_judges → gate_judges → report → done
                                  ↓ reloop
                              back_to → rerun_probes
    """
    from refactory_dsh.design import wire_judged_qa

    graph = Graph()
    graph.add(Node("start", "op", call=f"{STUBS}:stub_start",
                   writes=("brief.json", "design.md", "reviews/qa-synthesized.md",
                           "reviews/health-check.md", "reviews/code-review.md",
                           "reviews/qa.md", "reviews/verification.md",
                           "check-record.json", "changed-functions.json",
                           "authoring-evidence.json", "intent-audit.json", "changes.diff",
                           "reviews/probe-results.md", "reviews/probe-results.json")))
    graph.add(Node("back_to", "op", call=f"{STUBS}:stub_back_to"))
    graph.add(Node("report", "op", call=f"{STUBS}:stub_report",
                   writes=("design.json",), produces=("designed",)))
    graph.add(Node("done", "op", call=f"{STUBS}:stub_start"))

    # Wire the QA subgraph: this is what we are testing.
    wire_judged_qa(graph, back_to="back_to", report="report")

    stubs = {"rerun_probes": "call", "synthesize_qa": "call", "audit_corrections": "call",
             "read_qa_judge": "evaluator", "read_overwatch": "evaluator",
             "gate_judges": "evaluator"}
    for name, field in stubs.items():
        graph.nodes[name] = replace(graph.nodes[name], **{field: f"{STUBS}:stub_{name}"})
    graph.nodes["qa_judge"] = replace(graph.nodes["qa_judge"], prompt_template=QA_PROMPT, reads=())
    graph.nodes["overwatch"] = replace(graph.nodes["overwatch"], prompt_template=OVERWATCH_PROMPT,
                                       reads=())

    # Connect caller-owned edges
    graph.connect("start", "rerun_probes")
    graph.connect("back_to", "rerun_probes")
    graph.connect("report", "done")
    return graph


def _read_visit_log(run_dir: Path) -> list[str]:
    """Read the visit log the stubs wrote and return the node names in order."""
    log_path = run_dir / ".refactory" / "visit-log.jsonl"
    if not log_path.exists():
        return []
    return [json.loads(line)["node"] for line in log_path.read_text().splitlines() if line.strip()]


class _StubModel:
    """Model that answers agent prompts with canned JSON verdicts."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def complete(self, prompt: str, *, system: str = "", workdir: object = None,
                 cwd: object = None, env: object = None, confine: bool = False) -> str:
        self.prompts.append(prompt)
        if QA_PROMPT in prompt:
            return '{"verdict": "proceed", "must_fix": [], "follow_ups": [], "dismissed": []}'
        if OVERWATCH_PROMPT in prompt:
            if workdir is not None:
                (Path(str(workdir)) / "intent-audit.json").write_text('{"requirements": []}')
            return '{"verdict": "pass", "must_fix": [], "follow_ups": [], "corrections": []}'
        return "ok"

    def asked(self, mark: str) -> int:
        return sum(mark in prompt for prompt in self.prompts)


def _run(tmp_path: Path, graph: Graph | None = None, **facts: str):
    model = _StubModel()
    run_dir = tmp_path / "run"
    result = nn.execute(graph or _build_toy_graph(), run_dir, facts={**_FACTS, **facts},
                        model=model)
    return result, model, _read_visit_log(run_dir)


def test_wire_judged_qa_end_to_end_proceed(tmp_path: Path):
    """The walker runs the audit before both judges, both judges once, both read gates,
    and gate_judges once, to the report."""
    result, model, log = _run(tmp_path)
    assert result.exit_ok, result.error
    assert result.facts.get("designed") is True
    assert result.gate_verdicts.get("gate_judges") == "proceed"
    assert (model.asked(QA_PROMPT), model.asked(OVERWATCH_PROMPT)) == (1, 1)
    assert log == ["rerun_probes", "synthesize_qa", "audit_corrections", *log[3:5],
                   "gate_judges", "report"]
    assert sorted(log[3:5]) == ["read_overwatch", "read_qa_judge"]


def test_wire_judged_qa_reloop_routes_to_back_to(tmp_path: Path):
    """One reloop from gate_judges goes back to back_to; both judges judge the next round."""
    result, model, log = _run(tmp_path, judges_verdict="reloop")
    assert result.exit_ok, result.error
    assert result.facts.get("designed") is True
    gates = [i for i, n in enumerate(log) if n == "gate_judges"]
    backs = [i for i, n in enumerate(log) if n == "back_to"]
    assert len(gates) == 2 and len(backs) == 1 and gates[0] < backs[0] < gates[1], log
    assert (model.asked(QA_PROMPT), model.asked(OVERWATCH_PROMPT)) == (2, 2)


@pytest.mark.parametrize("fact, judge, other", [("qa_read", QA_PROMPT, OVERWATCH_PROMPT),
                                                ("overwatch_read", OVERWATCH_PROMPT, QA_PROMPT)])
def test_a_reread_asks_only_its_own_judge_again(tmp_path: Path, fact, judge, other):
    """A read gate's reread goes back to its judge alone: that judge runs twice, the other
    once, gate_judges once, and nothing reaches the builder."""
    result, model, log = _run(tmp_path, **{fact: "reread"})
    assert result.exit_ok, result.error
    assert (model.asked(judge), model.asked(other)) == (2, 1)
    assert log.count("gate_judges") == 1 and "back_to" not in log
    read = "read_qa_judge" if fact == "qa_read" else "read_overwatch"
    assert log.count(read) == 2


def test_wire_judged_qa_wrong_reloop_target_fails(tmp_path: Path):
    """gate_judges' reloop to a node that does not exist is refused at wiring."""
    from refactory_dsh.design import wire_judged_qa
    from refactory_dsh.nn.graph import GraphError

    graph = Graph()
    graph.add(Node("report", "op", call=f"{STUBS}:stub_report",
                   writes=("design.json",), produces=("designed",)))
    with pytest.raises(GraphError):
        wire_judged_qa(graph, back_to="nonexistent", report="report")


def test_wire_judged_qa_missing_reloop_edge(tmp_path: Path):
    """Without gate_judges' reloop edge, a reloop verdict has nowhere to go."""
    graph = _build_toy_graph()
    graph.edges = [e for e in graph.edges
                   if not (e.source == "gate_judges" and e.condition == "reloop")]
    result, _, _ = _run(tmp_path, graph, judges_verdict="reloop")
    assert not result.exit_ok or result.facts.get("designed") is not True


def test_wire_judged_qa_missing_reread_edge(tmp_path: Path):
    """Without read_qa_judge's reread edge, a reread verdict has nowhere to go."""
    graph = _build_toy_graph()
    graph.edges = [e for e in graph.edges
                   if not (e.source == "read_qa_judge" and e.condition == "reread")]
    result, _, _ = _run(tmp_path, graph, qa_read="reread")
    assert not result.exit_ok or result.facts.get("designed") is not True
