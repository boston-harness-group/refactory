"""R1 tests: the independent verification step exists and is wired correctly."""

from __future__ import annotations

from refactory_dsh.fix_tier import FIX_MARK

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from refactory_dsh import nn
from refactory_dsh.design import DesignMode
from refactory_dsh.fast import DesignFastMode
from refactory_dsh.verification import VERIFICATION_METHODS, VERIFIER_PROMPT


# ── graph structure tests ─────────────────────────────────────────────────


#: A design run plans its delivery by asking gh for its login, so it asks the fake (dm-271).
pytestmark = pytest.mark.usefixtures("fake_gh")


def test_verifier_prompt_says_design_md_is_in_run_dir():
    assert "design.md is in the run directory" in VERIFIER_PROMPT


def test_the_verifier_applies_only_the_methods_no_reviewer_applies():
    from refactory_dsh.authoring_evidence import (ARTIFACT_REVIEW_INSTRUCTIONS,
                                                  REPO_CHANGE_REVIEW_INSTRUCTIONS)
    from refactory_dsh.verification import (FULL_VERIFICATION_METHODS, FULL_VERIFIER_PROMPT,
                                            verification_methods)
    # A repository change: callers, claims and shared state are the code reviewers'.
    repo = verification_methods("repository_change")
    for method in ("M1 ", "M2 ", "M13 ", "M15 "):
        assert method in repo
    for method in ("M3 ", "M11 ", "M12 "):
        assert method not in repo
        assert method in REPO_CHANGE_REVIEW_INSTRUCTIONS
    # A new artifact's reviewers do not apply them, so the verifier keeps them.
    artifact = verification_methods("artifact")
    assert artifact == FULL_VERIFICATION_METHODS
    for method in ("M3 ", "M11 ", "M12 "):
        assert method in artifact and method not in ARTIFACT_REVIEW_INSTRUCTIONS
    # The review fork's prompt takes the run's set; fix_pack's has all of them.
    assert "{{verification_methods}}" in VERIFIER_PROMPT
    assert "M12 " in FULL_VERIFIER_PROMPT


def test_overwatch_does_not_declare_the_verifier_findings_as_an_input():
    # On the spine a declared input must exist, and in a run whose verifier found
    # nothing it does not.
    assert "reviews/verification-unresolved.md" not in DesignMode().build().nodes["overwatch"].reads


def test_verifier_prompt_instructs_output_format():
    assert "BLOCKING:" in VERIFIER_PROMPT
    assert "VERDICT: PASS" in VERIFIER_PROMPT
    assert "file:line" in VERIFIER_PROMPT


def test_verifier_not_in_reviewers():
    from refactory_dsh.authoring_evidence import REVIEWERS
    assert "verifier" not in REVIEWERS


def test_verifier_not_in_planning_steps():
    from refactory_dsh.design_ops import PLANNING_STEPS
    assert "verifier" not in PLANNING_STEPS


# ── the judges' gate and the verifier ──────────────────────────────────────


def test_the_verifier_never_gets_a_round_of_its_own():
    # No gate counts verifier rounds, because there are none to count.
    assert "verification_advisory_used" not in DesignMode().build().nodes["gate_judges"].produces
    assert "verification_advisory_used" not in DesignFastMode().build().nodes["gate_qa"].produces


def test_gate_judges_max_iterations_raised():
    graph = DesignMode().build()
    gate = graph.nodes["gate_judges"]
    assert gate.max_iterations >= 5


# ── wire_verification raises on missing edge ──────────────────────────────


def test_wire_verification_raises_on_missing_edge():
    from refactory_dsh.nn import Graph, Node
    from refactory_dsh.verification import wire_verification
    graph = Graph()
    graph.add(Node("check", "gate", evaluator="x:y"))
    graph.add(Node("emit", "agent", prompt_template="x"))
    graph.add(Node("report", "op", call="x:y"))
    graph.connect("check", "emit", condition="reloop")
    with pytest.raises(ValueError, match="no edge"):
        wire_verification(graph, check_node="check", proceed_target="report")


# ── fix_pack gets the verifier ────────────────────────────────────────────


def test_fix_pack_has_verifier():
    from refactory_dsh import registry
    from refactory_dsh.paths import REPO_ROOT
    mode = registry.resolve(REPO_ROOT, "fix_pack/make_pass")[1]()
    graph = mode.graph()
    assert "verifier" in graph.nodes
    assert "gate_verification" in graph.nodes
    edges = [(e.source, e.target, e.condition) for e in graph.edges]
    # fix_pack declares its output (C57): its run's inputs are written for the verifier first.
    assert ("check", "verification_inputs", "proceed") in edges
    assert ("verification_inputs", "verifier", None) in edges
    assert ("gate_verification", "report", "proceed") in edges
    assert ("gate_verification", "emit", "reloop") in edges
    assert ("check", "report", "proceed") not in edges


# ── reviewer independence ────────────────────────────────────────────────


def test_reviewer_independence():
    """No reviewer reads reviews/verification.md or has it in its prompt."""
    graph = DesignMode().build()
    for name in ("code_reviewer", "qa_director"):
        node = graph.nodes[name]
        assert "reviews/verification.md" not in node.reads, f"{name} reads verification.md"
        assert "reviews/verification.md" not in node.prompt_template, (
            f"{name} prompt mentions verification.md")

    fast_graph = DesignFastMode().build()
    fqa = fast_graph.nodes["focused_qa"]
    assert "reviews/verification.md" not in fqa.reads, "focused_qa reads verification.md"


# ── scripted run tests ────────────────────────────────────────────────────


def test_verification_pass_proceeds_to_reviews_full_mode(tmp_path, monkeypatch):
    """A PASS verdict proceeds to the reviews without reloop."""
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    from tests_support import (DESIGN_DOC_ANSWER,
                               PITFALLS_ANSWER, RESEARCH_ANSWER,
                               FakeModel, render)
    VERIFICATION_PASS = "No blocking findings.\n\nVERDICT: PASS"
    answers = [
        RESEARCH_ANSWER, "one plan",
        DESIGN_DOC_ANSWER,
        render({"tool.py": "print('built')\n"}),
        # fork_qa: code_reviewer, qa_director, verifier
        "code review: passed", "qa: passed",
        VERIFICATION_PASS,
        # overwatch (the judge)
        '{"verdict": "pass", "must_fix": [], "follow_ups": [], "dismissed": []}',
    ]
    result = DesignMode().run(
        tmp_path / "run", model=FakeModel(answers),
        verdicts={"gate_strategy": "proceed"},
        task={"name": "verify_pass", "brief": "a tool", "check": "python tool.py"},
    )
    assert result.exit_ok, result.error


def test_fix_round_budget_delivers_draft_with_open_items(tmp_path, monkeypatch):
    """A non-finish design run with fix_rounds=1: the overwatch sends back once (the round),
    then its next blocking finding becomes a draft with Open items."""
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    from refactory_dsh import finish, open_items
    from tests_support import (DESIGN_DOC_ANSWER,
                               PITFALLS_ANSWER, RESEARCH_ANSWER,
                               FakeModel, overwatch_judgment, render)
    QA_REVIEW_FAIL = "BLOCKING: tool.py:5: missing feature\n\nVERDICT: FAIL"
    REDO = overwatch_judgment("redo", must_fix=[
        {"source": "qa_director", "where": "tool.py:5", "what": "missing feature",
         "why": "ask 1", "finding_id": "Q1"}])
    answers = [
        RESEARCH_ANSWER, "one plan",
        DESIGN_DOC_ANSWER,
        # First build: check passes, QA review fails, overwatch says redo (fix round spent)
        render({"tool.py": "print('v1')\n"}),
        "code: passed", QA_REVIEW_FAIL,
        "No blocking findings.\n\nVERDICT: PASS",
        REDO,
        # Reloop → second build: same QA failure
        render({"tool.py": "print('v2')\n"}),
        "code: passed", QA_REVIEW_FAIL,
        "No blocking findings.\n\nVERDICT: PASS",
        REDO,
        # Fix round budget spent → draft, then overwatch judges the draft
        overwatch_judgment("pass"),
    ]
    model = FakeModel(answers)
    mode = DesignMode()
    mode._knobs["fix_rounds"]["value"] = 1
    result = mode.run(
        tmp_path / "run", model=model,
        verdicts={"gate_strategy": "proceed"},
        task={"name": "fix_budget", "brief": "a tool", "check": "python tool.py"},
    )
    assert result.exit_ok, result.error
    facts = result.facts
    assert facts["finish_rounds"] == 1
    assert isinstance(facts.get("draft_delivery"), dict)
    body = (tmp_path / "run" / "pull-request.md").read_text()
    items = open_items.parse(body)
    assert len(items) > 0
    assert any(item.kind == "qa_finding" for item in items)


def test_verifier_branch_failure(tmp_path, monkeypatch):
    """A verifier that returns empty is treated as missing in the synthesis."""
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    from tests_support import (DESIGN_DOC_ANSWER,
                               PITFALLS_ANSWER, RESEARCH_ANSWER,
                               FakeModel, render)
    # The verifier returns empty output — no VERDICT line, no findings.
    # This simulates a branch that produced nothing useful.
    VERIFICATION_EMPTY = ""
    answers = [
        RESEARCH_ANSWER, "one plan",
        DESIGN_DOC_ANSWER,
        render({"tool.py": "print('ok')\n"}),
        # fork_qa: 2 reviews pass, verifier returns empty
        "code: passed", "qa: passed",
        VERIFICATION_EMPTY,
        # overwatch
        "VERDICT: PASS",
    ]
    model = FakeModel(answers)
    result = DesignMode().run(
        tmp_path / "run", model=model,
        verdicts={"gate_strategy": "proceed"},
        task={"name": "empty_verifier", "brief": "a tool", "check": "python tool.py"},
    )
    assert result.exit_ok, result.error
    # Design mode: a verifier that left nothing is simply absent from the overwatch's input.
    synthesis = (tmp_path / "run" / "reviews" / "qa-synthesized.md").read_text()
    assert "verifier" not in synthesis
    assert synthesis.startswith("# QA synthesis\n\n2 of 2 reviews reported.\n")


class _CrashingModel:
    """Scripted answers; any prompt carrying ``mark`` raises, as a crashed branch."""

    def __init__(self, answers, mark):
        from tests_support import FakeModel
        self.inner, self.mark, self.crashes = FakeModel(answers), mark, 0

    def complete(self, prompt, *, system="", workdir=None, **workspace):
        if self.mark in prompt:
            self.crashes += 1
            raise RuntimeError("branch crashed")
        return self.inner.complete(prompt, system=system, workdir=workdir, **workspace)


_VERIFIER_MARK = "design.md is in the run directory. Do NOT read it"


def test_verification_pass_proceeds_fast_mode(tmp_path, monkeypatch):
    """A PASS verdict in fast mode proceeds to report."""
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    from tests_support import FAST_RESEARCH, FAST_DESIGN, FakeModel, render
    FAST_QA = json.dumps({"status": "pass", "checks": [{"name": "runs", "command": "python tool.py",
                                                         "status": "pass", "evidence": "exit 0"}],
                          "findings": [], "not_run": []})
    VERIFICATION_PASS = "No blocking findings.\n\nVERDICT: PASS"
    answers = [FAST_RESEARCH, FAST_DESIGN, render({"tool.py": "print('built')\n"}),
               FAST_QA, VERIFICATION_PASS]
    result = DesignFastMode().run(
        tmp_path / "run", model=FakeModel(answers),
        verdicts={"gate_strategy": "proceed"},
        task={"name": "verify_fast_pass", "brief": "a tool", "check": "python tool.py"},
    )
    assert result.exit_ok, result.error


def test_fast_mode_failing_check_routes_through_gate_check(tmp_path, monkeypatch):
    """A failing check routes through gate_check, not through the verifier."""
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    from tests_support import FAST_RESEARCH, FAST_DESIGN, FakeModel, render
    FAST_QA = json.dumps({"status": "pass", "checks": [{"name": "runs", "command": "python tool.py",
                                                         "status": "pass", "evidence": "exit 0"}],
                          "findings": [], "not_run": []})
    VERIFICATION_PASS = "No blocking findings.\n\nVERDICT: PASS"
    answers = [
        FAST_RESEARCH, FAST_DESIGN,
        render({"tool.py": "import sys; sys.exit(1)\n"}),   # check fails
        # gate_check routes to _repair (no verifier runs yet)
        render({"tool.py": "print('fixed')\n"}),             # second emit
        FAST_QA, VERIFICATION_PASS,
    ]
    mode = DesignFastMode()
    state = mode.state_dict()
    state["knobs"]["repair_attempts"]["value"] = 2
    mode.load_state_dict(state)
    model = FakeModel(answers)
    result = mode.run(
        tmp_path / "run", model=model,
        verdicts={"gate_strategy": "proceed"},
        task={"name": "check_fail_fast", "brief": "a tool", "check": "python tool.py"},
    )
    assert result.exit_ok, result.error
    assert int(result.facts.get("repairs_used", 0)) >= 1, "a repair must have been spent"
