"""Coverage rule tests: every requirement must have probe coverage.

Probe-coverage enforcement in the QA director's and the overwatch's prompts, and what the
judges' gate does with a requirement nothing verified (C52): a follow-up for the person,
never another QA round. An ask that is in fact not built is a judge's must-fix item.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from refactory_dsh import authoring_evidence as evidence
from refactory_dsh import design_ops, judges
from refactory_dsh.nn import RunContext


# ── helpers ──────────────────────────────────────────────────────────────

def _gate_ctx(tmp_path: Path, judgment_text: str, **facts) -> RunContext:
    """A run directory with reviews and a QA judge verdict."""
    ctx = RunContext(tmp_path, facts=facts)
    for name, _ in design_ops.DESIGN_QA_REVIEWS:
        ctx.write_text(name, "ran it; fine\n")
    ctx.write_text(judges.QA_JUDGE, judgment_text)
    return ctx


def _qa_judgment(verdict: str, must_fix=None, follow_ups=None) -> str:
    return json.dumps({
        "verdict": verdict,
        "must_fix": must_fix or [],
        "follow_ups": follow_ups or [],
    })


# ── tests ────────────────────────────────────────────────────────────────

def test_qa_director_prompt_has_coverage_rule():
    """The QA director prompt contains the coverage-rule text."""
    from refactory_dsh import design
    graph = design.DesignMode().build()
    qa_node = graph.nodes.get("qa_director")
    assert qa_node is not None
    prompt = qa_node.prompt_template
    assert "every requirement" in prompt.lower()
    assert "exact command" in prompt


def test_overwatch_prompt_has_critical_probe_instruction():
    """The overwatch prompt contains text about running critical requirements."""
    from refactory_dsh import design
    assert "most critical requirements" in design.OVERWATCH_PROMPT


UNVERIFIED_MAP = {"requirements": [
    {"id": "ask-1", "requirement": "the tool prints built", "status": "unverified"}]}


@pytest.mark.parametrize("qa_verdict", ["proceed", None])
def test_an_unverified_requirement_is_a_follow_up_not_a_rerun(tmp_path, monkeypatch, qa_verdict):
    """C52: a requirement the overwatch's evidence map leaves unverified goes to the pull
    request as a follow-up; the gate proceeds and starts no other QA round, whether or
    not the QA judge's verdict could be read."""
    monkeypatch.setattr(evidence, "current_problems", lambda ctx, workers: [])
    ctx = _gate_ctx(tmp_path, _qa_judgment(qa_verdict) if qa_verdict else "unreadable")
    ctx.write_text(judges.OVERWATCH_VERDICT, json.dumps({"verdict": "pass", "corrections": []}))
    ctx.write_json(evidence.AUDIT, UNVERIFIED_MAP)
    assert design_ops.gate_judges(ctx) == "proceed"
    follow_ups = (tmp_path / "reviews/follow-ups.md").read_text()
    assert "not verified (advisory): ask-1 — the tool prints built" in follow_ups
    assert "follow-up: not verified (advisory): ask-1" in (
        tmp_path / "reviews/overwatch-gate.txt").read_text()
    assert not ctx.facts.get("review_attempts_used")
    assert not any("coverage" in key for key in ctx.facts)


def test_an_unverified_requirement_beside_an_unbuilt_ask_still_goes_back(tmp_path, monkeypatch):
    """"Unless a real ask is unmet": an unbuilt ask the overwatch names is a must-fix item
    and sends the change back; the unverified requirement alone would not."""
    monkeypatch.setattr(evidence, "current_problems", lambda ctx, workers: [])
    ctx = _gate_ctx(tmp_path, _qa_judgment("proceed"))
    ctx.write_text(judges.OVERWATCH_VERDICT, json.dumps({"verdict": "redo", "corrections": [],
        "must_fix": [{"source": "overwatch", "where": "tool.py:1", "what": "never prints built",
                      "kind": "ask", "severity": "high", "breaks": "ask"}]}))
    ctx.write_json(evidence.AUDIT, UNVERIFIED_MAP)
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "reloop" and "never prints built" in verdict.reason
    assert "not verified" not in verdict.reason


def test_all_verified_proceeds_with_no_coverage_note(tmp_path, monkeypatch):
    monkeypatch.setattr(evidence, "current_problems", lambda ctx, workers: [])
    ctx = _gate_ctx(tmp_path, _qa_judgment("proceed"))
    ctx.write_text(judges.OVERWATCH_VERDICT, json.dumps({"verdict": "pass", "corrections": []}))
    ctx.write_json(evidence.AUDIT, {"requirements": [
        {"id": "ask-1", "requirement": "the tool prints built", "status": "pass"},
        {"id": "ask-2", "requirement": "the tool exits 0", "status": "pass"}]})
    assert design_ops.gate_judges(ctx) == "proceed"
    assert "not verified" not in (tmp_path / "reviews/follow-ups.md").read_text()


def test_audit_instructions_mention_unverified():
    """AUDIT_INSTRUCTIONS mentions that a requirement with no run probe gets unverified."""
    assert "unverified" in evidence.AUDIT_INSTRUCTIONS
    assert "no run probe evidence" in evidence.AUDIT_INSTRUCTIONS


def test_no_coverage_rerun_is_left_in_the_graph():
    """C52 removed the QA director's coverage re-run and its second QA judge: no node,
    no edge, no fact, in design's graph or in its lowered snapshot."""
    from refactory_dsh import design
    graph = design.DesignMode().build()
    assert "qa_director_rerun" not in graph.nodes
    assert not [e for e in graph.edges if e.condition == "coverage_rerun"]
    assert not [name for node in graph.nodes.values() for name in node.produces
                if "coverage_rerun" in name]
    snapshot = json.loads((Path(__file__).resolve().parent / "lowering_snapshots"
                           / "default_pack-design.graph.json").read_text())
    assert "qa_director_rerun" not in snapshot["nodes"]
    assert not [e for e in snapshot["edges"] if e.get("condition") == "coverage_rerun"]


def test_a_new_round_never_merges_an_old_qa_rerun_md(tmp_path):
    """A run resumed from before C52 may hold an old coverage re-run's report: the
    synthesis no longer reads it."""
    ctx = RunContext(tmp_path, facts={"check": "true", "validation": "ok"})
    for name, _ in design_ops.DESIGN_QA_REVIEWS:
        ctx.write_text(name, "review: all good\n")
    ctx.write_text("check-record.json", '{"status": "pass"}')
    ctx.write_text("reviews/qa-rerun.md", "old probes from last round\n")
    design_ops.synthesize_qa(ctx)
    assert "old probes from last round" not in ctx.read_text(design_ops.QA_SYNTHESIS)


@pytest.mark.timeout(300)
def test_an_unverified_requirement_costs_no_agent_call_on_the_walker(tmp_path, monkeypatch):
    """A whole design run on the walker whose overwatch leaves a requirement unverified:
    it is delivered with the requirement in the follow-ups, and no agent is asked more than
    in the same run with everything verified (C52: before it, the QA director ran again and
    the QA judge judged twice)."""
    import sys

    from refactory_dsh.design import DesignMode
    from tests_support import (DESIGN_DOC_ANSWER, OVERWATCH_JUDGE_MARK, PITFALLS_ANSWER,
                               RESEARCH_ANSWER, VERIFICATION_ANSWER, FakeModel, git_repo, render)

    class Unverifying(FakeModel):
        def complete(self, prompt, *, system="", workdir=None, cwd=None, env=None,
                     confine=False):
            answer = super().complete(prompt, system=system, workdir=workdir, cwd=cwd, env=env,
                                      confine=confine)
            if OVERWATCH_JUDGE_MARK in prompt and workdir is not None:
                path = Path(str(workdir)) / evidence.AUDIT
                audit = json.loads(path.read_text())
                audit["requirements"][0]["status"] = "unverified"
                path.write_text(json.dumps(audit))
            return answer

    def run(name, model_class):
        monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path / name / "project"))
        repo = git_repo(tmp_path / name / "repo")
        model = model_class([RESEARCH_ANSWER, PITFALLS_ANSWER, "perspectives", "one plan",
                             DESIGN_DOC_ANSWER, render({"tool.py": "print('built')\n"}),
                             "health: ok", "code review: ok", "qa: ok", VERIFICATION_ANSWER])
        mode = DesignMode()
        state = mode.state_dict()
        state["knobs"]["pr"]["value"] = False
        mode.load_state_dict(state)
        result = mode.run(tmp_path / name / "run", model=model, verdicts={"gate_strategy": "proceed"},
                          task={"name": "cov", "brief": "a tool that prints built",
                                "check": f"{sys.executable} tool.py", "target": str(repo)})
        assert result.exit_ok, result.error
        return model, tmp_path / name / "run"

    plain, _ = run("plain", FakeModel)
    model, folder = run("unverified", Unverifying)
    assert len(model.prompts) == len(plain.prompts)
    assert (folder / "reviews/qa-gate.txt").read_text().startswith("proceed:")
    assert "not verified (advisory): brief" in (folder / "reviews/follow-ups.md").read_text()
