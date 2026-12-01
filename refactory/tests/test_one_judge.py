"""One judge, and every core finding accounted for by id (C62).

`design_ops.design_findings` gives each core finding of the code review and the QA
director's report an id; the judge accounts for each in its verdict (`judges.unaccounted`);
`read_overwatch` asks it alone again, once, for one it left out; `gate_judges` then sends
what is still unaccounted for to the builder as must-fix. The verifier is advisory: a
failing probe holds the change back only through the judge, or when the runtime confirmed
it on the run's own copies and the judge set it aside without a re-run.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from refactory_dsh import design_ops, judges, nn
from refactory_dsh.create import CreateMode
from refactory_dsh.design import DesignMode
from refactory_dsh.edit import EditMode
from tests_support import overwatch_judgment

CODE_REVIEW = ("# Code review\n\nBLOCKING: tool.py:3: divides by zero on an empty list\n"
               "BLOCKING: tool.py:9: ignores the --limit knob\n"
               "BLOCKING: README.md:2: a typo [non-core]\n")
QA = "# QA\n\nRan it twice.\nBLOCKING: tool.py:12: the output file is empty on the sample\n"


def _ctx(tmp_path: Path, verdict: str | None = None, *, code: str = CODE_REVIEW, qa: str = QA,
         **facts) -> nn.RunContext:
    ctx = nn.RunContext(tmp_path, facts=facts)
    ctx.write_text("reviews/code-review.md", code)
    ctx.write_text("reviews/qa.md", qa)
    ctx.write_text("design.md", "# Design\n")
    findings = design_ops.design_findings(ctx)
    ctx.write_json(design_ops.FINDINGS_FILE, findings)
    if verdict is not None:
        ctx.write_text(judges.OVERWATCH_VERDICT, verdict)
    return ctx


def _keep(finding_id: str, what: str = "fix it") -> dict:
    return {"finding_id": finding_id, "source": "code_reviewer", "where": "tool.py:3",
            "what": what, "why": "breaks the tool", "kind": "defect", "severity": "high",
            "breaks": "none"}


def _set_aside(finding_id: str, **why) -> dict:
    return {"finding_id": finding_id, "source": "qa_director", "finding": "the output",
            "why": "not real", **why}


# ── ids ──────────────────────────────────────────────────────────────────────

def test_each_core_finding_gets_a_stable_id_and_a_line_in_the_synthesis(tmp_path):
    ctx = _ctx(tmp_path)
    found = design_ops.design_findings(ctx)
    assert [(item["id"], item["source"]) for item in found] == [
        ("R1", "code_reviewer"), ("R2", "code_reviewer"), ("Q1", "qa_director")]
    assert "divides by zero" in found[0]["text"] and "typo" not in json.dumps(found)
    # The same reviews give the same ids.
    assert design_ops.design_findings(ctx) == found
    ctx.write_text("reviews/verification.md", "BLOCKING: tool.py:1: a probe failed\n")
    design_ops.synthesize_qa(ctx)
    synthesis = ctx.read_text(design_ops.QA_SYNTHESIS)
    section = synthesis.split("## Findings to account for", 1)[1]
    assert "- R1 (code_reviewer):" in section and "- Q1 (qa_director):" in section
    assert "a probe failed" not in section, "the verifier is advisory: no account is asked"
    assert json.loads((tmp_path / design_ops.FINDINGS_FILE).read_text()) == found


def test_no_findings_no_section(tmp_path):
    ctx = _ctx(tmp_path, code="# Code review\n\nfine\n", qa="# QA\n\nfine\n")
    design_ops.synthesize_qa(ctx)
    assert "## Findings to account for" not in ctx.read_text(design_ops.QA_SYNTHESIS)
    assert design_ops.design_findings(ctx) == []


# ── what accounts for a finding ──────────────────────────────────────────────

@pytest.mark.parametrize("must_fix, dismissed, left", [
    ([_keep("R1"), _keep("R2"), _keep("Q1")], [], []),
    ([_keep("R1")], [_set_aside("R2", rerun="pytest -k limit: passes"),
                     _set_aside("Q1", not_a_finding=True)], []),
    # set aside on reading alone, or demoted with no re-run: not accounted for
    ([_keep("R1")], [_set_aside("R2"), _set_aside("Q1", demoted_to="follow_up")], ["R2", "Q1"]),
    ([], [], ["R1", "R2", "Q1"]),
    # a must-fix that names no id accounts for nothing
    ([{**_keep("R1"), "finding_id": ""}], [], ["R1", "R2", "Q1"]),
    # a must-fix demoted to low severity does not account for the finding
    ([{**_keep("R1"), "severity": "low", "breaks": "none"}, _keep("R2"), _keep("Q1")], [], ["R1"]),
])
def test_a_finding_is_accounted_for_only_when_kept_or_set_aside_with_a_rerun(must_fix, dismissed, left):
    judgment = judges.parse(json.dumps({"verdict": "pass", "must_fix": must_fix, "follow_ups": [
        "R2 is minor"], "dismissed": dismissed, "corrections": []}),
        judges.OVERWATCH_VERDICTS, name=judges.OVERWATCH_VERDICT)
    assert judges.unaccounted(judgment, ["R1", "R2", "Q1"]) == left


# ── the reread, then must-fix ────────────────────────────────────────────────

def test_a_verdict_that_leaves_a_finding_out_asks_the_judge_alone_again(tmp_path):
    ctx = _ctx(tmp_path, overwatch_judgment("pass", must_fix=[_keep("R1")]))
    said = design_ops.read_overwatch(ctx)
    assert str(said) == "reread"
    assert ctx.facts["overwatch_rereads"] == 1
    reread = ctx.facts["overwatch_reread"]
    assert "- R2:" in reread and "- Q1:" in reread and "- R1:" not in reread
    assert not ctx.facts.get("review_attempts_used"), "no builder round"


def test_a_verdict_that_accounts_for_every_finding_goes_on(tmp_path):
    ctx = _ctx(tmp_path, json.dumps({
        "verdict": "pass", "must_fix": [], "follow_ups": [], "corrections": [],
        "dismissed": [_set_aside(key, rerun="re-ran the sample: fine") for key in ("R1", "R2", "Q1")]}))
    assert design_ops.read_overwatch(ctx) == "proceed"
    assert not ctx.facts.get("overwatch_rereads")
    assert design_ops.gate_judges(ctx) == "proceed"


def test_one_still_unaccounted_for_after_the_reread_goes_to_the_builder_as_must_fix(tmp_path):
    ctx = _ctx(tmp_path, overwatch_judgment("pass", must_fix=[_keep("R1")]), overwatch_rereads=1)
    assert design_ops.read_overwatch(ctx) == "proceed", "one reread only"
    routed = design_ops.gate_judges(ctx)
    assert str(routed) == "reloop"
    sent = ctx.read_text("reviews/overwatch-gate.txt")
    assert "ignores the --limit knob" in sent and "the output file is empty" in sent
    # R1 was kept, but its pass names nothing that blocks; what the judge left out does.
    assert sent.count("did not account for") == 2, sent


def test_no_verdict_sends_all_findings_back_to_the_builder(tmp_path):
    """When the verdict is unreadable after the reread, every core finding goes back as
    must-fix: a missing verdict never lets findings pass silently."""
    ctx = _ctx(tmp_path, overwatch_rereads=1)
    ctx.write_text(judges.OVERWATCH_VERDICT, "garbled nonsense")
    assert design_ops.read_overwatch(ctx) == "proceed", "one reread only"
    routed = design_ops.gate_judges(ctx)
    assert str(routed) == "reloop"
    sent = ctx.read_text("reviews/overwatch-gate.txt")
    assert "divides by zero" in sent and "ignores the --limit knob" in sent
    assert "the output file is empty" in sent


def test_with_no_reread_allowed_the_gate_sends_it_back_at_once(tmp_path):
    ctx = _ctx(tmp_path, overwatch_judgment("pass", must_fix=[_keep("R1"), _keep("R2")]))
    ctx.knobs["judge_rereads"] = 0
    assert design_ops.read_overwatch(ctx) == "proceed"
    assert str(design_ops.gate_judges(ctx)) == "reloop"
    assert "the output file is empty" in ctx.read_text("reviews/overwatch-gate.txt")


# ── the verifier is advisory ─────────────────────────────────────────────────

def _probe(ctx: nn.RunContext, *, confirmed: bool) -> None:
    from refactory_dsh import probe_rerun

    ctx.write_text("reviews/verification.md", "BLOCKING: R1-1.py: PermissionError\n")
    ctx.write_json(probe_rerun.RESULTS_JSON, {"probes": [{
        "file": "R1-1.py", "status": "fail", "exit_code": 1, "requirement": "R1",
        "tail": "PermissionError", **({"confirmed_on_run_copies": True} if confirmed else {})}]})


def _all_set_aside(**why) -> str:
    return json.dumps({"verdict": "pass", "must_fix": [], "follow_ups": [], "corrections": [],
                       "dismissed": [_set_aside(key, rerun="re-ran: fine") for key in ("R1", "R2", "Q1")]
                       + ([{"source": "verifier", "finding": "probe", "probe": "R1-1.py",
                            "why": "read-only fixture", **why}] if why is not None else [])})


@pytest.mark.parametrize("confirmed, why, back", [
    (False, None, False),                 # a failing probe alone: a follow-up
    (False, {}, False),
    (True, {}, True),                     # confirmed on the run's copies, set aside unread
    (True, {"rerun": "ran it on the run copies: passes"}, False),
])
def test_a_failing_probe_holds_the_change_back_only_when_confirmed_and_not_re_run(
        tmp_path, confirmed, why, back):
    from refactory_dsh import probe_rerun

    ctx = _ctx(tmp_path, _all_set_aside(**why) if why is not None else _all_set_aside())
    if why is None:
        ctx.write_text(judges.OVERWATCH_VERDICT, json.dumps({
            **json.loads(ctx.read_text(judges.OVERWATCH_VERDICT)),
            "dismissed": [_set_aside(key, rerun="re-ran: fine") for key in ("R1", "R2", "Q1")]}))
    _probe(ctx, confirmed=confirmed)
    assert probe_rerun.defects(probe_rerun.read_results(ctx)), "the probe fails"
    routed = design_ops.gate_judges(ctx)
    assert (str(routed) == "reloop") is back, ctx.read_text("reviews/overwatch-gate.txt")


# ── the graph ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("mode", [DesignMode, CreateMode, EditMode])
def test_one_judge_two_reviewers_and_no_early_asks_judge(mode):
    graph = mode().build()
    for gone in ("qa_judge", "read_qa_judge", "fork_judges", "join_judges", "health_checker",
                 "early_asks_check"):
        assert gone not in graph.nodes
    assert graph.nodes["fork_qa"].targets == ("code_reviewer", "qa_director", "verifier", "check")
    out = {(edge.source, edge.condition or "", edge.target) for edge in graph.edges}
    assert {("audit_corrections", "", "overwatch"), ("overwatch", "", "read_overwatch"),
            ("read_overwatch", "reread", "overwatch"),
            ("read_overwatch", "proceed", "gate_judges")} <= out
    prompt = graph.nodes["overwatch"].prompt_template
    assert "Findings to account for" in prompt and "finding_id" in prompt
    review = graph.nodes["code_reviewer"].prompt_template
    assert "README" in review and "knob" in review and "git diff" in review
    assert "end to end at least once" in graph.nodes["qa_director"].prompt_template
    assert "advisory" in graph.nodes["verifier"].prompt_template


@pytest.mark.parametrize("mode", [DesignMode, CreateMode, EditMode])
def test_health_duties_are_in_the_code_review_for_every_deliverable_kind(mode):
    """HEALTH_DUTIES (the three-things check) must not be inside the deliverable_kind
    conditional: a repository change needs them too."""
    prompt = mode().build().nodes["code_reviewer"].prompt_template
    assert "check three things a person checks first" in prompt
    idx_endif = prompt.index("{% endif %}", prompt.index("deliverable_kind"))
    idx_health = prompt.index("check three things a person checks first")
    assert idx_health > idx_endif, "health duties must come after the deliverable_kind endif"


def test_qa_directors_fix_round_prompt_includes_the_live_run():
    """The QA director must run the pipeline end to end even in a fix round."""
    prompt = DesignMode().build().nodes["qa_director"].prompt_template
    fix_section = prompt.split("{% if fix_round %}")[1].split("{% endif %}{% else %}")[0]
    assert "end to end" in fix_section


def test_dismissed_findings_appear_in_the_follow_ups(tmp_path):
    """When the judge dismisses a finding with a rerun, the dismissal is listed as a
    follow-up so it appears on the pull request for transparency."""
    from refactory_dsh.create_ops import FOLLOW_UPS

    ctx = _ctx(tmp_path, json.dumps({
        "verdict": "pass", "must_fix": [], "follow_ups": ["minor"], "corrections": [],
        "dismissed": [_set_aside("R1", rerun="re-ran: fine"),
                      _set_aside("R2", rerun="checked limit: passes"),
                      _set_aside("Q1", not_a_finding=True)]}))
    assert design_ops.read_overwatch(ctx) == "proceed"
    assert design_ops.gate_judges(ctx) == "proceed"
    recorded = ctx.read_json(FOLLOW_UPS, {})
    combined = " ".join(recorded.get("judge", []))
    assert "dismissed" in combined and "re-ran" in combined


def test_follow_ups_are_merged_across_rounds_not_replaced(tmp_path):
    """A fix round's judge only sees fix items; earlier follow-ups about the broader change
    must survive into the final pull request."""
    from refactory_dsh.create_ops import record_follow_ups, FOLLOW_UPS

    ctx = nn.RunContext(tmp_path, facts={})
    record_follow_ups(ctx, "judge", ["finding A from round 1", "finding B from round 1"])
    record_follow_ups(ctx, "judge", ["finding C from round 2"])
    recorded = ctx.read_json(FOLLOW_UPS, {})
    assert recorded["judge"] == [
        "finding A from round 1", "finding B from round 1", "finding C from round 2"]


def test_a_round_asks_four_agents_not_seven():
    """The measurement C62 targets: agent calls in one review round, beside the check."""
    graph = DesignMode().build()
    fork = [name for name in graph.nodes["fork_qa"].targets if graph.nodes[name].kind == "agent"]
    judging = [name for name in ("overwatch",) if graph.nodes[name].kind == "agent"]
    assert len(fork) + len(judging) == 4
