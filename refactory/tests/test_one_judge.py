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
            "why": "not real", "not_a_finding": True, **why}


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


# ── failed probes become findings ────────────────────────────────────────────


def test_failed_probe_in_pass_review_becomes_a_finding(tmp_path):
    """A reviewer whose summary says PASS but whose probe list contains a FAIL
    gets that failure into findings.json and the synthesis's finding section."""
    qa_with_fail_probe = (
        "# QA\n\nAll checks pass.\n\n"
        "## Probes\n"
        "- PASS: basic input works (python tool.py sample.txt)\n"
        "- FAIL: indented continuation inside list item is misclassified (python probe.py)\n"
    )
    ctx = _ctx(tmp_path, qa=qa_with_fail_probe)
    findings = design_ops.design_findings(ctx)
    probe_findings = [f for f in findings if "indented continuation" in f["text"]]
    assert probe_findings, f"failed probe should be a finding, got {findings}"
    assert probe_findings[0]["source"] == "qa_director"
    design_ops.synthesize_qa(ctx)
    synthesis = ctx.read_text(design_ops.QA_SYNTHESIS)
    section = synthesis.split("## Findings to account for", 1)[1]
    assert "indented continuation" in section


def test_all_pass_probes_add_no_findings(tmp_path):
    """A probe list with only PASS entries adds nothing to findings."""
    qa_all_pass = (
        "# QA\n\nAll checks pass.\n\n"
        "## Probes\n"
        "- PASS: basic input works (python tool.py sample.txt)\n"
        "- PASS: edge case handled (python tool.py edge.txt)\n"
    )
    ctx = _ctx(tmp_path, code="# Code review\n\nfine\n", qa=qa_all_pass)
    assert design_ops.design_findings(ctx) == []


# ── what accounts for a finding ──────────────────────────────────────────────

@pytest.mark.parametrize("must_fix, dismissed, left", [
    ([_keep("R1"), _keep("R2"), _keep("Q1")], [], []),
    ([_keep("R1")], [_set_aside("R2", rerun="pytest -k limit: passes"),
                     _set_aside("Q1", rerun="re-ran: not real")], []),
    # not_a_finding alone does not account for a core finding: evidence required
    ([_keep("R1")], [_set_aside("R2", rerun="pytest -k limit: passes"),
                     _set_aside("Q1", not_a_finding=True)], ["Q1"]),
    # set aside on reading alone, or demoted with no re-run: not accounted for
    ([_keep("R1")], [_set_aside("R2"), _set_aside("Q1", demoted_to="follow_up")], ["R2", "Q1"]),
    ([], [], ["R1", "R2", "Q1"]),
    # a must-fix that names no id accounts for nothing
    ([{**_keep("R1"), "finding_id": ""}], [], ["R1", "R2", "Q1"]),
    # a must-fix at any severity accounts for the finding (all defects block)
    ([{**_keep("R1"), "severity": "low", "breaks": "none"}, _keep("R2"), _keep("Q1")], [], []),
])
def test_a_finding_is_accounted_for_only_when_kept_or_set_aside_with_a_rerun(must_fix, dismissed, left):
    judgment = judges.parse(json.dumps({"verdict": "pass", "must_fix": must_fix, "follow_ups": [
        "R2 is minor"], "dismissed": dismissed, "corrections": []}),
        judges.OVERWATCH_VERDICTS, name=judges.OVERWATCH_VERDICT)
    assert judges.unaccounted(judgment, ["R1", "R2", "Q1"]) == left


@pytest.mark.parametrize("ids", ["R1, Q1", "R1 Q1", ["R1", "Q1"]])
def test_one_item_naming_two_findings_accounts_for_both(ids):
    """One defect two reviewers reported is one must_fix item naming both ids, in any of
    the shapes a judge writes them."""
    judgment = judges.parse(overwatch_judgment("redo", must_fix=[
        {**_keep("R1"), "finding_id": ids}, _keep("R2")]),
        judges.OVERWATCH_VERDICTS, name=judges.OVERWATCH_VERDICT)
    assert judges.unaccounted(judgment, ["R1", "R2", "Q1"]) == []


def test_a_defect_two_reviewers_reported_goes_back_to_the_builder_once(tmp_path):
    """B's send-back listed one defect four times, each copy marked "one fix with R1": the
    judge could not account for a duplicate finding without an item of its own. One item
    naming both ids goes back once, and the repair budget still tracks each id."""
    from refactory_dsh import repair_budget

    ctx = _ctx(tmp_path, overwatch_judgment("redo", must_fix=[
        {**_keep("R1", "divides by zero on an empty list"), "finding_id": "R1, Q1"},
        _keep("R2", "ignores the --limit knob")]))
    ctx.knobs["fix_rounds"] = 3  # a run that tracks its fix rounds records their ids
    assert design_ops.read_overwatch(ctx) == "proceed", "no reread: every finding accounted for"
    assert str(design_ops.gate_judges(ctx)) == "reloop"
    sent = ctx.read_text("reviews/overwatch-gate.txt")
    assert sent.count("divides by zero") == 1, sent
    assert "did not account for" not in sent
    assert "the output file is empty" not in sent, "Q1 is in the R1 item, not sent on its own"
    tracked = [fid for ids in ctx.facts[repair_budget.OPEN_FINDINGS_FACT].values() for fid in ids]
    assert sorted(tracked) == ["Q1", "R1", "R2"]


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


@pytest.mark.parametrize("confirmed, why", [
    (False, None),
    (False, {}),
    (True, {}),
    (True, {"rerun": "ran it on the run copies: passes"}),
])
def test_probe_results_are_follow_ups_not_blocking(tmp_path, confirmed, why):
    """With the verifier and probe-rerun pipeline removed, probe results never block."""
    from refactory_dsh import probe_rerun

    ctx = _ctx(tmp_path, _all_set_aside(**why) if why is not None else _all_set_aside())
    if why is None:
        ctx.write_text(judges.OVERWATCH_VERDICT, json.dumps({
            **json.loads(ctx.read_text(judges.OVERWATCH_VERDICT)),
            "dismissed": [_set_aside(key, rerun="re-ran: fine") for key in ("R1", "R2", "Q1")]}))
    _probe(ctx, confirmed=confirmed)
    assert probe_rerun.defects(probe_rerun.read_results(ctx)), "the probe fails"
    routed = design_ops.gate_judges(ctx)
    assert str(routed) == "proceed", ctx.read_text("reviews/overwatch-gate.txt")


# ── the graph ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("mode", [DesignMode, CreateMode, EditMode])
def test_one_judge_two_reviewers_and_no_early_asks_judge(mode):
    graph = mode().build()
    for gone in ("qa_judge", "read_qa_judge", "fork_judges", "join_judges", "health_checker",
                 "early_asks_check"):
        assert gone not in graph.nodes
    assert graph.nodes["fork_qa"].targets == ("code_reviewer", "qa_director", "check")
    assert "verifier" not in graph.nodes
    out = {(edge.source, edge.condition or "", edge.target) for edge in graph.edges}
    assert {("audit_corrections", "", "overwatch"), ("overwatch", "", "read_overwatch"),
            ("read_overwatch", "reread", "overwatch"),
            ("read_overwatch", "proceed", "gate_judges")} <= out
    prompt = graph.nodes["overwatch"].prompt_template
    assert "Findings to account for" in prompt and "finding_id" in prompt
    review = graph.nodes["code_reviewer"].prompt_template
    assert "README" in review and "knob" in review and "git diff" in review
    # QA runs the pipeline end to end: itself in design, on the inputs it chose through
    # the check in a package's loop (`qa_cases`).
    assert "end to end" in graph.nodes["qa_director"].prompt_template


@pytest.mark.parametrize("mode", [DesignMode, CreateMode, EditMode])
def test_health_duties_are_in_the_code_review_for_every_deliverable_kind(mode):
    """HEALTH_DUTIES (the two-things check) must not be inside the deliverable_kind
    conditional: a repository change needs them too."""
    prompt = mode().build().nodes["code_reviewer"].prompt_template
    assert "check two things a person checks first" in prompt
    idx_endif = prompt.index("{% endif %}", prompt.index("deliverable_kind"))
    idx_health = prompt.index("check two things a person checks first")
    assert idx_health > idx_endif, "health duties must come after the deliverable_kind endif"


def test_qa_directors_fix_round_prompt_includes_the_live_run():
    """The QA director must run the pipeline end to end even in a fix round."""
    prompt = DesignMode().build().nodes["qa_director"].prompt_template
    fix_section = prompt.split("{% if fix_round %}")[1].split("{% endif %}{% else %}")[0]
    assert "end to end" in fix_section


def test_dismissed_findings_appear_in_dismissed_blocking(tmp_path):
    """When the judge dismisses a core finding with a rerun, the dismissal is recorded
    in dismissed_blocking for the README, with the reviewer's original finding text."""
    ctx = _ctx(tmp_path, json.dumps({
        "verdict": "pass", "must_fix": [], "follow_ups": ["minor"], "corrections": [],
        "dismissed": [_set_aside("R1", rerun="re-ran: fine"),
                      _set_aside("R2", rerun="checked limit: passes"),
                      _set_aside("Q1", rerun="re-ran sample: works")]}))
    assert design_ops.read_overwatch(ctx) == "proceed"
    assert design_ops.gate_judges(ctx) == "proceed"
    dismissed = ctx.facts.get("dismissed_blocking", [])
    assert len(dismissed) == 3
    combined = " ".join(d["finding"] for d in dismissed)
    assert "divides by zero" in combined, "README must show the reviewer's finding text"


def test_follow_ups_always_merge_and_drop_only_when_marked_fixed(tmp_path):
    """Every round merges: prior items stay unless explicitly marked fixed."""
    from refactory_dsh.create_ops import record_follow_ups, FOLLOW_UPS

    ctx = nn.RunContext(tmp_path, facts={})
    record_follow_ups(ctx, "judge", ["finding A", "finding B"])
    record_follow_ups(ctx, "judge", ["finding B", "finding C"])
    recorded = ctx.read_json(FOLLOW_UPS, {})
    vals = list(recorded["judge"].values())
    assert all(f in vals for f in ["finding A", "finding B", "finding C"]), \
        "A must survive a round that does not mention it"

    record_follow_ups(ctx, "judge", ["finding D"])
    recorded = ctx.read_json(FOLLOW_UPS, {})
    vals = list(recorded["judge"].values())
    assert all(f in vals for f in ["finding A", "finding B", "finding C", "finding D"])

    b_id = next(k for k, v in recorded["judge"].items() if v == "finding B")
    record_follow_ups(ctx, "judge", [], fixed_ids=[b_id])
    recorded = ctx.read_json(FOLLOW_UPS, {})
    vals = list(recorded["judge"].values())
    assert "finding B" not in vals, "fixed item must drop"
    assert "finding A" in vals and "finding C" in vals and "finding D" in vals


def test_not_a_finding_without_rerun_does_not_account_for_a_core_finding(tmp_path):
    """not_a_finding alone is the judge's reading — a core finding needs evidence from a
    re-run to be set aside. Without it, the finding stays unaccounted."""
    ctx = _ctx(tmp_path, json.dumps({
        "verdict": "pass", "must_fix": [_keep("R1"), _keep("R2")], "follow_ups": [],
        "corrections": [], "dismissed": [_set_aside("Q1", not_a_finding=True)]}),
        overwatch_rereads=1)
    assert design_ops.read_overwatch(ctx) == "proceed"
    routed = design_ops.gate_judges(ctx)
    assert str(routed) == "reloop", "Q1 dismissed with not_a_finding alone must come back"
    sent = ctx.read_text("reviews/overwatch-gate.txt")
    assert "the output file is empty" in sent, "Q1's reviewer text must appear"


def test_fix_round_keeps_prior_follow_ups_until_marked_fixed(tmp_path):
    """Round 1 sends back with follow-up A; fix round 2 lists only B.
    A stays when unfixed and drops when explicitly marked fixed."""
    from refactory_dsh.create_ops import FOLLOW_UPS

    # Round 1 (full): sends back, follow-up A.
    ctx = _ctx(tmp_path, overwatch_judgment(
        "redo", must_fix=[_keep("R1"), _keep("R2"), _keep("Q1")],
        follow_ups=["follow-up A from round 1"]), overwatch_rereads=1)
    assert design_ops.read_overwatch(ctx) == "proceed"
    assert str(design_ops.gate_judges(ctx)) == "reloop"
    r1 = ctx.read_json(FOLLOW_UPS, {})
    judge = r1.get("judge", {})
    a_id = next(k for k, v in judge.items() if "follow-up A" in v)

    # Round 2 (fix): passes, only B listed, A not mentioned and not marked fixed.
    ctx.set_fact("fix_round", "review")
    ctx.write_text(judges.OVERWATCH_VERDICT, json.dumps({
        "verdict": "pass", "must_fix": [], "corrections": [],
        "follow_ups": ["follow-up B from round 2"],
        "dismissed": [_set_aside(key, rerun="re-ran: fine") for key in ("R1", "R2", "Q1")]}))
    ctx.write_json(design_ops.FINDINGS_FILE, design_ops.design_findings(ctx))
    ctx.set_fact("overwatch_rereads", 1)
    assert design_ops.gate_judges(ctx) == "proceed"
    r2 = ctx.read_json(FOLLOW_UPS, {})
    vals2 = list(r2["judge"].values())
    combined2 = " ".join(vals2)
    assert "follow-up A" in combined2, "A must stay when not marked fixed in a fix round"
    assert "follow-up B" in combined2, "B must be recorded"

    # Round 3 (fix): A is marked fixed → A drops.
    ctx.set_fact("fix_round", "review")
    ctx.write_text(judges.OVERWATCH_VERDICT, json.dumps({
        "verdict": "pass", "must_fix": [], "corrections": [],
        "fixed_follow_ups": [a_id],
        "dismissed": [_set_aside(key, rerun="re-ran: fine") for key in ("R1", "R2", "Q1")]}))
    ctx.write_json(design_ops.FINDINGS_FILE, design_ops.design_findings(ctx))
    ctx.set_fact("overwatch_rereads", 1)
    assert design_ops.gate_judges(ctx) == "proceed"
    r3 = ctx.read_json(FOLLOW_UPS, {})
    vals3 = list(r3["judge"].values())
    combined3 = " ".join(vals3)
    assert "follow-up A" not in combined3, "A must drop when marked fixed"


def test_full_round_keeps_prior_follow_ups_until_marked_fixed(tmp_path):
    """A full round (not a fix round) that omits A keeps A on the PR. A drops only
    when marked fixed."""
    from refactory_dsh.create_ops import FOLLOW_UPS

    # Round 1 (full): sends back, follow-up A.
    ctx = _ctx(tmp_path, overwatch_judgment(
        "redo", must_fix=[_keep("R1"), _keep("R2"), _keep("Q1")],
        follow_ups=["follow-up A from round 1"]), overwatch_rereads=1)
    assert design_ops.read_overwatch(ctx) == "proceed"
    assert str(design_ops.gate_judges(ctx)) == "reloop"
    r1 = ctx.read_json(FOLLOW_UPS, {})
    a_id = next(k for k, v in r1["judge"].items() if "follow-up A" in v)

    # Round 2 (full, NOT fix): passes listing only B, omitting A.
    ctx.write_text(judges.OVERWATCH_VERDICT, json.dumps({
        "verdict": "pass", "must_fix": [], "corrections": [],
        "follow_ups": ["follow-up B from round 2"],
        "dismissed": [_set_aside(key, rerun="re-ran: fine") for key in ("R1", "R2", "Q1")]}))
    ctx.write_json(design_ops.FINDINGS_FILE, design_ops.design_findings(ctx))
    ctx.set_fact("overwatch_rereads", 1)
    assert design_ops.gate_judges(ctx) == "proceed"
    r2 = ctx.read_json(FOLLOW_UPS, {})
    vals = list(r2["judge"].values())
    combined = " ".join(vals)
    assert "follow-up A" in combined, "A must stay in a full round that omits it"
    assert "follow-up B" in combined, "B must be recorded"

    # Round 3 (full): marks A fixed → A drops.
    ctx.write_text(judges.OVERWATCH_VERDICT, json.dumps({
        "verdict": "pass", "must_fix": [], "corrections": [],
        "fixed_follow_ups": [a_id],
        "dismissed": [_set_aside(key, rerun="re-ran: fine") for key in ("R1", "R2", "Q1")]}))
    ctx.write_json(design_ops.FINDINGS_FILE, design_ops.design_findings(ctx))
    ctx.set_fact("overwatch_rereads", 1)
    assert design_ops.gate_judges(ctx) == "proceed"
    r3 = ctx.read_json(FOLLOW_UPS, {})
    vals3 = list(r3["judge"].values())
    assert "follow-up A" not in " ".join(vals3), "A must drop when marked fixed"


def test_create_does_not_leak_refactory_project_into_os_environ(monkeypatch):
    """create() and edit() must not leave REFACTORY_PROJECT in os.environ after returning:
    a long-lived process (console, GUI server) would point later runs at the wrong project."""
    import os
    monkeypatch.delenv("REFACTORY_PROJECT", raising=False)
    import inspect
    from refactory_dsh import create as create_mod, edit as edit_mod
    for mod in (create_mod, edit_mod):
        source = inspect.getsource(mod)
        assert "scoped_project" in source, (
            f"{mod.__name__} must use scoped_project to avoid leaking REFACTORY_PROJECT")
    assert "REFACTORY_PROJECT" not in os.environ, "conftest._isolate_home must clear it"


def test_edit_loads_new_package_from_the_edit_project_not_the_source(monkeypatch):
    """edit() must load the new package from edit_project (the output), not from project
    (the source being revised), so an edit writing to a different project finds it."""
    import ast
    import inspect

    monkeypatch.delenv("REFACTORY_PROJECT", raising=False)
    from refactory_dsh import edit as edit_mod

    source = inspect.getsource(edit_mod.edit)
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "load"
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "registry"):
            args = node.args
            if len(args) >= 2:
                proj_arg = args[1]
                if isinstance(proj_arg, ast.Name):
                    assert proj_arg.id == "edit_project", (
                        f"registry.load must use edit_project, not {proj_arg.id}")


def test_a_round_asks_three_agents_not_seven():
    """After dropping the verifier: 2 reviewers + 1 judge = 3 agent calls per round."""
    graph = DesignMode().build()
    fork = [name for name in graph.nodes["fork_qa"].targets if graph.nodes[name].kind == "agent"]
    judging = [name for name in ("overwatch",) if graph.nodes[name].kind == "agent"]
    assert len(fork) + len(judging) == 3
