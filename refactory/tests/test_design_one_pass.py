"""One design pass: research, strategy and design go straight to the person's gate.

On runs b39a, b39b, b40a and b41a the design phase took 81-87 minutes: design was
written three or four times, sent back by the claims check for a quote a few lines from
its citation, a quote with an ellipsis or a bare file name, and by the design-review
agent's BLOCKING findings. Now there is no reviewer: design runs once unless the
design has no ``## Changes``, the claims check resolves drift and lists what it cannot
confirm, and the research and pitfalls gates never fail the run. These tests drive the
real design graph with scripted answers, and the gate through the node runner the spine
uses.
"""
from __future__ import annotations

import io
import json
import re
import sys

import pytest

from refactory_dsh import create_ops, design_contract, design_ops, nn
from refactory_dsh.design import DesignMode
from tests_support import (DESIGN_DOC_ANSWER, RESEARCH_ANSWER,
                           SCOPED_RESEARCH_ANSWER, FakeModel, git)

DESIGN_WRITER = "Write the design document for this artifact"
RESEARCH_DIRECTOR = "You are the research director."

#: pkg/sub/engine.py: run_engine is defined on line 34 and returns on line 36.
ENGINE = ("".join(f"# filler {n}\n" for n in range(1, 34))
          + "def run_engine(config, *, retries=3) -> int:\n"
          + "    total = len(config)\n"
          + "    return total + retries  # final count\n")


def _target(root):
    """A checkout with a package two levels down, so a bare name must be resolved."""
    files = {"app.py": "print('app')\n",
             "pkg/__init__.py": "",
             "pkg/sub/__init__.py": "",
             "pkg/sub/engine.py": ENGINE,
             "pkg/sub/helpers.py": "import os\n\ndef helper():\n    return os.sep\n"}
    root.mkdir(parents=True)
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.email", "test@example.com")
    git(root, "config", "user.name", "test")
    for name, body in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(body)
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "base")
    return root


def _with_claims(*claims: str, design: str = DESIGN_DOC_ANSWER) -> str:
    return design + "\n## Existing code\n\n" + "".join(f"- {claim}\n" for claim in claims)


#: Three claims the old check sent back, each true of the checkout.
DRIFTED = "`run_engine()` at `pkg/sub/engine.py:30`: `def run_engine(config, *, retries=3) -> int:`"
ELLIPSIS = "`pkg/sub/engine.py:36`: `return total … # final count`"
BARE_NAME = "`helper()` at `helpers.py:3`: `def helper():`"


def _run_to_the_gate(tmp_path, answers, *, extra_knobs=None):
    """Run the design graph until the approval gate, which has no verdict here."""
    repo = _target(tmp_path / "repo")
    model = FakeModel(answers)
    mode = DesignMode()
    state = mode.state_dict()
    state["knobs"]["pr"]["value"] = False
    for name, value in (extra_knobs or {}).items():
        state["knobs"][name]["value"] = value
    mode.load_state_dict(state)
    run = mode.run(tmp_path / "run", model=model,
                   task={"name": "pass_tool", "brief": "a tool",
                         "check": f"{sys.executable} -c pass", "target": str(repo)})
    assert run.gate_stop == "gate_strategy", run.error
    return run, model


FULL_HEAD = [RESEARCH_ANSWER, "one plan"]


def _card(run) -> list[str]:
    return run.facts["design_review_status"].splitlines()


def _writes(model) -> list[str]:
    return [p for p in model.prompts if DESIGN_WRITER in p]


@pytest.mark.parametrize("research, head", [
    # The code explorer runs first (it answers nothing here: no code context), then the
    # change sizer (nothing either, so the change is sized full).
    (RESEARCH_ANSWER, ["explorer", "sizing", "research", "plan"]),
    (SCOPED_RESEARCH_ANSWER, ["explorer", "sizing", "research", "plan"]),
], ids=["full", "scoped"])
def test_no_reviewer_runs_between_the_design_and_the_gate(tmp_path, research, head):
    answers = [research, "one plan", DESIGN_DOC_ANSWER]
    run, model = _run_to_the_gate(tmp_path, answers)

    # Every scripted answer was used, and the last model call was the design itself.
    assert len(model.prompts) == len(head) + 1
    assert DESIGN_WRITER in model.prompts[-1]
    assert run.facts["design_review_status"].startswith("Design review: PASS")
    # And in the graph: from design to gate_strategy only deterministic nodes.
    graph = DesignMode().build()
    seen, frontier = set(), ["design"]
    while frontier:
        node = frontier.pop()
        for edge in graph.out_edges(node):
            if edge.condition != "reloop" and edge.target not in seen | {"gate_strategy"}:
                seen.add(edge.target)
                frontier.append(edge.target)
    assert seen and all(graph.nodes[node].kind in ("op", "gate") for node in seen), seen


def test_drift_ellipsis_and_a_bare_name_cost_no_round(tmp_path):
    run, model = _run_to_the_gate(
        tmp_path, [*FULL_HEAD, _with_claims(DRIFTED, ELLIPSIS, BARE_NAME)])

    assert len(_writes(model)) == 1
    assert run.facts["claims_check"] == {
        "unverified": [], "notes": ["`pkg/sub/engine.py:30`: cited 30, found at 34"]}
    card = _card(run)
    assert card[0] == "Design review: PASS"
    assert card[card.index("Claims check (advisory): 1 note") + 1] == (
        "- `pkg/sub/engine.py:30`: cited 30, found at 34")
    assert not [line for line in card if "unverified" in line.lower()]


def test_an_unverified_claim_is_listed_first_and_costs_no_round(tmp_path):
    wrong = "`run_engine()` at `pkg/sub/engine.py:34`: `def run_engine(config):`"
    run, model = _run_to_the_gate(tmp_path, [*FULL_HEAD, _with_claims(wrong, DRIFTED)])

    assert len(_writes(model)) == 1
    card = _card(run)
    assert card[0] == "Design review: PASS" and card[1].startswith("Scale: full")
    # First after the headline and the scale line, ahead of the drift notes.
    assert card[2] == "Unverified claims (high, advisory): 1"
    assert card[3].startswith("- unverified claim: quote `def run_engine(config):` not within "
                              "20 lines of `pkg/sub/engine.py:34`")
    assert card[4] == "Claims check (advisory): 1 note"


def test_a_design_missing_changes_is_advisory_since_c42(tmp_path):
    """C42: a missing ## Changes no longer sends the design back; the finding is advisory
    and shown on the person's gate card (design_review_attempts default 0)."""
    without_changes = re.sub(r"## Changes\n\n.*?\n\n(?=## )", "", DESIGN_DOC_ANSWER, flags=re.S)
    without_changes = without_changes.replace("# Do the thing", "# pass_tool")
    assert "## Changes" not in without_changes
    run, model = _run_to_the_gate(tmp_path, [*FULL_HEAD, without_changes])

    writes = _writes(model)
    assert len(writes) == 1
    card = _card(run)
    assert card[:2] == ["Design review: FAIL, 1 unresolved",
                        "- the design is missing the section the build needs, or it is "
                        "empty: ## Changes"]
    assert run.facts["design_review_attempts_used"] == 1


def test_a_missing_changes_is_advisory_on_revisit_since_c42(tmp_path):
    """C42: a design sent back by the person at gate_strategy that then has no ## Changes
    proceeds with the finding advisory (design_review_attempts default 0)."""
    ctx = nn.RunContext(tmp_path)
    ctx.write_text("design.md", DESIGN_DOC_ANSWER)
    assert design_ops.gate_design_review(ctx) == "proceed"
    ctx.write_text("design.md", DESIGN_DOC_ANSWER.replace("## Changes", "## Notes"))
    assert design_ops.gate_design_review(ctx) == "proceed"
    assert int(ctx.facts.get("design_review_rewrites", 0)) == 0
    assert "## Changes" in ctx.facts["design_review_findings"]


def test_the_rewrite_also_shows_the_advisories(tmp_path):
    """With design_review_attempts=1, a design missing ## Changes is sent back for one
    rewrite, and the rewrite prompt includes the advisory findings."""
    without_changes = re.sub(r"## Changes\n\n.*?\n\n(?=## )", "", DESIGN_DOC_ANSWER, flags=re.S)
    without_changes = without_changes.replace("# Do the thing", "# pass_tool")
    assert "## Changes" not in without_changes
    run, model = _run_to_the_gate(
        tmp_path, [*FULL_HEAD, without_changes, without_changes],
        extra_knobs={"design_review_attempts": 1})

    writes = _writes(model)
    assert len(writes) == 2
    assert "the design is missing the section the build needs, or it is empty: ## Changes" \
        in writes[1]
    assert "the design's title is the run name" in writes[1]
    card = _card(run)
    assert card[:2] == ["Design review: FAIL, 1 unresolved",
                        "- the design is missing the section the build needs, or it is "
                        "empty: ## Changes"]
    assert run.facts["design_review_attempts_used"] == 2


def test_a_rewrite_is_counted_not_a_visit(tmp_path):
    """A design that passed, sent back by the person at gate_strategy, that then has no
    ## Changes still gets its one rewrite (design_review_attempts=1)."""
    ctx = nn.RunContext(tmp_path, knobs={"design_review_attempts": 1})
    ctx.write_text("design.md", DESIGN_DOC_ANSWER)
    assert design_ops.gate_design_review(ctx) == "proceed"
    ctx.write_text("design.md", DESIGN_DOC_ANSWER.replace("## Changes", "## Notes"))
    assert design_ops.gate_design_review(ctx) == "reloop"
    assert design_ops.gate_design_review(ctx) == "proceed"
    assert ctx.facts["design_review_rewrites"] == 1


@pytest.mark.parametrize("changes", [True, False], ids=["with-changes", "without-changes"])
def test_the_gate_runs_through_the_node_runner(tmp_path, monkeypatch, changes):
    """The spine runs gate_design_review as its own process (`refactory_dsh.run`): it
    reads the claims check's facts, writes the card, and exits 0.  C42: both cases
    proceed (design_review_attempts default 0); a missing ## Changes is advisory."""
    from refactory_dsh import lowering
    from refactory_dsh.run import main

    run = tmp_path / "run"
    run.mkdir()
    lowering.write_declarations(DesignMode().state_dict(), run)
    design = DESIGN_DOC_ANSWER if changes else DESIGN_DOC_ANSWER.replace("## Changes", "## Notes")
    (run / "facts.json").write_text(json.dumps({
        "name": "pass_tool", "research_scope": "full",
        "research_scope_reason": "no usable footprint in the research",
        "claims_check": {"unverified": ["`gone.py` is not in the checkout"],
                         "notes": ["`a.py:3`: cited 3, found at 5"]}}))
    (run / "design.md").write_text(design)
    (run / "brief.json").write_text(json.dumps({"name": "pass_tool", "brief": "a tool"}))
    monkeypatch.setenv("REFACTORY_WORKDIR", str(run))
    monkeypatch.setenv("DSH_WORKFLOW_NODE", json.dumps({"id": "gate_design_review", "type": "gate"}))
    out, err = io.StringIO(), io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)

    code = main(["refactory_dsh.design_ops:gate_design_review", "--node", "gate_design_review"])

    assert code == 0, err.getvalue()
    assert out.getvalue().strip().splitlines()[-1] == "proceed"
    facts = json.loads((run / "facts.json").read_text())
    if changes:
        assert facts["design_review_status"].splitlines()[:6] == [
            "Design review: PASS",
            "Scale: full — no usable footprint in the research",
            "Unverified claims (high, advisory): 1",
            "- unverified claim: `gone.py` is not in the checkout",
            "Claims check (advisory): 1 note",
            "- `a.py:3`: cited 3, found at 5"]
    else:
        assert facts["design_review_status"].startswith("Design review: FAIL")
        assert "## Changes" in facts["design_review_findings"]


# ── the light template's consumers ──────────────────────────────────────────────

LIGHT = ("# Make the tool print what it built\n\n"
         "## Summary\n\nIt prints nothing now.\n\n"
         "## Changes\n\n- `tool.py` — print the built name\n\n"
         "## Tests\n\n- `tests/test_tool.py::test_build` — the name is printed\n")


def test_a_light_design_is_read_as_a_contract_design():
    parsed = design_contract.parse(LIGHT, "pass_tool")
    assert parsed.has_contract
    assert parsed.title == "Make the tool print what it built"
    assert parsed.summary == "It prints nothing now."
    assert parsed.changes == ["`tool.py` — print the built name"]
    assert parsed.rule_sites == []
    # The pull request lists the diff's files, as for a design with no rule sites.
    assert design_contract.build_what_changed(parsed, ["b.py", "tool.py"]) == (
        ["b.py", "tool.py"], [])


def test_corrections_keep_a_light_design_and_restore_one_that_lost_its_changes(tmp_path):
    from refactory_dsh.delivery import _validate_design_after_corrections

    corrected = LIGHT + "\n## Corrections at approval\n\n- \"print the name\" — § Changes\n"
    (tmp_path / "design.md.pre_corrections").write_text(LIGHT)
    (tmp_path / "design.md").write_text(corrected)
    _validate_design_after_corrections(tmp_path)
    assert (tmp_path / "design.md").read_text() == corrected
    (tmp_path / "design.md").write_text(corrected.replace("## Changes", "## Notes"))
    _validate_design_after_corrections(tmp_path)
    assert (tmp_path / "design.md").read_text() == LIGHT


NO_SUMMARY = LIGHT.replace("## Summary\n\nIt prints nothing now.\n\n", "")
CORRECTION = "\n## Corrections at approval\n\n- \"print the name\" \u2014 \u00a7 Changes\n"


@pytest.mark.parametrize("before, after, restored", [
    # A section the design never had is not lost: the corrections stay.
    (NO_SUMMARY, NO_SUMMARY + CORRECTION, False),
    # A section it had and the corrections deleted, or emptied, is.
    (LIGHT, LIGHT.replace("## Summary", "## Notes") + CORRECTION, True),
    (LIGHT, LIGHT.replace("It prints nothing now.", "") + CORRECTION, True),
    (NO_SUMMARY, NO_SUMMARY.replace("## Changes", "## Notes") + CORRECTION, True),
], ids=["never-had-summary", "lost-summary", "emptied-summary", "no-summary-lost-changes"])
def test_corrections_restore_only_a_section_the_design_had(tmp_path, before, after, restored):
    from refactory_dsh.delivery import _validate_design_after_corrections

    (tmp_path / "design.md.pre_corrections").write_text(before)
    (tmp_path / "design.md").write_text(after)
    _validate_design_after_corrections(tmp_path)
    assert (tmp_path / "design.md").read_text() == (before if restored else after)


# ── research and pitfalls never fail a design run ───────────────────────────────

ONE_DIRECTION = json.dumps([{"focus": "where the tool prints", "slug": "printing",
                             "finding": "tool.py prints nothing", "ids": ["FND-printing-1"]}])


def test_research_with_one_direction_proceeds_with_a_card_note(tmp_path):
    run, model = _run_to_the_gate(
        tmp_path, [ONE_DIRECTION, "one plan", DESIGN_DOC_ANSWER])

    assert len([p for p in model.prompts if RESEARCH_DIRECTOR in p]) == 1
    assert ("- research: the plan has 1 direction(s); three to five are suggested"
            in _card(run))


def test_unparseable_research_goes_back_once_then_proceeds(tmp_path, monkeypatch):
    # The spine's worker refuses a declared input that is not on disk (research/ for the
    # plan and design steps); hold the walker run to the same rule.
    from pathlib import Path
    from refactory_dsh import agent_delivery

    deliver = agent_delivery.begin

    def strict_begin(workdir, node, prompt, writes, **kwargs):
        for name in kwargs.get("reads", []):
            assert (Path(workdir) / name).exists(), f"{node}: required worker input is missing: {name}"
        return deliver(workdir, node, prompt, writes, **kwargs)

    monkeypatch.setattr(agent_delivery, "begin", strict_begin)
    prose = "The subagents are still running in the background."
    run, model = _run_to_the_gate(
        tmp_path, [prose, prose, "one plan", DESIGN_DOC_ANSWER])

    research = [p for p in model.prompts if RESEARCH_DIRECTOR in p]
    assert len(research) == 2
    assert "is not a JSON array of {focus, slug, finding} objects" in research[1]
    assert len(_writes(model)) == 1
    assert any(line.startswith("- research: research-plan.json is not a JSON array")
               and line.endswith("the design proceeded without a research plan")
               for line in _card(run))


def test_pitfalls_with_bad_entries_proceed_with_the_problems_listed(tmp_path):
    ctx = nn.RunContext(tmp_path)
    ctx.write_text("pitfalls.json", json.dumps([{"id": "PIT-1", "risk": "severe"}, "text"]))
    assert design_ops.gate_pitfalls(ctx) == "proceed"
    advisory = ctx.facts["pitfalls_advisory"]
    assert "id 'PIT-1' is not in PIT-NNN form" in advisory
    assert "entry 1: not a JSON object" in advisory


def test_create_uses_designs_research_gate(tmp_path):
    """C36-2: create's research gate is design's: a plan outside three to five directions
    proceeds, the count listed as advice, and nothing is raised."""
    from refactory_dsh.create import CreateMode

    assert CreateMode().build().nodes["gate_research"].evaluator == (
        "refactory_dsh.design_ops:gate_design_research")
    assert DesignMode().build().nodes["gate_research"].evaluator == (
        "refactory_dsh.design_ops:gate_design_research")
    ctx = nn.RunContext(tmp_path)
    ctx.write_text("research-plan.json", ONE_DIRECTION)
    ctx.write_text("research/printing.md", "### FND-printing-1 — tool.py prints nothing\n")
    assert design_ops.gate_design_research(ctx) == "proceed"
    assert ctx.facts["research_advisory"] == (
        "- the plan has 1 direction(s); three to five are suggested")


def test_only_design_modes_builder_checks_each_correction_fails_without_its_change():
    """Every extra build round the QA judge caused was a gate correction no test exercised,
    or a fix whose test still passed with the fix reverted (approved 2026-10-26). Design
    mode's builder is told each correction and ask needs a test that fails without it, and
    to run it once; it no longer reverts and reruns to prove it (owner, 2026-11-30): test
    guardedness and the correction audit's site reverts do. No other mode is told this."""
    from refactory_dsh.design import EMIT_CHECKLIST, WORKSPACE_BRIEFING
    from test_lowering_smoke import _mode_classes

    emit = DesignMode().build().nodes["emit"].prompt_template
    assert EMIT_CHECKLIST in emit and emit.index(WORKSPACE_BRIEFING) < emit.index(EMIT_CHECKLIST)
    for line in ("Each correction made at the design gate and each ask in the brief needs a "
                 "test that fails without it; run that test once.",
                 "The check runs your new tests without your change, and the audit reverts "
                 "each correction's code and reruns its test.",
                 "calls the helper under test", "a verdict list nothing consumes",
                 "results the test built by hand"):
        assert line in EMIT_CHECKLIST, line
    assert "revert that change in the workspace" not in emit
    assert "restore the change" not in emit
    others = {key: cls().build().nodes.get("emit") for key, cls in _mode_classes() if cls is not DesignMode}
    assert "default_pack-design_fast" in others
    assert [key for key, node in others.items()
            if node is not None and "## Before you stop" in node.prompt_template] == []


def test_both_design_modes_builders_and_reviewers_get_the_test_writing_rules():
    """The five test-writing rules (no per-case runtime runs, no real sleeps, extend the
    existing file, no machine state, the CI time budget) reach design's and design_fast's
    builders and code reviewers; design_fast's builder gets the rules, not the revert check."""
    from refactory_dsh.design import CI_TIME_BUDGET_S, TEST_REVIEW_RULES, TEST_RULES
    from refactory_dsh.fast import DesignFastMode

    design, fast = DesignMode().build().nodes, DesignFastMode().build().nodes
    assert f"({CI_TIME_BUDGET_S} s)" in TEST_RULES and f"({CI_TIME_BUDGET_S} s)" in TEST_REVIEW_RULES
    assert TEST_RULES in design["emit"].prompt_template
    assert TEST_RULES in fast["emit"].prompt_template
    assert TEST_REVIEW_RULES in design["code_reviewer"].prompt_template
    assert TEST_REVIEW_RULES in fast["focused_qa"].prompt_template


def test_the_workspace_builder_runs_only_the_tests_of_the_code_it_touched():
    """In the live trial (dm-149) the workspace builder's full-suite runs took 11.6 of its 27
    minutes; in measure11-structural it edited for 14 minutes and tested for 60, sweeping
    some 20 files with `refactory-targeted-tests` and reverting to prove its tests. Design's,
    design_fast's and create's builders are told to run only the test files of the modules
    they changed and their new tests: no sweeps, no revert-and-rerun proofs (owner,
    2026-11-30). A silent command is stopped instead of bounded by a wall. design_fast's
    builder has the briefing with the fast modes' rule on subagents (it works alone)."""
    from refactory_dsh.build_loop import TEST_SCOPE, WORKSPACE_BRIEFING_FAST
    from refactory_dsh.design import WORKSPACE_BRIEFING
    from refactory_dsh.model import DEFAULT_INACTIVITY_S
    from test_lowering_smoke import _mode_classes

    modes = dict(_mode_classes())
    told = {key: cls().build().nodes.get("emit") for key, cls in modes.items()}
    briefed = {key: briefing for key, node in told.items() for briefing in
               (WORKSPACE_BRIEFING, WORKSPACE_BRIEFING_FAST)
               if node is not None and briefing in node.prompt_template}
    assert briefed == {"default_pack-design": WORKSPACE_BRIEFING,
                       "default_pack-design_fast": WORKSPACE_BRIEFING_FAST}
    scoped = {key for key, node in told.items() if node is not None and TEST_SCOPE in node.prompt_template}
    assert scoped == {"default_pack-design", "default_pack-design_fast", "default_pack-create",
                      "default_pack-edit", "default_pack-create_fast", "default_pack-edit_fast"}
    for line in ("Run only the tests of the code you touched (its modules' test files) and your "
                 "new tests", "no wider sweeps, no revert-and-rerun proofs"):
        assert line in TEST_SCOPE, line
    from refactory_dsh.fix_tier import FIX_MARK
    has_fix_branch = {k for k in scoped if FIX_MARK in told[k].prompt_template}
    for key in scoped:
        emit = told[key].prompt_template
        assert TEST_SCOPE in emit, f"{key}: TEST_SCOPE missing"
        if "{% if fix_now %}" in emit:
            fix_start = emit.index("{% if fix_now %}")
            fix_else = emit.index("{% else %}", fix_start)
            nesting = 1
            pos = fix_else + len("{% else %}")
            while nesting > 0:
                next_if = emit.find("{% if ", pos)
                next_endif = emit.find("{% endif %}", pos)
                if next_endif == -1:
                    break
                if next_if != -1 and next_if < next_endif:
                    nesting += 1
                    pos = next_if + 1
                else:
                    nesting -= 1
                    if nesting == 0:
                        fix_end = next_endif + len("{% endif %}")
                    pos = next_endif + 1
            non_fix = emit[fix_else + len("{% else %}"):fix_end - len("{% endif %}")]
        else:
            non_fix = emit
        assert non_fix.count(TEST_SCOPE) == 1, key
        for gone in ("refactory-targeted-tests", "{{builder_tests}}", "whole test suite",
                     "full suite", "`timeout`", "per-command cap", "revert that change"):
            assert gone not in non_fix, (key, gone)
    for key in has_fix_branch:
        assert FIX_MARK in told[key].prompt_template, f"{key}: fix branch must be present"
    for key in ("default_pack-design", "default_pack-design_fast"):
        emit = told[key].prompt_template
        assert "Run the brief's own example or CLI path there too" in emit, key
        assert (f"A command that prints nothing for {DEFAULT_INACTIVITY_S // 60} minutes is "
                "stopped.") in emit, key
        assert "targeted edits" in emit, (key, "targeted edits")
        assert ("subagents only for short" in emit) == (key == "default_pack-design"), key
